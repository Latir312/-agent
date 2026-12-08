"""量化选股 Agent v2：完整版真 Agent（ReAct 循环 + 多轮实验循环）。

与 v1（agent.py，文件不动）相比的三处差别：
1. ReAct 取代一次性 plan：每步 LLM 看历史 + 上一步工具返回摘要，再输出
   {"thought": ..., "tool": "<工具名或 finish>", "args": {...}}；白名单校验、
   解析失败让模型重出一次、每轮步数上限 max_steps（默认 12）；每次运行一个
   trace_id（uuid），每条 trace 记录都带 trace_id 和 step。
2. 工具补齐：原 4 个之外加 decide_rebalance / optimize_weights / run_backtest
   三个工具（复用既有确定性函数，不重写数值逻辑）；组合优化与回测不再是
   main() 里直接调的函数，模型能在看到回测结果后决定是否调整再重跑（最多 1 轮）。
3. 多轮实验循环：基线 RF 7 因子训完看到 valid_corr 后，LLM 最多提 2 个实验，
   只能从允许清单里选（rf_price3 / histgbr_7 / ridge_7 / rf_rank_7），不许自造
   新因子/新数据源/改回测口径。评价规则写死在代码里：固定切分 valid_corr +
   3 折滚动向前验证（训练期最后 3 个调仓月）；两项都要比基线好 >0.02 才采用，
   否则丢弃并记原因；回测收益绝不作为选实验的标准。

数值计算仍由现有确定性模块完成（因子 / 随机森林 / 均值-方差 / 回测），
大模型不直接算数、不直接改数字，保证可复现、可审计。
数据：默认读补全版缓存 daily_tushare_filled.parquet（与 v1 全量同一份数据，
TUSHARE_DAILY_FILE 环境变量可覆盖；只读缓存，绝不新拉 Tushare）。
LLM key 只从环境变量读；无 key 或调用失败时回退规则版并在 trace 与
decisions 中明确标记 fallback，不假装调用了大模型。

用法：
  .venv/bin/python agent_v2.py [--source tushare|auto|baostock] [--smoke] [--no-llm]
      [--outdir DIR] [--experiments rf_rank_7,histgbr_7]
  --smoke：仅回测 2025-08 单月、TopN 减半，用于冒烟验证。
  --no-llm：强制规则回退（不调大模型），用于验证 Agent 骨架与日志。
  --experiments：测试钩子，不经 LLM 直接按给定顺序跑实验（最多 2 个），
      用于无 key 环境下验证实验评价代码；正式全量跑不加这个参数。
输出写到 outputs_agent_v2/（不覆盖旧版 outputs/、outputs_agent/、outputs_agent_filled/）。
"""
import argparse
import copy
import json
import logging
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(ROOT / "agent_v2_run.log", mode="w", encoding="utf-8")])
log = logging.getLogger("quant-agent-v2")


# ---------------------------------------------------------------- LLM 客户端
def llm_chat(messages, cfg):
    """OpenAI 兼容 chat 调用。无 key 时抛 RuntimeError，由调用方回退。"""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("未设置 OPENAI_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": cfg["llm"]["temperature"],
    }).encode()
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    extra_headers = os.environ.get("LLM_EXTRA_HEADERS")
    if extra_headers:
        # 部分网关（如 efunds aigc）要求附加 header；值只从环境变量读，不写进文件
        headers.update(json.loads(extra_headers))
    req = urllib.request.Request(
        base + "/chat/completions", data=body, headers=headers)
    timeout = cfg["llm"]["timeout_s"]
    last_err = None
    for _ in range(cfg["llm"]["retries"] + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            return out["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001 - 网络失败统一重试/回退
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"LLM 调用失败：{last_err}")


def extract_json(text):
    """从 LLM 返回中抠出第一个 JSON 对象（容忍前后有解释文字）。"""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("返回中没有 JSON 对象")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------- 实验允许清单
# 只能从这里选，不许自造新因子/新数据源/改回测口径。
# kind: rf | histgbr | ridge ；target: raw（下月收益）| rank（截面排名分位，
# 复用 model_trial_filled.py 里 run_rank 的做法：按日期 rank(pct=True)）。
PRICE3 = ["mom20", "mom60", "vol20"]
TRUE7 = ["mom20", "mom60", "vol20", "turnover", "size", "value_pe", "value_pb"]
ALLOWED_EXPERIMENTS = {
    "rf_price3": {"label": "RF 仅 3 个价格因子", "feats": PRICE3, "kind": "rf", "target": "raw"},
    "histgbr_7": {"label": "HistGBR 7 因子", "feats": TRUE7, "kind": "histgbr", "target": "raw"},
    "ridge_7": {"label": "Ridge 7 因子", "feats": TRUE7, "kind": "ridge", "target": "raw"},
    "rf_rank_7": {"label": "RF 7 因子、目标改截面排名", "feats": TRUE7, "kind": "rf", "target": "rank"},
}


# ---------------------------------------------------------------- Agent
class Agent:
    def __init__(self, cfg, agent_cfg, out_dir, no_llm=False):
        self.cfg = cfg
        self.acfg = agent_cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.no_llm = no_llm
        self.trace_id = uuid.uuid4().hex[:12]
        self.step = 0
        self.trace_path = self.out_dir / "agent_trace.jsonl"
        self.decision_path = self.out_dir / "decisions.jsonl"
        self.experiment_path = self.out_dir / "experiments.jsonl"
        self.trace_f = open(self.trace_path, "w", encoding="utf-8")
        self.decision_f = open(self.decision_path, "w", encoding="utf-8")
        self.experiment_f = open(self.experiment_path, "w", encoding="utf-8")
        self.state = {}  # 工具间共享的状态：universe/daily/bench/factored/model/...
        self.holdings = {"long": {}, "short": {}}
        self.chosen = {}      # (scene, date_str) -> 选出的持仓候选 DataFrame
        self.decisions = {}   # (scene, date_str) -> decide() 返回的决策记录
        self.bt_rebal = []    # 回测调仓日（Timestamp 列表）
        self.backtest_rounds = []  # 每次 run_backtest 调用的指标（首轮 + 调整后重跑）
        self.backtest_calls = 0
        self.experiments_tried = 0
        self.baseline_eval = None   # RF-7 基线的 {fixed_corr, wf_mean, ...}
        self.adopted_model = "rf_7_baseline"
        self.llm_calls = 0
        self.fallbacks = 0
        self._phase_done = set()

    def close(self):
        self.trace_f.close()
        self.decision_f.close()
        self.experiment_f.close()

    # -- 日志 ------------------------------------------------------------
    def _trace(self, kind, payload):
        self.step += 1
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "trace_id": self.trace_id,
               "step": self.step, "kind": kind, **payload}
        self.trace_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.trace_f.flush()

    def _record_experiment(self, rec):
        self.experiment_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.experiment_f.flush()

    def _llm(self, purpose, messages):
        """调 LLM 并记 trace；失败返回 None（调用方回退）。"""
        if self.no_llm:
            self._trace("llm_skip", {"purpose": purpose, "reason": "no_llm 模式"})
            self.fallbacks += 1
            return None
        t0 = time.time()
        try:
            text = llm_chat(messages, self.acfg)
            self.llm_calls += 1
            self._trace("llm_call", {"purpose": purpose, "seconds": round(time.time() - t0, 2),
                                     "prompt": messages[-1]["content"][:2000],
                                     "response": text[:4000]})
            return text
        except Exception as e:  # noqa: BLE001 - 失败即回退，不中断全流程
            self.fallbacks += 1
            self._trace("llm_fail", {"purpose": purpose, "error": str(e)[:500]})
            log.warning("LLM 调用失败（%s），回退规则版：%s", purpose, e)
            return None

    # -- 工具：原 4 个（与 v1 同语义） --------------------------------------
    def tool_fetch_data(self, args):
        from run_backtest import load_data
        data = load_data(self.cfg, args.get("source", "tushare"),
                         ROOT / self.cfg["data"]["cache_dir"])
        self.state.update(universe=data["universe"], daily=data["daily"],
                          benchmark=data["benchmark"], source=data["source"],
                          universe_info=data.get("universe_info", ""))
        d = data["daily"]
        return {"universe_n": int(len(data["universe"])), "daily_rows": int(len(d)),
                "daily_range": [str(d["date"].min().date()), str(d["date"].max().date())],
                "benchmark_rows": int(len(data["benchmark"])),
                "source": data["source"]}

    def tool_build_factors(self, args):
        from factors import add_raw_factors
        factored = add_raw_factors(self.state["daily"], self.cfg)
        self.state["factored"] = factored
        return {"rows": int(len(factored)),
                "size_missing": round(float(factored["size"].isna().mean()), 3),
                "pe_missing": round(float(factored["value_pe"].isna().mean()), 3),
                "pb_missing": round(float(factored["value_pb"].isna().mean()), 3)}

    def tool_train_model(self, args):
        from backtest import rebalance_dates
        from model import build_training_samples, train
        all_rebal = rebalance_dates(self.state["daily"], self.cfg["data"]["train_start"],
                                    "2025-06-30")
        samples = build_training_samples(self.state["factored"], all_rebal)
        model, feats, mmetrics = train(samples, self.cfg)
        self.state.update(model=model, feats=feats, model_metrics=mmetrics,
                          train_samples=samples,
                          train_info=f"{len(samples)} 条样本，"
                                     f"{samples['date'].min().date()} 至 {samples['date'].max().date()}")
        # 基线评价（RF-7，与 train() 同一切分口径 + 3 折滚动向前），供实验采用规则对照。
        # 注意：train() 的 valid_corr 即固定切分值；这里重算一次是为了让基线与候选
        # 用同一套评价函数比，避免口径漂移。
        base = self._evaluate_candidate("rf_7_baseline", samples)
        self.baseline_eval = base
        self._record_experiment({"candidate": "rf_7_baseline",
                                 "label": "基线 RF 7 因子",
                                 "fixed_corr": base["fixed_corr"],
                                 "wf_mean": base["wf_mean"],
                                 "wf_monthly": base["wf_monthly"],
                                 "n_valid": base["n_valid"],
                                 "adopted": True,
                                 "reason": "基线，默认采用；候选须两项都比它好 >0.02 才替换"})
        return {"n_samples": int(len(samples)), "features": feats,
                "valid_rmse": mmetrics["valid_rmse"], "valid_corr": mmetrics["valid_corr"],
                "importance": {k: round(v, 3) for k, v in mmetrics["importance"].items()},
                "baseline_fixed_corr": round(base["fixed_corr"], 4) if base["fixed_corr"] is not None else None,
                "baseline_wf_mean": round(base["wf_mean"], 4) if base["wf_mean"] is not None else None}

    def tool_predict(self, args):
        """供循环内探查：返回某调仓日的候选预测摘要（不直接用于持仓）。"""
        from factors import snapshot_factors
        from model import predict
        d = pd.Timestamp(args["date"])
        snap = snapshot_factors(self.state["factored"], d)
        pred = predict(self.state["model"], self.state["feats"], snap)
        return {"date": args["date"], "n_candidates": int(len(pred)),
                "top5": [{"code": r["code"], "pred": round(float(r["pred"]), 4)}
                         for _, r in pred.head(5).iterrows()]}

    TOOLS = {
        "fetch_data": ("拉取数据：Tushare/缓存取股票池、日线与沪深300基准", tool_fetch_data),
        "build_factors": ("构建因子：动量/波动/换手/size/价值，截面 winsorize+z-score", tool_build_factors),
        "train_model": ("训练随机森林：时间顺序切分验证，返回验证指标与特征重要性", tool_train_model),
        "predict_returns": ("预测：某调仓日全部候选股的下月收益预测摘要", tool_predict),
    }

    def run_tool(self, name, args):
        _, fn = self.TOOLS[name]
        t0 = time.time()
        try:
            result = fn(self, args or {})
            self._trace("tool_call", {"tool": name, "args": args or {},
                                      "seconds": round(time.time() - t0, 2),
                                      "result": result})
            return result
        except Exception as e:  # noqa: BLE001 - 工具失败交给 LLM 重规划
            self._trace("tool_fail", {"tool": name, "args": args or {}, "error": str(e)[:500]})
            raise

    # -- 实验评价（确定性规则，不由 LLM 定） -------------------------------
    def _make_model(self, kind):
        if kind == "rf":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(n_estimators=self.cfg["model"]["n_estimators"],
                                         max_depth=self.cfg["model"]["max_depth"],
                                         min_samples_leaf=self.cfg["model"]["min_samples_leaf"],
                                         random_state=self.cfg["model"]["random_state"], n_jobs=-1)
        if kind == "histgbr":
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                 max_depth=6, min_samples_leaf=20,
                                                 random_state=42)
        if kind == "ridge":
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        raise ValueError(f"未知模型 kind={kind}")

    @staticmethod
    def _target_values(df, target):
        """target=raw 用 label；target=rank 用截面排名分位（按日期 rank(pct=True)）。"""
        if target == "rank":
            return df.groupby("date")["label"].rank(pct=True).to_numpy(dtype=float)
        return df["label"].to_numpy(dtype=float)

    def _fit_predict_corr(self, kind, target, tr, va, feats):
        """在 tr 上拟合、在 va 上预测，返回 pooled Pearson（预测 vs 原始 label）。"""
        y_tr = self._target_values(tr, target)
        m = self._make_model(kind)
        m.fit(tr[feats], y_tr)
        pred = m.predict(va[feats])
        y_va = va["label"].to_numpy(dtype=float)
        corr = float(np.corrcoef(y_va, pred)[0, 1]) if len(y_va) > 2 else None
        return m, pred, corr

    def _evaluate_candidate(self, name, samples):
        """固定切分 + 3 折滚动向前验证。只用训练期样本，无前视。"""
        spec = ALLOWED_EXPERIMENTS.get(name)
        if name == "rf_7_baseline":
            feats, kind, target = TRUE7, "rf", "raw"
        elif spec is None:
            raise ValueError(f"实验 {name} 不在允许清单里")
        else:
            feats, kind, target = spec["feats"], spec["kind"], spec["target"]
        avail = [f for f in feats if f in samples.columns and samples[f].notna().any()]
        df = samples.dropna(subset=avail).copy().sort_values("date")
        # 固定切分：与 model.train 一致，前 80% 训练、后 20% 验证
        n = len(df)
        cut = int(n * 0.8)
        tr, va = df.iloc[:cut], df.iloc[cut:]
        _, _, fixed_corr = self._fit_predict_corr(kind, target, tr, va, avail)
        if fixed_corr is not None and not np.isfinite(fixed_corr):
            fixed_corr = None
        # 滚动向前：训练期最后 3 个调仓月，每折用之前月份训、预测当月
        dates = sorted(df["date"].unique())
        wf_n = self.acfg.get("experiments", {}).get("wf_folds", 3)
        fold_dates = dates[-wf_n:] if len(dates) >= wf_n else dates
        monthly = []
        for fd in fold_dates:
            tr_f = df[df["date"] < fd]
            va_f = df[df["date"] == fd]
            if len(va_f) < 50 or len(tr_f) < 500:
                continue
            _, _, c = self._fit_predict_corr(kind, target, tr_f, va_f, avail)
            if c is not None and np.isfinite(c):
                monthly.append(round(float(c), 4))
        wf_mean = float(np.mean(monthly)) if monthly else None
        return {"candidate": name, "feats": avail, "kind": kind, "target": target,
                "fixed_corr": fixed_corr, "wf_mean": wf_mean,
                "wf_monthly": monthly, "n_valid": int(len(va)), "n_folds": len(monthly)}

    def _run_experiment(self, candidate, source="llm"):
        """跑一个候选实验并按写死规则判定采用/丢弃。返回摘要 dict。"""
        max_exp = self.acfg.get("experiments", {}).get("max_experiments", 2)
        if self.baseline_eval is None:
            raise RuntimeError("基线尚未训练（须先调 train_model），不能跑实验")
        if candidate not in ALLOWED_EXPERIMENTS:
            raise ValueError(f"实验 {candidate} 不在允许清单里：{sorted(ALLOWED_EXPERIMENTS)}")
        if self.experiments_tried >= max_exp:
            raise RuntimeError(f"实验预算已用完（最多 {max_exp} 个），不再接受新实验")
        self.experiments_tried += 1
        delta = self.acfg.get("experiments", {}).get("adoption_delta", 0.02)
        base = self.baseline_eval
        try:
            ev = self._evaluate_candidate(candidate, self.state["train_samples"])
        except Exception as e:  # noqa: BLE001 - 实验失败记 trace 后跳过，不中断主流程
            self._trace("experiment_fail", {"candidate": candidate, "error": str(e)[:500]})
            self._record_experiment({"candidate": candidate,
                                     "label": ALLOWED_EXPERIMENTS[candidate]["label"],
                                     "source": source, "adopted": False,
                                     "reason": f"实验执行失败，已跳过：{e}"})
            return {"candidate": candidate, "adopted": False,
                    "reason": f"实验执行失败，已跳过：{e}"}
        fixed, wf = ev["fixed_corr"], ev["wf_mean"]
        reasons = []
        if fixed is None or base["fixed_corr"] is None or not (fixed > base["fixed_corr"] + delta):
            reasons.append(f"固定切分 {fixed} 未比基线 {base['fixed_corr']} 好 >{delta}")
        if wf is None or base["wf_mean"] is None or not (wf > base["wf_mean"] + delta):
            reasons.append(f"滚动向前 {wf} 未比基线 {base['wf_mean']} 好 >{delta}")
        adopted = not reasons
        if adopted:
            # 全量重训并替换当前模型（与 model.train 一致：验证仅用于报告）
            feats = ev["feats"]
            df = self.state["train_samples"].dropna(subset=feats).copy().sort_values("date")
            y = self._target_values(df, ev["target"])
            m = self._make_model(ev["kind"])
            m.fit(df[feats], y)
            importance = None
            if hasattr(m, "feature_importances_"):
                importance = {f: float(v) for f, v in zip(feats, m.feature_importances_)}
            elif hasattr(m, "steps") and hasattr(m.steps[-1][1], "coef_"):
                importance = {f: float(v) for f, v in zip(feats, m.steps[-1][1].coef_)}
            self.state.update(model=m, feats=feats,
                              model_metrics={"n_train": int(len(df)), "n_valid": ev["n_valid"],
                                             "valid_rmse": None,
                                             "valid_corr": fixed, "features": feats,
                                             "importance": importance})
            self.adopted_model = candidate
            reason = (f"两项都比基线好 >{delta}：固定切分 {fixed:.4f}（基线 {base['fixed_corr']:.4f}），"
                      f"滚动向前 {wf:.4f}（基线 {base['wf_mean']:.4f}），已采用")
        else:
            reason = "丢弃：" + "；".join(reasons)
        self._record_experiment({"candidate": candidate,
                                 "label": ALLOWED_EXPERIMENTS[candidate]["label"],
                                 "source": source,
                                 "fixed_corr": fixed, "wf_mean": wf,
                                 "wf_monthly": ev["wf_monthly"], "n_valid": ev["n_valid"],
                                 "baseline_fixed_corr": base["fixed_corr"],
                                 "baseline_wf_mean": base["wf_mean"],
                                 "adopted": adopted, "reason": reason})
        self._trace("experiment_done", {"candidate": candidate, "fixed_corr": fixed,
                                        "wf_mean": wf, "adopted": adopted, "reason": reason})
        return {"candidate": candidate, "fixed_corr": round(fixed, 4) if fixed is not None else None,
                "wf_mean": round(wf, 4) if wf is not None else None,
                "adopted": adopted, "reason": reason}

    def tool_run_experiment(self, args):
        return self._run_experiment(str(args.get("candidate", "")).strip(), source="llm")

    # -- 调仓决策（与 v1 同逻辑：LLM 给 JSON，校验失败回退机械 TopN） --------
    def decide(self, scene, topn_limit, date, pred, prev_codes):
        """LLM 做本次调仓决策；失败回退机械 TopN。返回 (codes_df, decision_record)。"""
        feats = self.state["feats"]
        top = pred.head(30).copy()
        cand_lines = []
        for _, r in top.iterrows():
            fac = " ".join(f"{f}={r[f]:.2f}" if pd.notna(r[f]) else f"{f}=NA" for f in feats)
            cand_lines.append(f"{r['code']} pred={r['pred']:.4f} {fac}")
        prompt = (
            f"你是量化投研 Agent，{date.date()} 调仓日（{scene}场景，上限 Top{topn_limit}，"
            "多头 only、单只≤10%、不加杠杆）。\n"
            "候选股（模型预测收益降序，前 30 只，因子为截面 z-score）：\n" + "\n".join(cand_lines) +
            f"\n上一期持仓：{', '.join(prev_codes) if prev_codes else '无（首期）'}。"
            f"\n模型验证：相关系数 {self.state['model_metrics']['valid_corr']:.3f}（接近 0 说明预测能力弱）。"
            "\n请输出 JSON：{\"topn\": 整数, \"exclude\": [代码], \"risk_aversion\": 3 到 8 之间的数,"
            " \"reasons\": \"决策理由（中文，2-4 句，须提到你参考了哪些因子信号）\","
            " \"confidence\": \"high|medium|low\"}。"
            "topn 不得超过上限；exclude 只能是候选内的代码；只输出 JSON。")
        rec_base = {"scene": scene, "date": str(date.date()), "topn_limit": topn_limit}
        text = self._llm(f"decide_{scene}_{date.date()}", [{"role": "user", "content": prompt}])
        if text is None:
            rec = {**rec_base, "source": "rule_fallback",
                   "topn": topn_limit, "exclude": [],
                   "risk_aversion": self.cfg["portfolio"]["risk_aversion"],
                   "reasons": "LLM 不可用，机械取预测收益 TopN。", "confidence": "low"}
            self.decision_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.decision_f.flush()
            return pred.head(topn_limit), rec
        try:
            dec = extract_json(text)
            topn = int(dec["topn"])
            exclude = [c for c in dec.get("exclude", []) if c in set(pred["code"])]
            ra = float(dec.get("risk_aversion", self.cfg["portfolio"]["risk_aversion"]))
            if not (1 <= topn <= topn_limit):
                raise ValueError(f"topn={topn} 超出 [1, {topn_limit}]")
            if not (3.0 <= ra <= 8.0):
                raise ValueError(f"risk_aversion={ra} 超出 [3, 8]")
            rec = {**rec_base, "source": "llm", "topn": topn, "exclude": exclude,
                   "risk_aversion": ra, "reasons": dec.get("reasons", ""),
                   "confidence": dec.get("confidence", "")}
        except Exception as e:  # noqa: BLE001 - 决策解析/校验失败回退机械 TopN
            log.warning("调仓决策解析失败，回退机械 TopN：%s", e)
            self._trace("decide_fallback", {"scene": scene, "date": str(date.date()),
                                            "error": str(e)[:300], "raw": (text or "")[:1000]})
            rec = {**rec_base, "source": "rule_fallback",
                   "topn": topn_limit, "exclude": [],
                   "risk_aversion": self.cfg["portfolio"]["risk_aversion"],
                   "reasons": f"LLM 决策无效（{e}），机械取预测收益 TopN。", "confidence": "low"}
        self.decision_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.decision_f.flush()
        chosen = pred[~pred["code"].isin(rec["exclude"])].head(rec["topn"])
        return chosen, rec

    # -- 工具：decide_rebalance / optimize_weights / run_backtest ----------
    def tool_decide_rebalance(self, args):
        """调仓决策工具：内部算 snapshot+predict（只用调仓日及之前数据），再调 decide()。
        入参：scene（long/short）、date（YYYY-MM-DD）、topn_limit（可选，默认按 cfg）。"""
        from factors import snapshot_factors
        from model import predict
        scene = str(args.get("scene", "")).strip()
        if scene not in ("long", "short"):
            raise ValueError("decide_rebalance 入参 scene 须为 long 或 short")
        d = pd.Timestamp(str(args.get("date", "")).strip())
        if args.get("topn_limit"):
            topn_limit = int(args["topn_limit"])
        elif scene == "long":
            topn_limit = self.cfg["portfolio"]["long_topn"]
        else:
            topn_limit = self.cfg["portfolio"]["short_topn"]
        snap = snapshot_factors(self.state["factored"], d)
        pred = predict(self.state["model"], self.state["feats"], snap)
        prev_codes = self.holdings[scene].get(max(self.holdings[scene].keys()),
                                               pd.DataFrame(columns=["code"]))["code"].tolist() \
            if self.holdings[scene] else []
        chosen, rec = self.decide(scene, topn_limit, d, pred, prev_codes)
        key = (scene, str(d.date()))
        self.chosen[key] = chosen
        self.decisions[key] = rec
        return {"scene": scene, "date": str(d.date()), "topn": rec["topn"],
                "n_exclude": len(rec["exclude"]), "risk_aversion": rec["risk_aversion"],
                "source": rec["source"], "confidence": rec["confidence"],
                "n_chosen": int(len(chosen)),
                "top5": [{"code": r["code"], "pred": round(float(r["pred"]), 4)}
                         for _, r in chosen.head(5).iterrows()],
                "reasons": (rec.get("reasons", "") or "")[:200]}

    def tool_optimize_weights(self, args):
        """组合优化工具：用上一步 decide 选出的持仓调均值-方差优化；失败回退等权并注明。
        入参：scene、date。"""
        from portfolio import mean_variance_weights
        scene = str(args.get("scene", "")).strip()
        if scene not in ("long", "short"):
            raise ValueError("optimize_weights 入参 scene 须为 long 或 short")
        d = pd.Timestamp(str(args.get("date", "")).strip())
        key = (scene, str(d.date()))
        if key not in self.chosen:
            raise RuntimeError(f"该调仓日尚未调仓决策（先调 decide_rebalance）：{key}")
        chosen = self.chosen[key]
        rec = self.decisions[key]
        cfg_scene = copy.deepcopy(self.cfg)
        cfg_scene["portfolio"]["risk_aversion"] = rec["risk_aversion"]
        fallback = False
        try:
            w = mean_variance_weights(chosen, self.state["factored"], d, cfg_scene)
            if w is None or w.empty:
                raise RuntimeError("优化返回空权重")
        except Exception as e:  # noqa: BLE001 - 优化失败回退等权并注明
            log.warning("组合优化失败，回退等权：%s", e)
            self._trace("optimize_fallback", {"scene": scene, "date": str(d.date()),
                                              "error": str(e)[:300]})
            n = len(chosen)
            w = pd.DataFrame({"code": chosen["code"].tolist(),
                              "weight": [1.0 / n] * n, "pred": chosen["pred"].tolist()})
            fallback = True
        self.holdings[scene][d] = w
        return {"scene": scene, "date": str(d.date()), "n_holdings": int(len(w)),
                "max_weight": round(float(w["weight"].max()), 4),
                "fallback_equal_weight": fallback,
                "risk_aversion": rec["risk_aversion"],
                "top5": [{"code": r["code"], "weight": round(float(r["weight"]), 4)}
                         for _, r in w.sort_values("weight", ascending=False).head(5).iterrows()]}

    def tool_run_backtest(self, args):
        """回测工具：调 backtest.run，返回指标摘要，不改数字。
        入参 scene：long / short / both。要求该场景全部调仓日的持仓都已定好。"""
        from backtest import run as run_bt
        scene = str(args.get("scene", "both")).strip()
        if scene not in ("long", "short", "both"):
            raise ValueError("run_backtest 入参 scene 须为 long、short 或 both")
        max_bt = self.acfg.get("backtest", {}).get("max_backtests", 2)
        if self.backtest_calls >= max_bt:
            raise RuntimeError(f"回测调用已达上限（{max_bt} 次：首轮 + 最多一轮调整后重跑）")
        scenes = ["long", "short"] if scene == "both" else [scene]
        for s in scenes:
            missing = [str(d.date()) for d in self.bt_rebal if d not in self.holdings[s]]
            if missing:
                raise RuntimeError(f"{s} 场景以下调仓日尚未定持仓：{missing}，先调 decide+optimize")
        cost = self.cfg["backtest"]["cost_rate_one_way"]
        out = {"round": self.backtest_calls + 1}
        for s in scenes:
            nav, met = run_bt(self.state["daily"], self.state["benchmark"],
                              self.holdings[s], self.cfg["data"]["backtest_start"],
                              self.cfg["data"]["backtest_end"], cost)
            self.state[f"nav_{s}"] = nav
            self.state[f"metrics_{s}"] = met
            out[s] = {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in met.items()}
        self.backtest_calls += 1
        self.backtest_rounds.append({"round": self.backtest_calls, "scene": scene,
                                     "metrics": {s: out[s] for s in scenes}})
        self._trace("backtest_done", {"round": self.backtest_calls, "scene": scene,
                                      "metrics": {s: out[s] for s in scenes}})
        return out

    # -- ReAct 循环 --------------------------------------------------------
    def _dispatch_tool(self, name, args):
        """按白名单分发工具；工具失败记 trace 后以 error 观测返回给 LLM（不抛断循环）。"""
        t0 = time.time()
        try:
            if name in self.TOOLS:
                result = self.run_tool(name, args or {})  # run_tool 内已记 tool_call
            elif name == "run_experiment":
                result = self.tool_run_experiment(args or {})
            elif name == "decide_rebalance":
                result = self.tool_decide_rebalance(args or {})
            elif name == "optimize_weights":
                result = self.tool_optimize_weights(args or {})
            elif name == "run_backtest":
                result = self.tool_run_backtest(args or {})
            else:
                raise ValueError(f"未知工具 {name}")
            if name not in self.TOOLS:
                self._trace("tool_call", {"tool": name, "args": args or {},
                                          "seconds": round(time.time() - t0, 2),
                                          "result": result})
            return result
        except Exception as e:  # noqa: BLE001 - 工具失败交给 LLM 下一步处理
            self._trace("tool_fail", {"tool": name, "args": args or {}, "error": str(e)[:500]})
            return {"error": str(e)[:500]}

    def _fallback_next(self, phase, ctx):
        """无 LLM 时的确定性 fallback：按固定顺序走完本轮，返回 (tool, args) 或 None。"""
        if phase == "setup":
            if "universe" not in self.state:
                return ("fetch_data", {"source": ctx.get("source", "tushare")})
            if "factored" not in self.state:
                return ("build_factors", {})
            if "model" not in self.state:
                return ("train_model", {})
            return None
        if phase == "rebalance" or phase.startswith("rebalance_"):
            d = ctx["date_str"]
            order = [("decide_rebalance", {"scene": "long", "date": d}),
                     ("decide_rebalance", {"scene": "short", "date": d}),
                     ("optimize_weights", {"scene": "long", "date": d}),
                     ("optimize_weights", {"scene": "short", "date": d})]
            for tool, a in order:
                if (tool, a["scene"]) not in self._phase_done:
                    return (tool, a)
            return None
        if phase == "final":
            if self.backtest_calls == 0:
                return ("run_backtest", {"scene": "both"})
            return None
        return None

    def ensure_setup(self, ctx):
        """兜底：ReAct 提前 finish 或步数用完导致准备没走完时，按固定顺序补齐。"""
        while True:
            nxt = self._fallback_next("setup", ctx)
            if nxt is None:
                return
            tool, a = nxt
            log.warning("兜底补齐 setup 步骤：%s %s", tool, a)
            self._dispatch_tool(tool, a)

    def ensure_rebalance(self, date_str):
        """兜底：某调仓日的决策/优化没走完时，按固定顺序补齐。"""
        ctx = {"date_str": date_str}
        while True:
            nxt = self._fallback_next("rebalance", ctx)
            if nxt is None:
                return
            tool, a = nxt
            self._phase_done.add((tool, a.get("scene", "")))
            log.warning("兜底补齐调仓步骤：%s %s", tool, a)
            self._dispatch_tool(tool, a)

    def ensure_backtest(self):
        """兜底：最终阶段没跑回测时，直接跑一次（both）。"""
        if self.backtest_calls == 0:
            log.warning("兜底：最终阶段未跑回测，直接跑一次")
            self._dispatch_tool("run_backtest", {"scene": "both"})

    def run_react(self, goal, allowed_tools, max_steps, phase, ctx=None):
        """一轮 ReAct 循环。返回 True=模型说了 finish，False=步数用完。"""
        ctx = ctx or {}
        self._phase_done = set()
        system = ("你是量化投研 Agent。每次只输出一个 JSON："
                  "{\"thought\": \"一句话说明这步为什么\", \"tool\": \"<工具名或 finish>\", "
                  "\"args\": {...}}。只输出 JSON，不要解释。\n"
                  "规则：只调白名单里的工具；工具返回是上一步的真实结果，下一步必须根据它决定；"
                  "不要编造工具名、参数、数字；实验只能从 run_experiment 的允许清单里选，"
                  "最多 2 个，回测收益不能作为选实验的标准；做完就调 finish。")
        tools_desc = []
        all_desc = dict(self.TOOLS)
        all_desc.update({
            "run_experiment": ("跑一个候选实验并按固定规则判定采用/丢弃，入参 {candidate}，"
                               "可选：rf_price3 / histgbr_7 / ridge_7 / rf_rank_7", None),
            "decide_rebalance": ("某调仓日调仓决策，入参 {scene, date, topn_limit?}", None),
            "optimize_weights": ("某调仓日组合优化，入参 {scene, date}", None),
            "run_backtest": ("跑回测并返回指标，入参 {scene: long|short|both}", None),
        })
        for t in allowed_tools:
            if t in all_desc:
                tools_desc.append(f"- {t}：{all_desc[t][0]}")
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": f"目标：{goal}\n可用工具：\n" + "\n".join(tools_desc)}]
        parse_retries = 0
        for _ in range(max_steps):
            text = self._llm(f"react_{phase}", messages)
            if text is None:
                nxt = self._fallback_next(phase, ctx)
                if nxt is None:
                    self._trace("react_finish", {"phase": phase, "how": "fallback_done"})
                    return True
                tool, a = nxt
                self._phase_done.add((tool, a.get("scene", "")))
                obs = self._dispatch_tool(tool, a)
                messages.append({"role": "assistant",
                                 "content": json.dumps({"thought": "无 LLM，按固定顺序执行",
                                                        "tool": tool, "args": a}, ensure_ascii=False)})
                messages.append({"role": "user",
                                 "content": f"工具 {tool} 返回：{json.dumps(obs, ensure_ascii=False)[:2000]}"})
                continue
            messages.append({"role": "assistant", "content": text})
            try:
                step = extract_json(text)
                tool = str(step.get("tool", "")).strip()
                a = step.get("args") or {}
                if not tool:
                    raise ValueError("返回的 JSON 里没有 tool 字段")
            except Exception as e:  # noqa: BLE001 - 解析失败让模型重出一次
                parse_retries += 1
                self._trace("react_parse_fail", {"phase": phase, "error": str(e)[:300],
                                                 "raw": (text or "")[:1000]})
                if parse_retries >= 2:
                    nxt = self._fallback_next(phase, ctx)
                    if nxt is None:
                        return True
                    tool, a = nxt
                    self._phase_done.add((tool, a.get("scene", "")))
                    obs = self._dispatch_tool(tool, a)
                    messages.append({"role": "user",
                                     "content": f"工具 {tool} 返回：{json.dumps(obs, ensure_ascii=False)[:2000]}"})
                    parse_retries = 0
                    continue
                messages.append({"role": "user",
                                 "content": "解析失败：请只输出一个 JSON，格式为 "
                                            "{\"thought\": \"...\", \"tool\": \"<工具名或 finish>\", \"args\": {...}}。"})
                continue
            parse_retries = 0
            if tool == "finish":
                self._trace("react_finish", {"phase": phase, "how": "llm_finish"})
                return True
            if tool not in allowed_tools:
                self._trace("react_bad_tool", {"phase": phase, "tool": tool})
                messages.append({"role": "user",
                                 "content": f"工具 {tool} 不在白名单里（可用：{allowed_tools}），"
                                            "请重新选择下一步。"})
                continue
            self._phase_done.add((tool, a.get("scene", "")))
            obs = self._dispatch_tool(tool, a)
            self._trace("react_step", {"phase": phase, "thought": str(step.get("thought", ""))[:300],
                                       "tool": tool, "args": a,
                                       "observation": json.dumps(obs, ensure_ascii=False)[:1000]})
            messages.append({"role": "user",
                             "content": f"工具 {tool} 返回：{json.dumps(obs, ensure_ascii=False)[:2000]}"
                                        + ("\n注意：返回里有 error，请据此决定是换参数重试、换工具，还是 finish 交给规则回退。"
                                           if isinstance(obs, dict) and "error" in obs else "")})
        self._trace("react_exhausted", {"phase": phase, "max_steps": max_steps})
        log.warning("ReAct 循环 %s 步数用完（%d 步），未 finish", phase, max_steps)
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tushare", choices=["auto", "tushare", "baostock"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="输出目录（默认 agent_config_v2.yaml 的 output_dir）")
    ap.add_argument("--experiments", default=None,
                    help="测试钩子：逗号分隔的候选实验名（最多 2 个），不经 LLM 直接跑，"
                         "用于无 key 环境下验证实验评价代码；正式全量跑不加")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    acfg_path = ROOT / "agent_config_v2.yaml"
    acfg = yaml.safe_load(open(acfg_path, encoding="utf-8")) if acfg_path.exists() \
        else yaml.safe_load(open(ROOT / "agent_config.yaml", encoding="utf-8"))
    if args.smoke:
        cfg["data"]["backtest_start"] = "2025-08-01"
        cfg["portfolio"]["long_topn"] = 10
        cfg["portfolio"]["short_topn"] = 5
        log.info("SMOKE 模式：仅回测 2025-08，TopN 减半")

    # 数据口径：默认读补全版缓存（与 v1 全量同一份），只读缓存不拉接口。
    daily_file = os.environ.get("TUSHARE_DAILY_FILE") or "daily_tushare_filled.parquet"
    os.environ["TUSHARE_DAILY_FILE"] = daily_file
    cache_file = ROOT / cfg["data"]["cache_dir"] / daily_file
    if not cache_file.exists():
        raise RuntimeError(f"补全版日线缓存不存在：{cache_file}，不新拉数据，直接停手")
    log.info("日线数据：缓存 %s（%d 行），不再调 Tushare 接口",
             daily_file, len(pd.read_parquet(cache_file)))

    from backtest import rebalance_dates
    from factors import snapshot_factors
    from model import predict
    from portfolio import mean_variance_weights  # noqa: F401 供工具内部复用时已 import
    from report import plot_nav

    out_dir = ROOT / (args.outdir or acfg["output_dir"])
    agent = Agent(cfg, acfg, out_dir, no_llm=args.no_llm)
    try:
        goal = (f"复现 2025.6–2025.8 量化选股 Agent 回测：训练 {cfg['data']['train_start']} 至 "
                f"{cfg['data']['train_end']}，回测 {cfg['data']['backtest_start']} 至 "
                f"{cfg['data']['backtest_end']}，每月月初调仓，长线 Top{cfg['portfolio']['long_topn']}、"
                f"短线 Top{cfg['portfolio']['short_topn']}。")
        log.info("v2 trace_id=%s", agent.trace_id)
        # 第 1 轮：准备（取数→建因子→训基线→最多 2 个实验→finish）
        setup_goal = (goal + "先取数、建因子、训练 RF-7 基线并看验证相关系数；"
                      "如果验证相关系数接近 0，可以从允许清单里提最多 2 个实验"
                      "（rf_price3 / histgbr_7 / ridge_7 / rf_rank_7），"
                      "实验是否采用由固定规则判定，不由你定；做完调 finish。")
        agent.run_react(setup_goal,
                        ["fetch_data", "build_factors", "train_model", "run_experiment", "finish"],
                        acfg["llm"]["max_steps"], "setup", {"source": args.source})
        agent.ensure_setup({"source": args.source})
        if args.experiments:
            for cand in [c.strip() for c in args.experiments.split(",") if c.strip()][:2]:
                log.info("测试钩子：直接跑实验 %s（不经 LLM）", cand)
                print(agent._run_experiment(cand, source="cli_flag"))

        factored = agent.state["factored"]
        agent.bt_rebal = rebalance_dates(agent.state["daily"], cfg["data"]["backtest_start"],
                                         cfg["data"]["backtest_end"])
        log.info("回测调仓日：%s", [str(d.date()) for d in agent.bt_rebal])
        # 第 2 轮：逐调仓日决策 + 优化（每调仓日一轮 ReAct）
        for d in agent.bt_rebal:
            ds = str(d.date())
            agent.run_react(
                f"{ds} 调仓日：先看预测摘要，再对 long 和 short 各做一次调仓决策，"
                f"然后各做一次组合优化；做完调 finish。",
                ["predict_returns", "decide_rebalance", "optimize_weights", "finish"],
                acfg["llm"]["max_steps"], f"rebalance_{ds}",
                {"date_str": ds})
            agent.ensure_rebalance(ds)
        # 第 3 轮：回测（看到结果后最多调整一轮再重跑一次，然后 finish）
        agent.run_react(
            "跑回测（long 和 short 一起），看总收益/超额/夏普/回撤；"
            "如果某场景明显有问题，可以对某调仓日重新决策+重新优化，再重跑一次回测；"
            "最多重跑一次；做完调 finish。",
            ["decide_rebalance", "optimize_weights", "run_backtest", "finish"],
            acfg["llm"]["max_steps"], "final", {})
        agent.ensure_backtest()
        if agent.backtest_calls == 0:
            raise RuntimeError("最终阶段未跑回测（ReAct 未调 run_backtest），不输出报告")

        # 解读与报告：LLM 写解读；失败回退规则版
        last = agent.bt_rebal[-1]
        met_long = agent.state["metrics_long"]
        met_short = agent.state["metrics_short"]
        interp_long = _interpret(agent, agent.holdings, last, cfg, "long", "长线", met_long)
        interp_short = _interpret(agent, agent.holdings, last, cfg, "short", "短线", met_short)
        n_decisions, n_llm_decisions = _write_agent_report(
            out_dir, cfg, agent, agent.holdings, last, met_long, met_short,
            interp_long, interp_short)
        log.info("完成：%s", sorted(p.name for p in out_dir.iterdir()))
        print(f"AGENT-V2 LONG total={met_long['total_return']:.2%} excess={met_long['excess_return']:.2%} "
              f"sharpe={met_long['annualized_sharpe']:.2f} mdd={met_long['max_drawdown']:.2%}")
        print(f"AGENT-V2 SHORT total={met_short['total_return']:.2%} excess={met_short['excess_return']:.2%} "
              f"sharpe={met_short['annualized_sharpe']:.2f} mdd={met_short['max_drawdown']:.2%}")
        print(f"采用模型：{agent.adopted_model}；实验已提 {agent.experiments_tried} 个；"
              f"LLM 调用 {agent.llm_calls} 次，回退 {agent.fallbacks} 次，"
              f"大模型决策 {n_llm_decisions}/{n_decisions} 次；回测调用 {agent.backtest_calls} 次；"
              f"trace_id={agent.trace_id}")
    finally:
        agent.close()


def _top5(holdings, scene, last):
    w = holdings[scene][last].sort_values("weight", ascending=False).head(5)
    return ", ".join(f"{c} {x:.1%}" for c, x in zip(w["code"], w["weight"]))


def _interpret(agent, holdings, last, cfg, scene, label, m):
    from llm_client import rule_interpret
    importance = (agent.state.get("model_metrics") or {}).get("importance") or {}
    ctx = {"period": f"{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}",
           "scene": label, "metrics": m, "feature_importance": importance,
           "top_holdings": [(c, float(w)) for c, w in
                            zip(holdings[scene][last].sort_values("weight", ascending=False).head(5)["code"],
                                holdings[scene][last].sort_values("weight", ascending=False).head(5)["weight"])]}
    text = agent._llm(f"interpret_{scene}", [{"role": "user", "content":
        "你是量化投研助手，请基于以下回测事实写一段中文解读与优化建议，"
        "不要编造数据，不要改动数字：\n" + json.dumps(ctx, ensure_ascii=False, default=str)}])
    if text is None:
        return rule_interpret(ctx) + "\n\n[注：大模型调用失败，已回退规则版解读。]"
    return "\n" + text


def _write_agent_report(out_dir, cfg, agent, holdings, last, met_long, met_short,
                        interp_long, interp_short):
    from report import plot_nav
    n_decisions = 0
    n_llm_decisions = 0
    with open(agent.decision_path, encoding="utf-8") as f:
        for line in f:
            n_decisions += 1
            if json.loads(line).get("source") == "llm":
                n_llm_decisions += 1
    experiments = []
    with open(agent.experiment_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                experiments.append(json.loads(line))
    exp_lines = []
    for e in experiments:
        exp_lines.append(
            f"- {e.get('candidate')}（{e.get('label', '')}）：固定切分 {e.get('fixed_corr')}，"
            f"滚动向前 {e.get('wf_mean')}（逐月 {e.get('wf_monthly')}），"
            f"采用={e.get('adopted')}，理由：{e.get('reason', '')}")
    rounds_lines = []
    for r in agent.backtest_rounds:
        rounds_lines.append(f"- 第 {r['round']} 次（{r['scene']}）：{r['metrics']}")
    nav_long = agent.state.get("nav_long")
    nav_short = agent.state.get("nav_short")
    if nav_long is not None:
        nav_long.to_csv(out_dir / "nav_long.csv", index=False)
    if nav_short is not None:
        nav_short.to_csv(out_dir / "nav_short.csv", index=False)
    rows = []
    for scene, h in holdings.items():
        for d, w in h.items():
            for _, r in w.iterrows():
                rows.append({"scene": scene, "date": d, "code": r["code"],
                             "weight": r["weight"], "pred": r["pred"]})
    pd.DataFrame(rows).to_csv(out_dir / "holdings.csv", index=False)
    if nav_long is not None and nav_short is not None:
        plot_nav(nav_long, nav_short, out_dir / "nav_comparison.png")

    cost = cfg["backtest"]["cost_rate_one_way"]
    md = f"""# 量化选股 Agent v2（完整版真 Agent）— 回测报告

- 数据源：{agent.state['source']}（补全版缓存 daily_tushare_filled.parquet，与 v1 全量同一份数据；核实日期 2026-11-10）
- 回测区间：{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}；
  训练窗口 {cfg['data']['train_start']} 至 {cfg['data']['train_end']}；每月月初调仓
- 交易成本假设：单边 {cost:.2%}（假设，见 README）
- 股票池：{agent.state.get('universe_info', '')}
- trace_id：{agent.trace_id}（全部调用与决策见 agent_trace.jsonl、decisions.jsonl、experiments.jsonl）
- Agent 调用：LLM 调用 {agent.llm_calls} 次，回退 {agent.fallbacks} 次；
  调仓决策 {n_decisions} 次，其中大模型决策 {n_llm_decisions} 次，其余为规则回退。
  回测工具调用 {agent.backtest_calls} 次。
- 采用模型：{agent.adopted_model}（基线 RF-7；实验采用规则：固定切分与滚动向前都要比基线好 >0.02）
- 训练样本：{agent.state['train_info']}
- 验证集 RMSE / 相关系数：{agent.state['model_metrics'].get('valid_rmse')} / {agent.state['model_metrics'].get('valid_corr')}
- 特征重要性：{agent.state['model_metrics'].get('importance')}

## 实验循环

{chr(10).join(exp_lines) if exp_lines else "（未跑任何实验）"}

说明：实验只看验证相关系数（固定切分 + 3 折滚动向前），回测收益不作为选实验的标准；
回测只在选定模型后跑，做报告用。

## 回测调用记录

{chr(10).join(rounds_lines) if rounds_lines else "（无）"}

注意：如最终阶段在看到首轮回测后调整过持仓并重跑，第二轮指标是样本内调整后的结果，
不可当成样本外改进；两轮数字都在上面，请对照看。

## 长线场景（月频持有 Top{cfg['portfolio']['long_topn']}）

| 总收益 | {met_long['total_return']:.2%} |
| 基准（沪深300）收益 | {met_long['benchmark_return']:.2%} |
| 超额收益 | {met_long['excess_return']:.2%} |
| 年化夏普 | {met_long['annualized_sharpe']:.2f} |
| 最大回撤 | {met_long['max_drawdown']:.2%} |

## 短线场景（月频调仓 Top{cfg['portfolio']['short_topn']}，更集中）

| 总收益 | {met_short['total_return']:.2%} |
| 基准（沪深300）收益 | {met_short['benchmark_return']:.2%} |
| 超额收益 | {met_short['excess_return']:.2%} |
| 年化夏普 | {met_short['annualized_sharpe']:.2f} |
| 最大回撤 | {met_short['max_drawdown']:.2%} |

## 对照（同一口径，2026-11-16 实测）

| 版本 | 长线总收益 | 短线总收益 |
|---|---|---|
| v1 Agent（DeepSeek-V3.2） | 37.24% | 45.27% |
| 固定流程（补全 7 因子） | 45.89% | 49.72% |
| v2 本次 | {met_long['total_return']:.2%} | {met_short['total_return']:.2%} |

数字差异只写“决策/模型不同”，不写成预测变好：验证相关系数仍接近 0，收益高低是持仓与决策风格的差别。

## 持仓（最后一次调仓 {last.date()}）

长线 Top5：{_top5(holdings, 'long', last)}
短线 Top5：{_top5(holdings, 'short', last)}

## 解读

### 长线

{interp_long}

### 短线

{interp_short}
"""
    (out_dir / "agent_report.md").write_text(md, encoding="utf-8")
    return n_decisions, n_llm_decisions


if __name__ == "__main__":
    main()
