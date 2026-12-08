"""适配层：量化引擎——全部确定性数值逻辑（v2 的 Agent 类去掉 ReAct 循环的部分）。

这里的代码就是 v2 的 Agent：工具实现、实验评价、调仓决策、组合优化、
回测调用、固定顺序兜底，数值逻辑一个字没改。唯一的变化是：
1. LLM 调用（_llm）抽出去了，改成注入的 LlmCaller（app/llm.py），
   decide() 里调 self.llm.call()；
2. ReAct 循环（run_react / _dispatch_tool）抽出去了，改成 app/service.py；
3. 新增策略选因子：select_factors / factor_set_is_bad / _record_factor_attempt，
   以及 next_step() 里的策略分支。
4. _evaluate_candidate 拆成 _evaluate_feats（按任意因子集评价），
   评价代码本身一字不改，只是参数化——基线走 _evaluate_candidate 时
   传 TRUE7，与 v2 完全一致。

ROOT 是 quant-agent-repro（确定性模块 run_backtest / factors / model /
portfolio / backtest / report / llm_client 都在那里，只 import、不改）。
"""
from __future__ import annotations

import copy
import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ..domain import (
    ALLOWED_EXPERIMENTS,
    CATALOG_NAMES,
    DEFAULT_FACTORS,
    MAX_FACTOR_SWAPS,
    MAX_FACTORS,
    MIN_FACTORS,
    PRICE3,
    TRUE7,
    DecisionRecord,
    ExperimentRecord,
    FactorAttemptRecord,
    default_factors_for_strategy,
)
from .model_clients import extract_json

ROOT = Path(__file__).resolve().parents[3]
log = logging.getLogger("quant-agent-v3")


class QuantEngine:
    """确定性引擎：状态 + 工具实现 + 实验评价 + 决策 + 固定顺序兜底。

    不认识模型客户端的类：LLM 只通过注入的 LlmCaller（self.llm）调；
    循环只通过 next_step/reset_steps/mark_step 三个方法与 service 打交道。
    """

    def __init__(self, cfg, acfg, out_dir, strategy=None, trace=None, llm=None):
        self.cfg = cfg
        self.acfg = acfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.strategy = strategy
        self.trace = trace
        self.llm = llm
        self.trace_id = uuid.uuid4().hex[:12]
        if self.trace is not None:
            self.trace.trace_id = self.trace_id
        self.decision_path = self.out_dir / "decisions.jsonl"
        self.experiment_path = self.out_dir / "experiments.jsonl"
        self.factor_path = self.out_dir / "factor_attempts.jsonl"
        self.decision_f = open(self.decision_path, "w", encoding="utf-8")
        self.experiment_f = open(self.experiment_path, "w", encoding="utf-8")
        self.factor_f = open(self.factor_path, "w", encoding="utf-8")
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
        # 在岗模型 {name, fixed_corr, wf_mean}：实验采用规则的比较对象。
        # train_model 训完基线后在岗=基线；策略模式训完策略 RF 后在岗=策略 RF；
        # 实验被采用后在岗=该候选。默认模式在岗一直是基线，规则与改前等价。
        self.incumbent = None
        self.max_experiments = self.acfg.get("experiments", {}).get("max_experiments", 2)
        self.max_backtests = self.acfg.get("backtest", {}).get("max_backtests", 2)
        self._phase_done = set()
        # 自主模式开关（main.py 的 --autonomous 才打开）：decide 校验失败时多给
        # 模型 2 次带错误反馈的重出机会（见 decide），默认模式保持一次就回退。
        self.autonomous = False
        # 跨轮教训文本（main.py 自主模式从 lessons.md 读进来，拼进 decide 提示词）；
        # 默认模式为空，decide 提示词一个字都不变。
        self.lessons_text = ""
        # 策略选因子状态
        self.selected_factors = None  # select_factors 选中的因子名列表
        self.factor_swaps = 0         # 换因子轮数（首次选不计，之后每次计 1，上限 2）
        self.factor_attempts = []     # FactorAttemptRecord 列表（写 factor_attempts.jsonl）

    def close(self):
        self.decision_f.close()
        self.experiment_f.close()
        self.factor_f.close()

    # -- 记录 ------------------------------------------------------------
    def _record_experiment(self, rec: ExperimentRecord):
        self.experiment_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        self.experiment_f.flush()

    def _record_factor_attempt(self, factors, fixed_corr, wf_monthly, wf_mean, base,
                               is_bad, reason, adopted_as_model, note=""):
        rec = FactorAttemptRecord(
            n=len(self.factor_attempts) + 1, factors=list(factors),
            fixed_corr=fixed_corr, wf_mean=wf_mean, wf_monthly=wf_monthly,
            baseline_fixed_corr=base["fixed_corr"] if base else None,
            baseline_wf_mean=base["wf_mean"] if base else None,
            is_bad=is_bad, reason=reason, adopted_as_model=adopted_as_model, note=note)
        self.factor_attempts.append(rec)
        self.factor_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        self.factor_f.flush()
        self.trace.record("factor_attempt", {"n": rec.n, "factors": list(factors),
                                             "fixed_corr": fixed_corr, "wf_mean": wf_mean,
                                             "is_bad": is_bad, "reason": reason})
        return rec

    # -- 固定顺序兜底（service 与 RuleModelClient 都调这三个方法） ---------
    def reset_steps(self):
        self._phase_done = set()

    def mark_step(self, tool, scene):
        self._phase_done.add((tool, scene or ""))

    def next_step(self, phase, ctx):
        """无 LLM 时的确定性 fallback：按固定顺序走完本轮，返回 (tool, args) 或 None。"""
        ctx = ctx or {}
        if phase == "setup":
            if self.strategy is not None and self.selected_factors is None:
                facs, _ = default_factors_for_strategy(self.strategy)
                return ("select_factors", {"factors": facs})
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
        if phase == "autonomous":
            # 自主模式的无 LLM 固定顺序（只供 RuleModelClient 冒烟走完循环）：
            # 取数→建因子→训基线→按调仓日逐个 decide+optimize→回测。
            # 不用 _phase_done（它是 (tool, scene) 二元组，不分日期，单循环里
            # 三个调仓日会撞），直接按 decisions/holdings 的实际状态判断做到哪了。
            if self.strategy is not None and self.selected_factors is None:
                facs, _ = default_factors_for_strategy(self.strategy)
                return ("select_factors", {"factors": facs})
            if "universe" not in self.state:
                return ("fetch_data", {"source": ctx.get("source", "tushare")})
            if "factored" not in self.state:
                return ("build_factors", {})
            if "model" not in self.state:
                return ("train_model", {})
            if not self.bt_rebal:
                from backtest import rebalance_dates
                self.bt_rebal = rebalance_dates(self.state["daily"],
                                                self.cfg["data"]["backtest_start"],
                                                self.cfg["data"]["backtest_end"])
            for d in self.bt_rebal:
                ds = str(d.date())
                if ("long", ds) not in self.decisions:
                    return ("decide_rebalance", {"scene": "long", "date": ds})
                if ("short", ds) not in self.decisions:
                    return ("decide_rebalance", {"scene": "short", "date": ds})
                if d not in self.holdings["long"]:
                    return ("optimize_weights", {"scene": "long", "date": ds})
                if d not in self.holdings["short"]:
                    return ("optimize_weights", {"scene": "short", "date": ds})
            if self.backtest_calls == 0:
                return ("run_backtest", {"scene": "both"})
            return None
        return None

    # -- 策略选因子（v3 新增） --------------------------------------------
    def strategy_default_factors(self):
        """策略的默认因子集 + 说明（无 LLM 时的固定顺序用）。"""
        return default_factors_for_strategy(self.strategy)

    def select_factors(self, factors):
        """选因子：校验名字都在目录里、数量 3–10 个。失败抛 ValueError，
        由 service 包成 error 观测还给模型（审核员也会先拦一道）。"""
        names = [str(f).strip() for f in (factors or [])]
        unknown = [f for f in names if f not in CATALOG_NAMES]
        if unknown:
            raise ValueError(f"未知因子：{', '.join(unknown)}，可选：{', '.join(CATALOG_NAMES)}")
        if len(names) < MIN_FACTORS or len(names) > MAX_FACTORS:
            raise ValueError(f"因子数量须在 {MIN_FACTORS}–{MAX_FACTORS} 个之间，当前 {len(names)} 个")
        if len(set(names)) != len(names):
            raise ValueError("因子名有重复")
        if self.selected_factors is not None:
            self.factor_swaps += 1
        self.selected_factors = names
        return {"factors": names, "n_factors": len(names),
                "is_swap": self.factor_swaps > 0, "swaps_used": self.factor_swaps,
                "swaps_remaining": MAX_FACTOR_SWAPS - self.factor_swaps,
                "note": "选完请调 train_model 重训并看验证相关系数；"
                        "验证不好可再换一轮，最多换 2 轮。"}

    def factor_set_is_bad(self, fixed, wf, base):
        """因子集“不好”的写死判定（与 v2 的实验采用门槛同一口径）。

        不好 =（固定切分与滚动向前都低于 0.02）或（两项没有同时比基线好 >0.02）。
        返回 (is_bad, reason)。注意：这只是判定，换不换由模型决定；
        换完仍不好时报告里必须明写“结果不好”。
        """
        if fixed is None or wf is None:
            return True, "验证数缺失（固定切分或滚动向前算不出），无法证明因子集有效"
        bf = base["fixed_corr"] if base else None
        bw = base["wf_mean"] if base else None
        reasons = []
        if fixed < 0.02 and wf < 0.02:
            reasons.append(f"固定切分 {fixed:.4f} 与滚动向前 {wf:.4f} 都低于 0.02")
        if bf is None or bw is None or not (fixed > bf + 0.02 and wf > bw + 0.02):
            reasons.append(f"未同时比基线好 >0.02：固定切分 {fixed:.4f}（基线 {bf}），"
                           f"滚动向前 {wf:.4f}（基线 {bw}）")
        if reasons:
            return True, "；".join(reasons)
        return False, ""

    # -- 工具：原 4 个（与 v1/v2 同语义） ----------------------------------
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
        # 策略模式：只用选中的因子列训练。列投影 + train(features=...) 双保险：
        # 投影去掉非选中列，train 再按选中列表取 feats（FEATURES 默认只含 7 个，
        # 不传 features 的话扩池的新因子训不进去）。
        if self.strategy is not None and self.selected_factors:
            keep = ["date", "code", "label"] + [f for f in self.selected_factors
                                                if f in samples.columns]
            train_df = samples[keep]
            train_feats = list(self.selected_factors)
        else:
            train_df = samples
            train_feats = None
        model, feats, mmetrics = train(train_df, self.cfg, features=train_feats)
        self.state.update(model=model, feats=feats, model_metrics=mmetrics,
                          train_samples=samples,
                          train_info=f"{len(samples)} 条样本，"
                                     f"{samples['date'].min().date()} 至 {samples['date'].max().date()}")
        # 基线评价（RF-7，与 train() 同一切分口径 + 3 折滚动向前），供实验采用规则对照。
        # 只算一次：换因子重训时复用，不重复记基线。
        if self.baseline_eval is None:
            base = self._evaluate_candidate("rf_7_baseline", samples)
            self.baseline_eval = base
            self.incumbent = {"name": "rf_7_baseline",
                              "fixed_corr": base["fixed_corr"], "wf_mean": base["wf_mean"]}
            self._record_experiment(ExperimentRecord(
                candidate="rf_7_baseline", label="基线 RF 7 因子",
                fixed_corr=base["fixed_corr"], wf_mean=base["wf_mean"],
                wf_monthly=base["wf_monthly"], n_valid=base["n_valid"],
                adopted=True, reason="基线，默认在岗；候选须两项都比当前在岗模型好 >0.02 才替换"
                                     "（默认模式在岗的就是基线）"))
        else:
            base = self.baseline_eval
        result = {"n_samples": int(len(samples)), "features": feats,
                  "valid_rmse": mmetrics["valid_rmse"], "valid_corr": mmetrics["valid_corr"],
                  "importance": {k: round(v, 3) for k, v in mmetrics["importance"].items()},
                  "baseline_fixed_corr": round(base["fixed_corr"], 4) if base["fixed_corr"] is not None else None,
                  "baseline_wf_mean": round(base["wf_mean"], 4) if base["wf_mean"] is not None else None}
        if self.strategy is not None and self.selected_factors:
            # 评估当前因子集：固定切分就是 train() 的 valid_corr（同一条切分），
            # 滚动向前单独算（与 _evaluate_candidate 同一套折划分）。
            ev = self._evaluate_feats(feats, "rf", "raw", samples)
            fixed, wf = ev["fixed_corr"], ev["wf_mean"]
            bad, bad_reason = self.factor_set_is_bad(fixed, wf, base)
            # 策略 RF 就是当前在岗模型：实验采用规则从此对着它比（不再对着基线），
            # 这样策略因子训出的模型才有机会被挑战、被替换，而不是一开始就被实验覆盖。
            self.incumbent = {"name": "rf_strategy", "fixed_corr": fixed, "wf_mean": wf}
            self.adopted_model = "rf_strategy"
            mapped, mapping_note = default_factors_for_strategy(self.strategy)
            note = mapping_note if mapped == list(self.selected_factors) else "模型自选的因子集"
            self._record_factor_attempt(feats, fixed, ev["wf_monthly"], wf, base,
                                        bad, bad_reason, adopted_as_model=True, note=note)
            result.update({"factor_set": feats,
                           "factor_fixed_corr": round(fixed, 4) if fixed is not None else None,
                           "factor_wf_mean": round(wf, 4) if wf is not None else None,
                           "factor_is_bad": bad, "bad_reason": bad_reason,
                           "swaps_remaining": MAX_FACTOR_SWAPS - self.factor_swaps,
                           "hint": ("验证不好，可再调 select_factors 换一轮因子重训"
                                    "（最多换 2 轮），或继续跑实验/回测；回测收益不参与选因子。"
                                    if bad else "验证尚可，可继续跑实验/回测。")})
        else:
            # 默认模式也记一套因子尝试（就是基线 7 因子），报告里的“因子尝试记录”才有内容；
            # 只记一次（换因子不走这条分支）。
            if not self.factor_attempts:
                bad, bad_reason = self.factor_set_is_bad(base["fixed_corr"], base["wf_mean"], base)
                self._record_factor_attempt(list(TRUE7), base["fixed_corr"], base["wf_monthly"],
                                            base["wf_mean"], base, bad, bad_reason,
                                            adopted_as_model=True, note="默认 7 因子，未启用 --strategy")
        return result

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

    def _evaluate_feats(self, feats, kind, target, samples):
        """固定切分 + 3 折滚动向前验证（v2 _evaluate_candidate 的本体，只是参数化了）。
        只用训练期样本，无前视。"""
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
        return {"feats": avail, "kind": kind, "target": target,
                "fixed_corr": fixed_corr, "wf_mean": wf_mean,
                "wf_monthly": monthly, "n_valid": int(len(va)), "n_folds": len(monthly)}

    def _evaluate_candidate(self, name, samples):
        """按候选名评价（v2 原样）：基线固定走 TRUE7/rf/raw，其余查允许清单；
        histgbr_strategy 是动态候选，评价时按当前选中的策略因子解析。"""
        if name == "histgbr_strategy":
            if not self.selected_factors:
                raise ValueError("未选策略因子，不能跑 histgbr_strategy（须先调 select_factors）")
            feats, kind, target = list(self.selected_factors), "histgbr", "raw"
        elif name == "rf_7_baseline":
            feats, kind, target = TRUE7, "rf", "raw"
        else:
            spec = ALLOWED_EXPERIMENTS.get(name)
            if spec is None or spec.get("feats") is None:
                raise ValueError(f"实验 {name} 不在允许清单里")
            feats, kind, target = spec["feats"], spec["kind"], spec["target"]
        ev = self._evaluate_feats(feats, kind, target, samples)
        ev["candidate"] = name
        return ev

    def _run_experiment(self, candidate, source="llm"):
        """跑一个候选实验并按写死规则判定采用/丢弃。返回摘要 dict。"""
        max_exp = self.acfg.get("experiments", {}).get("max_experiments", 2)
        if self.baseline_eval is None:
            raise RuntimeError("基线尚未训练（须先调 train_model），不能跑实验")
        if self.incumbent is None:
            raise RuntimeError("在岗模型尚未设定（须先调 train_model），不能跑实验")
        if candidate not in ALLOWED_EXPERIMENTS:
            raise ValueError(f"实验 {candidate} 不在允许清单里：{sorted(ALLOWED_EXPERIMENTS)}")
        if self.experiments_tried >= max_exp:
            raise RuntimeError(f"实验预算已用完（最多 {max_exp} 个），不再接受新实验")
        self.experiments_tried += 1
        delta = self.acfg.get("experiments", {}).get("adoption_delta", 0.02)
        base = self.baseline_eval  # 只记进记录当参照；比较对象是在岗模型 inc
        inc = self.incumbent
        try:
            ev = self._evaluate_candidate(candidate, self.state["train_samples"])
        except Exception as e:  # noqa: BLE001 - 实验失败记 trace 后跳过，不中断主流程
            self.trace.record("experiment_fail", {"candidate": candidate, "error": str(e)[:500]})
            self._record_experiment(ExperimentRecord(
                candidate=candidate, label=ALLOWED_EXPERIMENTS[candidate]["label"],
                source=source, adopted=False, reason=f"实验执行失败，已跳过：{e}"))
            return {"candidate": candidate, "adopted": False,
                    "reason": f"实验执行失败，已跳过：{e}"}
        fixed, wf = ev["fixed_corr"], ev["wf_mean"]
        # 采用规则：挑战者须两项都比当前在岗模型好 >delta（默认模式在岗=基线，规则与改前等价；
        # 策略模式在岗=策略 RF，所以 histgbr_7 这类通用候选要赢过策略 RF 才能替换它）。
        reasons = []
        if fixed is None or inc["fixed_corr"] is None or not (fixed > inc["fixed_corr"] + delta):
            reasons.append(f"固定切分 {fixed} 未比在岗模型 {inc['name']} {inc['fixed_corr']} 好 >{delta}")
        if wf is None or inc["wf_mean"] is None or not (wf > inc["wf_mean"] + delta):
            reasons.append(f"滚动向前 {wf} 未比在岗模型 {inc['name']} {inc['wf_mean']} 好 >{delta}")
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
            self.incumbent = {"name": candidate, "fixed_corr": fixed, "wf_mean": wf}
            reason = (f"两项都比在岗模型 {inc['name']} 好 >{delta}：固定切分 {fixed:.4f}"
                      f"（在岗 {inc['fixed_corr']:.4f}），"
                      f"滚动向前 {wf:.4f}（在岗 {inc['wf_mean']:.4f}），已采用")
        else:
            reason = "丢弃：" + "；".join(reasons)
        self._record_experiment(ExperimentRecord(
            candidate=candidate, label=ALLOWED_EXPERIMENTS[candidate]["label"],
            source=source, fixed_corr=fixed, wf_mean=wf,
            wf_monthly=ev["wf_monthly"], n_valid=ev["n_valid"],
            baseline_fixed_corr=base["fixed_corr"], baseline_wf_mean=base["wf_mean"],
            incumbent=inc["name"], incumbent_fixed_corr=inc["fixed_corr"],
            incumbent_wf_mean=inc["wf_mean"],
            adopted=adopted, reason=reason))
        self.trace.record("experiment_done", {"candidate": candidate, "fixed_corr": fixed,
                                              "wf_mean": wf, "adopted": adopted, "reason": reason,
                                              "incumbent": inc["name"]})
        return {"candidate": candidate, "fixed_corr": round(fixed, 4) if fixed is not None else None,
                "wf_mean": round(wf, 4) if wf is not None else None,
                "adopted": adopted, "reason": reason}

    def tool_run_experiment(self, args):
        return self._run_experiment(str(args.get("candidate", "")).strip(), source="llm")

    # -- 调仓决策（与 v1/v2 同逻辑：LLM 给 JSON，校验失败回退机械 TopN；
    # 自主模式多给 2 次带错误反馈的重出机会，仍不行才回退） ----------------
    def decide(self, scene, topn_limit, date, pred, prev_codes):
        """LLM 做本次调仓决策；失败回退机械 TopN。返回 (codes_df, decision_record)。

        自主模式（self.autonomous）：校验失败时把错误还给模型再出一次，
        最多 3 次（首轮 + 2 次重试），仍不行才回退；默认模式保持一次就回退。
        """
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
        if self.lessons_text:
            prompt += "\n历史教训（前几轮跑出来的，别再犯）：\n" + self.lessons_text
        # topn=0 已在多轮里重复犯：主提示词只写了“不得超过上限”，没写下限；
        # 默认模式也直接提醒（教训本第 1 条），不只靠自主模式的 lessons_text。
        prompt += f"\ntopn 须是 1 到 {topn_limit} 之间的整数，topn=0 无效。"
        rec_base = {"scene": scene, "date": str(date.date()), "topn_limit": topn_limit}
        attempts = 3 if self.autonomous else 1
        rec = None
        last_error = None
        for attempt in range(attempts):
            attempt_prompt = prompt
            if attempt > 0:
                attempt_prompt += (
                    f"\n上一次输出无效（{last_error}），请只输出合法 JSON："
                    f"topn 须是 1 到 {topn_limit} 之间的整数，"
                    "risk_aversion 须在 3 到 8 之间，exclude 只能是候选内的代码。")
            text = self.llm.call(f"decide_{scene}_{date.date()}",
                                 [{"role": "user", "content": attempt_prompt}])
            if text is None:
                rec = DecisionRecord(**rec_base, source="rule_fallback",
                                     topn=topn_limit, exclude=[],
                                     risk_aversion=self.cfg["portfolio"]["risk_aversion"],
                                     reasons="LLM 不可用，机械取预测收益 TopN。", confidence="low")
                self.decision_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                self.decision_f.flush()
                return pred.head(topn_limit), rec.to_dict()
            try:
                dec = extract_json(text)
                topn = int(dec["topn"])
                exclude = [c for c in dec.get("exclude", []) if c in set(pred["code"])]
                ra = float(dec.get("risk_aversion", self.cfg["portfolio"]["risk_aversion"]))
                if not (1 <= topn <= topn_limit):
                    raise ValueError(f"topn={topn} 超出 [1, {topn_limit}]")
                if not (3.0 <= ra <= 8.0):
                    raise ValueError(f"risk_aversion={ra} 超出 [3, 8]")
                rec = DecisionRecord(**rec_base, source="llm", topn=topn, exclude=exclude,
                                     risk_aversion=ra, reasons=dec.get("reasons", ""),
                                     confidence=dec.get("confidence", ""))
                break
            except Exception as e:  # noqa: BLE001 - 决策解析/校验失败
                last_error = e
                if attempt < attempts - 1:
                    log.warning("调仓决策第 %d 次无效，重试：%s", attempt + 1, e)
                    self.trace.record("decide_retry", {"scene": scene, "date": str(date.date()),
                                                       "attempt": attempt + 1,
                                                       "error": str(e)[:300],
                                                       "raw": (text or "")[:1000]})
                    continue
                log.warning("调仓决策解析失败，回退机械 TopN：%s", e)
                self.trace.record("decide_fallback", {"scene": scene, "date": str(date.date()),
                                                      "error": str(e)[:300], "raw": (text or "")[:1000]})
                rec = DecisionRecord(**rec_base, source="rule_fallback",
                                     topn=topn_limit, exclude=[],
                                     risk_aversion=self.cfg["portfolio"]["risk_aversion"],
                                     reasons=f"LLM 决策无效（{e}），机械取预测收益 TopN。", confidence="low")
        self.decision_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        self.decision_f.flush()
        chosen = pred[~pred["code"].isin(rec.exclude)].head(rec.topn)
        return chosen, rec.to_dict()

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
            self.trace.record("optimize_fallback", {"scene": scene, "date": str(d.date()),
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
        self.trace.record("backtest_done", {"round": self.backtest_calls, "scene": scene,
                                            "metrics": {s: out[s] for s in scenes}})
        return out
