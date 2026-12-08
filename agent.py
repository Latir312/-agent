"""真 Agent 版：以大模型为核心的量化选股 Agent。

与 run_backtest.py（固定流程脚本）的区别：
- 大模型负责编排：给定目标与工具清单，LLM 自己出执行计划（plan），按计划调工具；
  工具失败时 LLM 重新规划（最多重规划 2 次），而不是按写死的顺序跑到底。
- 大模型负责调仓决策：每月调仓日，LLM 读因子信号摘要 + RF 预测 + 组合现状，
  返回 JSON 决策 {topn, exclude, risk_aversion, reasons, confidence}；
  决策与理由原样记入 decisions.jsonl，可审计。
- 大模型负责解读：回测结束后 LLM 写解读与优化推荐；调用失败回退规则版并注明。

数值计算仍由现有确定性模块完成（因子 / 随机森林 / 均值-方差 / 回测），
大模型不直接算数、不直接改数字，保证可复现、可审计。

LLM 只从环境变量读：OPENAI_API_KEY / OPENAI_BASE_URL / LLM_MODEL（OpenAI 兼容接口）。
无 key 或调用失败时：计划用默认计划、调仓用机械 TopN、解读用规则版，
并在 trace 与 decisions 中明确标记 fallback，不假装调用了大模型。

用法：
  .venv/bin/python agent.py [--source tushare|auto|baostock] [--smoke] [--no-llm]
  --smoke：仅回测 2025-08 单月、TopN 减半，用于冒烟验证。
  --no-llm：强制规则回退（不调大模型），用于验证 Agent 骨架与日志。
输出写到 outputs_agent/（不覆盖旧版 outputs/），便于与旧版对照。
"""
import argparse
import copy
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(ROOT / "agent_run.log", mode="w", encoding="utf-8")])
log = logging.getLogger("quant-agent")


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
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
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


# ---------------------------------------------------------------- Agent
class Agent:
    def __init__(self, cfg, agent_cfg, out_dir, no_llm=False):
        self.cfg = cfg
        self.acfg = agent_cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.no_llm = no_llm
        self.trace_path = self.out_dir / "agent_trace.jsonl"
        self.decision_path = self.out_dir / "decisions.jsonl"
        self.trace_f = open(self.trace_path, "w", encoding="utf-8")
        self.decision_f = open(self.decision_path, "w", encoding="utf-8")
        self.state = {}  # 工具间共享的状态：universe/daily/bench/factored/model/...
        self.llm_calls = 0
        self.fallbacks = 0

    def close(self):
        self.trace_f.close()
        self.decision_f.close()

    # -- 日志 ------------------------------------------------------------
    def _trace(self, kind, payload):
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **payload}
        self.trace_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.trace_f.flush()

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

    # -- 工具 ------------------------------------------------------------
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
                          train_info=f"{len(samples)} 条样本，"
                                     f"{samples['date'].min().date()} 至 {samples['date'].max().date()}")
        return {"n_samples": int(len(samples)), "features": feats,
                "valid_rmse": mmetrics["valid_rmse"], "valid_corr": mmetrics["valid_corr"],
                "importance": {k: round(v, 3) for k, v in mmetrics["importance"].items()}}

    def tool_predict(self, args):
        """供计划执行期探查：返回某调仓日的候选预测摘要（不直接用于持仓）。"""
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

    # -- 规划 ------------------------------------------------------------
    DEFAULT_PLAN = [
        {"tool": "fetch_data", "args": {"source": "tushare"}, "why": "先取股票池与日线"},
        {"tool": "build_factors", "args": {}, "why": "再算因子"},
        {"tool": "train_model", "args": {}, "why": "最后训模型"},
    ]

    def plan(self, goal):
        """LLM 出执行计划；失败用默认计划。计划只决定工具与顺序，不决定数值口径。"""
        tool_desc = "\n".join(f"- {n}：{d}" for n, (d, _) in self.TOOLS.items())
        prompt = (
            "你是量化投研 Agent。目标：" + goal + "\n可用工具：\n" + tool_desc +
            "\n请输出 JSON：{\"steps\": [{\"tool\": 工具名, \"args\": {}, \"why\": \"一句话理由\"}]}。"
            "步骤须覆盖取数、建因子、训模型三件事，顺序合理；不要编造工具名和参数。"
            "只输出 JSON，不要解释。")
        text = self._llm("plan", [{"role": "user", "content": prompt}])
        if text is None:
            log.info("计划：LLM 不可用，用默认计划")
            return copy.deepcopy(self.DEFAULT_PLAN)
        try:
            plan = extract_json(text)
            steps = plan["steps"]
            for s in steps:
                if s["tool"] not in self.TOOLS:
                    raise ValueError(f"未知工具 {s['tool']}")
            log.info("计划：LLM 出了 %d 步", len(steps))
            return steps
        except Exception as e:  # noqa: BLE001 - 计划解析失败用默认计划
            log.warning("LLM 计划解析失败，用默认计划：%s", e)
            self._trace("plan_fallback", {"error": str(e)[:300], "raw": (text or "")[:1000]})
            return copy.deepcopy(self.DEFAULT_PLAN)

    def execute_plan(self, goal):
        """执行计划；某步失败时请 LLM 重规划（最多 2 次），仍失败则抛错。"""
        steps = self.plan(goal)
        for attempt in range(self.acfg["llm"]["max_replans"] + 1):
            failed = None
            for s in steps:
                try:
                    self.run_tool(s["tool"], s.get("args", {}))
                except Exception as e:  # noqa: BLE001
                    failed = (s, str(e))
                    break
            if failed is None:
                return
            step, err = failed
            log.warning("工具 %s 失败：%s（第 %d 次重规划）", step["tool"], err, attempt + 1)
            if attempt >= self.acfg["llm"]["max_replans"]:
                raise RuntimeError(f"工具 {step['tool']} 失败且重规划已用完：{err}")
            text = self._llm("replan", [{"role": "user", "content":
                f"执行计划时工具 {step['tool']} 失败，错误：{err}。"
                "请给出修正后的完整执行计划，只输出 JSON {\"steps\": [...]}。"}])
            if text is None:
                raise RuntimeError(f"工具 {step['tool']} 失败且 LLM 不可用：{err}")
            try:
                steps = extract_json(text)["steps"]
            except Exception:
                steps = copy.deepcopy(self.DEFAULT_PLAN)

    # -- 调仓决策 --------------------------------------------------------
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
            "候选股（RF 预测收益降序，前 30 只，因子为截面 z-score）：\n" + "\n".join(cand_lines) +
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tushare", choices=["auto", "tushare", "baostock"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="输出目录（默认 agent_config.yaml 的 output_dir；补全版用 outputs_agent_filled）")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    acfg = yaml.safe_load(open(ROOT / "agent_config.yaml", encoding="utf-8"))
    if args.smoke:
        cfg["data"]["backtest_start"] = "2025-08-01"
        cfg["portfolio"]["long_topn"] = 10
        cfg["portfolio"]["short_topn"] = 5
        log.info("SMOKE 模式：仅回测 2025-08，TopN 减半")

    from backtest import rebalance_dates, run as run_bt
    from factors import snapshot_factors
    from llm_client import rule_interpret
    from model import predict
    from portfolio import mean_variance_weights
    from report import plot_nav

    out_dir = ROOT / (args.outdir or acfg["output_dir"])
    agent = Agent(cfg, acfg, out_dir, no_llm=args.no_llm)
    try:
        goal = (f"复现 2025.6–2025.8 量化选股 Agent 回测：训练 {cfg['data']['train_start']} 至 "
                f"{cfg['data']['train_end']}，回测 {cfg['data']['backtest_start']} 至 "
                f"{cfg['data']['backtest_end']}，每月月初调仓，长线 Top{cfg['portfolio']['long_topn']}、"
                f"短线 Top{cfg['portfolio']['short_topn']}。")
        agent.execute_plan(goal)

        factored = agent.state["factored"]
        bt_rebal = rebalance_dates(agent.state["daily"], cfg["data"]["backtest_start"],
                                   cfg["data"]["backtest_end"])
        log.info("回测调仓日：%s", [str(d.date()) for d in bt_rebal])
        holdings = {"long": {}, "short": {}}
        prev = {"long": [], "short": []}
        for d in bt_rebal:
            snap = snapshot_factors(factored, d)
            pred = predict(agent.state["model"], agent.state["feats"], snap)
            for scene, topn in [("long", cfg["portfolio"]["long_topn"]),
                                ("short", cfg["portfolio"]["short_topn"])]:
                chosen, rec = agent.decide(scene, topn, d, pred, prev[scene])
                cfg_scene = copy.deepcopy(cfg)
                cfg_scene["portfolio"]["risk_aversion"] = rec["risk_aversion"]
                w = mean_variance_weights(chosen, factored, d, cfg_scene)
                holdings[scene][d] = w
                prev[scene] = w["code"].tolist()
                log.info("%s %s Agent 决策：topn=%d exclude=%s ra=%.1f 来源=%s -> 持仓 %d 只",
                         d.date(), scene, rec["topn"], rec["exclude"],
                         rec["risk_aversion"], rec["source"], len(w))

        cost = cfg["backtest"]["cost_rate_one_way"]
        nav_long, met_long = run_bt(agent.state["daily"], agent.state["benchmark"],
                                    holdings["long"], cfg["data"]["backtest_start"],
                                    cfg["data"]["backtest_end"], cost)
        nav_short, met_short = run_bt(agent.state["daily"], agent.state["benchmark"],
                                      holdings["short"], cfg["data"]["backtest_start"],
                                      cfg["data"]["backtest_end"], cost)
        log.info("Agent 长线：%s", met_long)
        log.info("Agent 短线：%s", met_short)

        nav_long.to_csv(out_dir / "nav_long.csv", index=False)
        nav_short.to_csv(out_dir / "nav_short.csv", index=False)
        rows = []
        for scene, h in holdings.items():
            for d, w in h.items():
                for _, r in w.iterrows():
                    rows.append({"scene": scene, "date": d, "code": r["code"],
                                 "weight": r["weight"], "pred": r["pred"]})
        pd.DataFrame(rows).to_csv(out_dir / "holdings.csv", index=False)
        plot_nav(nav_long, nav_short, out_dir / "nav_comparison.png")

        # 解读与报告：LLM 写解读；失败回退规则版
        last = bt_rebal[-1]
        interp_long = _interpret(agent, holdings, last, cfg, "long", "长线 Top20", met_long)
        interp_short = _interpret(agent, holdings, last, cfg, "short", "短线 Top10", met_short)
        n_decisions, n_llm_decisions = _write_agent_report(
                out_dir, cfg, agent, holdings, last, met_long, met_short, cost,
                interp_long, interp_short)
        log.info("完成：%s", sorted(p.name for p in out_dir.iterdir()))
        print(f"AGENT LONG total={met_long['total_return']:.2%} excess={met_long['excess_return']:.2%} "
                f"sharpe={met_long['annualized_sharpe']:.2f} mdd={met_long['max_drawdown']:.2%}")
        print(f"AGENT SHORT total={met_short['total_return']:.2%} excess={met_short['excess_return']:.2%} "
                f"sharpe={met_short['annualized_sharpe']:.2f} mdd={met_short['max_drawdown']:.2%}")
        print(f"LLM 调用 {agent.llm_calls} 次，回退 {agent.fallbacks} 次，"
                f"大模型决策 {n_llm_decisions}/{n_decisions} 次")
    finally:
        agent.close()


def _top5(holdings, scene, last):
    w = holdings[scene][last].sort_values("weight", ascending=False).head(5)
    return ", ".join(f"{c} {x:.1%}" for c, x in zip(w["code"], w["weight"]))


def _interpret(agent, holdings, last, cfg, scene, label, m):
    from llm_client import rule_interpret
    ctx = {"period": f"{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}",
        "scene": label, "metrics": m,
        "feature_importance": agent.state["model_metrics"]["importance"],
        "top_holdings": [(c, float(w)) for c, w in
        zip(holdings[scene][last].sort_values("weight", ascending=False).head(5)["code"],
        holdings[scene][last].sort_values("weight", ascending=False).head(5)["weight"])]}
    text = agent._llm(f"interpret_{scene}", [{"role": "user", "content":
        "你是量化投研助手，请基于以下回测事实写一段中文解读与优化建议，"
        "不要编造数据，不要改动数字：\n" + json.dumps(ctx, ensure_ascii=False, default=str)}])
    if text is None:
        return rule_interpret(ctx) + "\n\n[注：大模型调用失败，已回退规则版解读。]"
    return "\n" + text


def _write_agent_report(out_dir, cfg, agent, holdings, last, met_long, met_short, cost, interp_long, interp_short):
    n_decisions = 0
    n_llm_decisions = 0
    with open(agent.decision_path, encoding="utf-8") as f:
        for line in f:
            n_decisions += 1
            if json.loads(line).get("source") == "llm":
                n_llm_decisions += 1
    md = f"""# 量化选股 Agent（真 Agent 版）— 回测报告

- 数据源：{agent.state['source']}（核实日期 2026-11-10）
- 回测区间：{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}；
  训练窗口 {cfg['data']['train_start']} 至 {cfg['data']['train_end']}；每月月初调仓
- 交易成本假设：单边 {cost:.2%}（假设，见 README）
- 股票池：{agent.state.get('universe_info', '')}
- Agent 调用：LLM 调用 {agent.llm_calls} 次，回退 {agent.fallbacks} 次；
  调仓决策 {n_decisions} 次，其中大模型决策 {n_llm_decisions} 次，其余为规则回退。
  全部调用与决策见 agent_trace.jsonl 与 decisions.jsonl。
- 训练样本：{agent.state['train_info']}
- 验证集 RMSE / 相关系数：{agent.state['model_metrics'].get('valid_rmse')} / {agent.state['model_metrics'].get('valid_corr')}
- 特征重要性：{agent.state['model_metrics'].get('importance')}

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

## 持仓（最后一次调仓 {last.date()}）

长线 Top5：{_top5(holdings, 'long', last)}
短线 Top5：{_top5(holdings, 'short', last)}

## 解读

### 长线

{interp_long}

### 短线

{interp_short}

## 与旧版（固定流程脚本）对比

旧版（7 因子补全版固定流程，outputs_filled/，2025.6–2025.8 实测）：长线总收益 45.89%、超额 29.15%、夏普 7.17、回撤 -2.36%；
短线总收益 49.72%、超额 32.99%、夏普 7.52、回撤 -2.32%；基准 16.74%。
（3 因子版旧数字见 README“真实回测结果”：长线 39.99%/短线 39.98%。）
本版与旧版口径一致（同一代理池、同一因子、同一模型超参、同一成本假设），
唯一差别是大模型参与编排与调仓决策；数字差异来自决策不同，不是调参。
"""
    (out_dir / "agent_report.md").write_text(md, encoding="utf-8")
    return n_decisions, n_llm_decisions


if __name__ == "__main__":
    main()
