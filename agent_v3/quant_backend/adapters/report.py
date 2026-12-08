"""适配层：报告写出器。v2 的 _interpret / _write_agent_report 原样搬过来，
只改三处：标题里的 v2→v3、对照表里的“v2 本次”→“v3 本次”，
新增一节“因子尝试记录”（v3 的因子循环用）。

字段名、数字格式、解读逻辑一字不改。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _top5(holdings, scene, last):
    w = holdings[scene][last].sort_values("weight", ascending=False).head(5)
    return ", ".join(f"{c} {x:.1%}" for c, x in zip(w["code"], w["weight"]))


def interpret(engine, llm, holdings, last, cfg, scene, label, m):
    """LLM 写解读；失败回退规则版（与 v2 的 _interpret 同逻辑）。"""
    from llm_client import rule_interpret
    importance = (engine.state.get("model_metrics") or {}).get("importance") or {}
    ctx = {"period": f"{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}",
           "scene": label, "metrics": m, "feature_importance": importance,
           "top_holdings": [(c, float(w)) for c, w in
                            zip(holdings[scene][last].sort_values("weight", ascending=False).head(5)["code"],
                                holdings[scene][last].sort_values("weight", ascending=False).head(5)["weight"])]}
    text = llm.call(f"interpret_{scene}", [{"role": "user", "content":
        "你是量化投研助手，请基于以下回测事实写一段中文解读与优化建议，"
        "不要编造数据，不要改动数字：\n" + json.dumps(ctx, ensure_ascii=False, default=str)}])
    if text is None:
        return rule_interpret(ctx) + "\n\n[注：大模型调用失败，已回退规则版解读。]"
    return "\n" + text


def _factor_section(engine):
    """“因子尝试记录”一节。策略模式下最终因子集仍不好时，必须明写“结果不好”，
    写清楚验证相关系数是多少、换过哪几套因子、为什么不好，不许把差结果写成好结果。
    默认模式（未启用 --strategy）只记一套，不写“结果不好”的结论句——
    v2 的报告本来就没有这句，数字（验证相关系数 -0.004）已在报告头里明写。
    """
    attempts = engine.factor_attempts
    if not attempts:
        return "（未记录任何因子尝试）"
    lines = []
    for a in attempts:
        d = a.to_dict()
        lines.append(
            f"- 第 {d['n']} 套（{', '.join(d['factors'])}）：固定切分 {d['fixed_corr']}，"
            f"滚动向前 {d['wf_mean']}（逐月 {d['wf_monthly']}），"
            f"是否不好={d['is_bad']}，理由：{d['reason'] or '—'}"
            + (f"，备注：{d['note']}" if d.get("note") else ""))
    if engine.strategy is not None and attempts:
        last = attempts[-1].to_dict()
        if last["is_bad"]:
            tried = "；".join(f"第 {a.to_dict()['n']} 套（{', '.join(a.to_dict()['factors'])}）"
                             for a in attempts)
            lines.append("")
            lines.append(f"**结果不好**：策略“{engine.strategy}”换过 {len(attempts)} 套因子"
                         f"（{tried}），最终一套的验证相关系数仍是固定切分 "
                         f"{last['fixed_corr']}、滚动向前 {last['wf_mean']}，"
                         f"判定不好的原因是：{last['reason']}。回测收益不参与选因子，"
                         f"下面回测部分的数字只是报告，不代表因子找到了信号。")
        else:
            lines.append("")
            lines.append(f"最终一套因子验证通过（固定切分 {last['fixed_corr']}、"
                         f"滚动向前 {last['wf_mean']}），未触发“结果不好”。")
    return "\n".join(lines)


def write_agent_report(out_dir, cfg, engine, holdings, last, met_long, met_short,
                       interp_long, interp_short, llm_calls, fallbacks):
    """写 agent_report.md / nav csv / holdings.csv / nav 图（与 v2 的 _write_agent_report 同格式）。"""
    from report import plot_nav
    out_dir = Path(out_dir)
    n_decisions = 0
    n_llm_decisions = 0
    with open(engine.decision_path, encoding="utf-8") as f:
        for line in f:
            n_decisions += 1
            if json.loads(line).get("source") == "llm":
                n_llm_decisions += 1
    experiments = []
    with open(engine.experiment_path, encoding="utf-8") as f:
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
    for r in engine.backtest_rounds:
        rounds_lines.append(f"- 第 {r['round']} 次（{r['scene']}）：{r['metrics']}")
    nav_long = engine.state.get("nav_long")
    nav_short = engine.state.get("nav_short")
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
    md = f"""# 量化选股 Agent v3（视频三层架构重构）— 回测报告

- 数据源：{engine.state['source']}（补全版缓存 daily_tushare_filled.parquet，与 v1 全量同一份数据；核实日期 2026-11-10）
- 回测区间：{cfg['data']['backtest_start']} 至 {cfg['data']['backtest_end']}；
  训练窗口 {cfg['data']['train_start']} 至 {cfg['data']['train_end']}；每月月初调仓
- 交易成本假设：单边 {cost:.2%}（假设，见 README）
- 股票池：{engine.state.get('universe_info', '')}
- trace_id：{engine.trace_id}（全部调用与决策见 agent_trace.jsonl、decisions.jsonl、experiments.jsonl）
- Agent 调用：LLM 调用 {llm_calls} 次，回退 {fallbacks} 次；
  调仓决策 {n_decisions} 次，其中大模型决策 {n_llm_decisions} 次，其余为规则回退。
  回测工具调用 {engine.backtest_calls} 次。
- 采用模型：{engine.adopted_model}（实验采用规则：固定切分与滚动向前都要比当前在岗模型好 >0.02；在岗模型初始为基线 RF-7，策略模式训完策略 RF 后在岗=策略 RF）
- 训练样本：{engine.state['train_info']}
- 验证集 RMSE / 相关系数：{engine.state['model_metrics'].get('valid_rmse')} / {engine.state['model_metrics'].get('valid_corr')}
- 特征重要性：{engine.state['model_metrics'].get('importance')}

## 实验循环

{chr(10).join(exp_lines) if exp_lines else "（未跑任何实验）"}

说明：实验只看验证相关系数（固定切分 + 3 折滚动向前），回测收益不作为选实验的标准；
回测只在选定模型后跑，做报告用。

## 因子尝试记录

{_factor_section(engine)}

说明：换因子只看验证相关系数（固定切分 + 3 折滚动向前，与实验采用同一口径），
回测收益绝不参与选因子；最多换 2 轮（总共最多 3 套因子集）。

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
| v3 本次 | {met_long['total_return']:.2%} | {met_short['total_return']:.2%} |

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
