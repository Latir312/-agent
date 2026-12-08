"""组装根 Composition Root：整个 v3 系统唯一知道具体类的地方。

换模型 / 换存储 / 换入口，只改这里。视频的原话，v3 照搬：
- 默认模型走硅基流动（base_url 默认 https://api.siliconflow.cn/v1，
  model 默认 deepseek-ai/DeepSeek-V3.2），均可被环境变量覆盖；
- key 只从环境变量 OPENAI_API_KEY 读，绝不写进任何文件；
- 不带 --no-llm 且无 key 时明确报错退出（v3 特意改的，见 AGENT_V3.md：
  v2 是逐调用回退仍出数，v3 不让假模型静默出数；--no-llm 才是明确的规则替身模式）。

用法（与 v2 的 main() 参数一致，另加 --strategy / --autonomous）：
  .venv/bin/python agent_v3/main.py [--source tushare|auto|baostock] [--smoke] [--no-llm]
      [--outdir DIR] [--experiments rf_rank_7,histgbr_7] [--strategy "策略描述"]
      [--autonomous]
  --smoke：仅回测 2025-08 单月、TopN 减半，用于冒烟验证。
  --no-llm：强制规则替身（RuleModelClient），不调大模型。
  --strategy：策略描述，如 "动量"、"低估值价值股"；不传时默认走 v2 的 7 因子行为。
  --autonomous：自主模式——一个开放循环，模型自己定顺序、自己写计划
      （update_plan）、自己记教训（record_lesson），不再分 setup/调仓/final
      三段；默认模式（不带）一行都不动。输出默认 outputs_agent_v3_full_auto/。
输出默认写 outputs_agent_v3/（不碰 v2 的 outputs_agent_v2/）。
"""
import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(HERE / "agent_v3_run.log", mode="w", encoding="utf-8")])
log = logging.getLogger("quant-agent-v3")

SYSTEM_PROMPT = (
    "你是量化投研 Agent。直接调用提供的工具来完成目标，不要只回文字、"
    "不要输出 JSON 文本。每步调用一个工具，调用前把这步为什么用一句话写在回复文字里；"
    "本轮做完就调用 finish 结束。\n"
    "规则：只调白名单里的工具；工具返回是上一步的真实结果，下一步必须根据它决定；"
    "不要编造工具名、参数、数字；实验只能从 run_experiment 的允许清单里选，"
    "最多 2 个，回测收益不能作为选实验的标准。")

REBALANCE_TOOLS = ["predict_returns", "decide_rebalance", "optimize_weights", "finish"]
FINAL_TOOLS = ["decide_rebalance", "optimize_weights", "run_backtest", "finish"]


def build_system_prompt(strategy):
    if not strategy:
        return SYSTEM_PROMPT
    from quant_backend.domain import CATALOG_TEXT
    return (SYSTEM_PROMPT +
            f"\n策略模式：用户策略是“{strategy}”。先调 select_factors 从因子目录里选 "
            "3–10 个与策略相关的因子，只能选目录里的名字。\n" + CATALOG_TEXT +
            "\n换因子规则：train_model 返回的因子集验证（固定切分 + 3 折滚动向前）如果不好"
            "（两项都低于 0.02，或两项没有同时比基线好 >0.02），可以再调 select_factors "
            "换一轮因子重训，最多换 2 轮（总共最多 3 套因子集）；换完仍不好就如实继续，"
            "不要编造好结果。回测收益绝不参与选因子/选实验。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tushare", choices=["auto", "tushare", "baostock"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--outdir", default=None,
                    help="输出目录（默认 outputs_agent_v3，不碰 v2 的输出目录）")
    ap.add_argument("--experiments", default=None,
                    help="测试钩子：逗号分隔的候选实验名（最多 2 个），不经 LLM 直接跑，"
                         "用于无 key 环境下验证实验评价代码；正式全量跑不加")
    ap.add_argument("--strategy", default=None,
                    help="策略描述，如 \"动量\"、\"低估值价值股\"；不传时默认走 v2 的 7 因子行为")
    ap.add_argument("--autonomous", action="store_true",
                    help="自主模式：一个开放循环，模型自己定顺序、写计划、记教训，"
                         "不再分 setup/调仓/final 三段；默认模式一行都不动")
    ap.add_argument("--session-store", default="jsonl", choices=["jsonl", "redis"],
                    help="会话存储：jsonl（默认，sessions.jsonl 落盘）或 redis"
                         "（Redis 热数据 + TTL，PGSQL 持久化）；默认不动")
    args = ap.parse_args()

    # v3 特意改的启动检查：不带 --no-llm 就必须有真模型 key，否则明确报错退出，
    # 不要像 v2 那样逐调用回退还照常出数（容易把规则替身的数当成模型跑出来的数）。
    if (not args.no_llm and not os.environ.get("OPENAI_API_KEY")
            and not os.environ.get("LLM_VAULT_CREDENTIAL")):
        print("错误：未设置 OPENAI_API_KEY（或 LLM_VAULT_CREDENTIAL=custom.siliconflow 走保险库）。"
              "不带 --no-llm 需要真模型 key；"
              "无 key 请加 --no-llm 走规则替身（RuleModelClient），不要静默用假模型出数。",
              file=sys.stderr)
        raise SystemExit(2)

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    acfg_path = ROOT / "agent_config_v2.yaml"
    acfg = yaml.safe_load(open(acfg_path, encoding="utf-8"))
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
    daily_preview = pd.read_parquet(cache_file)
    log.info("日线数据：缓存 %s（%d 行），不再调 Tushare 接口",
             daily_file, len(daily_preview))

    from backtest import rebalance_dates

    # ---- 组装根：只在这里 new 具体类 ----
    from quant_backend.adapters import (
        BuildFactorsTool,
        DecideRebalanceTool,
        FetchDataTool,
        FinishTool,
        HybridSessionStore,
        JsonlSessionStore,
        OpenAICompatibleClient,
        OptimizeWeightsTool,
        PredictReturnsTool,
        QuantEngine,
        RunBacktestTool,
        RunExperimentTool,
        SelectFactorsTool,
        TrainModelTool,
        interpret,
        write_agent_report,
    )
    from quant_backend.app import LlmCaller, ModelSettings, QuantAgentService, TraceWriter
    from quant_backend.domain import QuantToolCallReviewer

    out_dir = ROOT / (args.outdir or ("outputs_agent_v3_full_auto" if args.autonomous
                                       else "outputs_agent_v3"))
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = TraceWriter(out_dir / "agent_trace.jsonl", uuid.uuid4().hex[:12])

    model_name = os.environ.get("LLM_MODEL", "deepseek-ai/DeepSeek-V3.2")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1")
    extra_headers = {}
    if os.environ.get("LLM_EXTRA_HEADERS"):
        extra_headers = json.loads(os.environ["LLM_EXTRA_HEADERS"])

    if args.no_llm:
        model_client = None  # 下面用 RuleModelClient（须先建 engine）
        llm = LlmCaller(None, trace, no_llm=True)
    else:
        model_client = OpenAICompatibleClient(
            base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", ""), model=model_name,
            temperature=acfg["llm"]["temperature"], timeout_s=acfg["llm"]["timeout_s"],
            retries=acfg["llm"]["retries"], extra_headers=extra_headers,
            surrogate_credential=os.environ.get("LLM_VAULT_CREDENTIAL"))
        llm = LlmCaller(model_client, trace, no_llm=False)

    engine = QuantEngine(cfg, acfg, out_dir, strategy=args.strategy, trace=trace, llm=llm)
    if args.no_llm:
        from quant_backend.adapters import RuleModelClient
        model_client = RuleModelClient(engine)

    tools = {
        "select_factors": SelectFactorsTool(engine),
        "fetch_data": FetchDataTool(engine),
        "build_factors": BuildFactorsTool(engine),
        "train_model": TrainModelTool(engine),
        "predict_returns": PredictReturnsTool(engine),
        "decide_rebalance": DecideRebalanceTool(engine),
        "optimize_weights": OptimizeWeightsTool(engine),
        "finish": FinishTool(),
        "run_backtest": RunBacktestTool(engine),
        "run_experiment": RunExperimentTool(engine),
    }
    if args.session_store == "redis":
        store = HybridSessionStore()
        log.info("会话存储：Redis 热 + PGSQL 持久（TTL %s 秒）", store.ttl_seconds)
    else:
        store = JsonlSessionStore(out_dir / "sessions.jsonl")
    reviewer = QuantToolCallReviewer(state=engine)
    # 自主模式（--autonomous）：多两个工具 + 引擎开自主开关 + 读跨轮教训。
    # service 是 dict(tools) 拷贝，所以必须在建 service 之前加进 tools。
    auto_state = None
    lessons_text = ""
    rebal_dates = []
    if args.autonomous:
        from quant_backend.adapters import RecordLessonTool, UpdatePlanTool
        from quant_backend.app.autonomous import AutonomousState
        lessons_path = HERE / "lessons.md"
        lessons_text = (lessons_path.read_text(encoding="utf-8").strip()
                        if lessons_path.exists() else "")
        auto_state = AutonomousState()
        tools["update_plan"] = UpdatePlanTool(auto_state)
        tools["record_lesson"] = RecordLessonTool(auto_state, lessons_path)
        engine.autonomous = True
        engine.lessons_text = lessons_text
        rebal_dates = rebalance_dates(daily_preview, cfg["data"]["backtest_start"],
                                      cfg["data"]["backtest_end"])
        engine.bt_rebal = rebal_dates
        log.info("自主模式：回测调仓日：%s", [str(d.date()) for d in rebal_dates])
    service = QuantAgentService(
        model_client=model_client, store=store,
        assistant_instruction=build_system_prompt(args.strategy),
        reviewer=reviewer, tools=tools, fallback=engine, trace=trace,
        max_iterations=acfg["llm"]["max_steps"],
        assistant_model_settings=ModelSettings(model=model_name, effort=3),
        reviewer_model_settings=ModelSettings(model=model_name, effort=1))
    log.info("v3 trace_id=%s", engine.trace_id)

    setup_tools = (["select_factors", "fetch_data", "build_factors", "train_model",
                    "run_experiment", "finish"] if args.strategy else
                   ["fetch_data", "build_factors", "train_model", "run_experiment", "finish"])
    try:
        goal = (f"复现 2025.6–2025.8 量化选股 Agent 回测：训练 {cfg['data']['train_start']} 至 "
                f"{cfg['data']['train_end']}，回测 {cfg['data']['backtest_start']} 至 "
                f"{cfg['data']['backtest_end']}，每月月初调仓，长线 Top{cfg['portfolio']['long_topn']}、"
                f"短线 Top{cfg['portfolio']['short_topn']}。")
        if args.autonomous:
            # 自主模式：一个开放循环，模型自己定顺序、写计划、记教训。
            from quant_backend.app.autonomous import AUTO_MAX_STEPS, run_autonomous
            auto_goal = (goal + "你是完全自主的 Agent：没有分阶段流程，顺序由你自己定。"
                         "先调 update_plan 写一份计划（取数→建因子→训基线→实验→调仓→回测），"
                         "再按计划执行；每完成一步就更新计划，偏了就改计划。"
                         "完成标准（调 finish 前逐项核对，缺一不可）："
                         "①取数、建因子、训练 RF-7 基线并看验证相关系数；"
                         "②验证相关系数接近 0 时从清单里提最多 2 个实验"
                         "（rf_price3 / histgbr_7 / ridge_7 / rf_rank_7 / histgbr_15 / rf_15 / "
                         "histgbr_23 / rf_23），"
                         "实验是否采用由固定规则判定，不由你定，回测收益不能作为选实验的标准；"
                         f"③{len(rebal_dates)} 个调仓日"
                         f"（{'、'.join(str(d.date()) for d in rebal_dates)}）"
                         "各做 long 和 short 决策并优化；"
                         "④跑一次回测（long 和 short 一起）。"
                         f"预算：总共最多 {AUTO_MAX_STEPS} 步；实验最多 2 个；回测最多 2 次；"
                         "步数不够时先保调仓决策和回测。")
            if lessons_text:
                auto_goal += "\n历史教训（前几轮跑出来的，别再犯）：\n" + lessons_text
            if args.strategy:
                auto_goal += (f"\n策略是“{args.strategy}”。先从因子目录里选 3–10 个"
                              "与策略相关的因子（只能选目录里的），再取数、建因子、训练并看验证相关系数；"
                              "验证不好可以换一轮因子重训，最多换 2 轮；"
                              "可以试 histgbr_strategy（HistGBR 训在当前选中的策略因子上），"
                              "让策略因子真正进预测；"
                              "回测收益绝不参与选因子/选实验。")
            s = service.new_session(f"{engine.trace_id}-autonomous")
            ran = run_autonomous(service, s.id, auto_goal, list(tools.keys()),
                                 auto_state, {"source": args.source})
            log.info("自主循环结束：finish=%s", ran)
            # 补齐：模型漏掉的调仓日/回测按固定顺序补上（trace 和 decisions.jsonl 里
            # 能分清哪些是模型做的、哪些是补的），保证报告口径与默认模式一致。
            if "daily" not in engine.state:
                raise RuntimeError("自主模式未取数，无法补齐调仓与回测")
            for d in engine.bt_rebal:
                service.ensure_rebalance(str(d.date()))
            service.ensure_backtest()
        else:
            # 第 1 轮：准备（策略模式先选因子 → 取数→建因子→训基线→最多 2 个实验→finish）
            setup_goal = (goal + "先取数、建因子、训练 RF-7 基线并看验证相关系数；"
                          "如果验证相关系数接近 0，可以从允许清单里提最多 2 个实验"
                          "（rf_price3 / histgbr_7 / ridge_7 / rf_rank_7 / histgbr_15 / rf_15 / "
                          "histgbr_23 / rf_23），"
                          "实验是否采用由固定规则判定，不由你定；做完调 finish。")
            if args.strategy:
                setup_goal = (goal + f"策略是“{args.strategy}”。先从因子目录里选 3–10 个"
                              "与策略相关的因子（只能选目录里的），再取数、建因子、训练并看验证相关系数；"
                              "如果验证不好（固定切分与滚动向前都低于 0.02，或比基线好不到 0.02），"
                              "可以换一轮因子重训，最多换 2 轮；策略模式下还可以试 histgbr_strategy"
                              "（HistGBR 训在当前选中的策略因子上），让策略因子真正进预测；"
                              "实验是否采用由固定规则判定，不由你定；"
                              "做完调 finish。")
            s = service.new_session(f"{engine.trace_id}-setup")
            service.send_message(s.id, setup_goal, setup_tools, "setup", {"source": args.source})
            service.ensure_setup({"source": args.source})
            if args.experiments:
                for cand in [c.strip() for c in args.experiments.split(",") if c.strip()][:2]:
                    log.info("测试钩子：直接跑实验 %s（不经 LLM）", cand)
                    print(engine._run_experiment(cand, source="cli_flag"))

            factored = engine.state["factored"]
            engine.bt_rebal = rebalance_dates(engine.state["daily"], cfg["data"]["backtest_start"],
                                              cfg["data"]["backtest_end"])
            log.info("回测调仓日：%s", [str(d.date()) for d in engine.bt_rebal])
            # 第 2 轮：逐调仓日决策 + 优化（每调仓日一轮 ReAct）
            for d in engine.bt_rebal:
                ds = str(d.date())
                s = service.new_session(f"{engine.trace_id}-rebalance_{ds}")
                service.send_message(
                    s.id,
                    f"{ds} 调仓日：先看预测摘要，再对 long 和 short 各做一次调仓决策，"
                    f"然后各做一次组合优化；做完调 finish。",
                    REBALANCE_TOOLS, f"rebalance_{ds}", {"date_str": ds})
                service.ensure_rebalance(ds)
            # 第 3 轮：回测（看到结果后最多调整一轮再重跑一次，然后 finish）
            s = service.new_session(f"{engine.trace_id}-final")
            service.send_message(
                s.id,
                "跑回测（long 和 short 一起），看总收益/超额/夏普/回撤；"
                "如果某场景明显有问题，可以对某调仓日重新决策+重新优化，再重跑一次回测；"
                "最多重跑一次；做完调 finish。",
                FINAL_TOOLS, "final", {})
            service.ensure_backtest()
        if engine.backtest_calls == 0:
            raise RuntimeError("最终阶段未跑回测（ReAct 未调 run_backtest），不输出报告")

        # 解读与报告：LLM 写解读；失败回退规则版
        last = engine.bt_rebal[-1]
        met_long = engine.state["metrics_long"]
        met_short = engine.state["metrics_short"]
        interp_long = interpret(engine, llm, engine.holdings, last, cfg, "long", "长线", met_long)
        interp_short = interpret(engine, llm, engine.holdings, last, cfg, "short", "短线", met_short)
        total_llm_calls = service.llm_calls + llm.llm_calls
        total_fallbacks = service.fallbacks + llm.fallbacks
        n_decisions, n_llm_decisions = write_agent_report(
            out_dir, cfg, engine, engine.holdings, last, met_long, met_short,
            interp_long, interp_short, total_llm_calls, total_fallbacks)
        log.info("完成：%s", sorted(p.name for p in out_dir.iterdir()))
        print(f"AGENT-V3 LONG total={met_long['total_return']:.2%} excess={met_long['excess_return']:.2%} "
              f"sharpe={met_long['annualized_sharpe']:.2f} mdd={met_long['max_drawdown']:.2%}")
        print(f"AGENT-V3 SHORT total={met_short['total_return']:.2%} excess={met_short['excess_return']:.2%} "
              f"sharpe={met_short['annualized_sharpe']:.2f} mdd={met_short['max_drawdown']:.2%}")
        print(f"采用模型：{engine.adopted_model}；实验已提 {engine.experiments_tried} 个；"
              f"LLM 调用 {total_llm_calls} 次，回退 {total_fallbacks} 次，"
              f"大模型决策 {n_llm_decisions}/{n_decisions} 次；回测调用 {engine.backtest_calls} 次；"
              f"trace_id={engine.trace_id}")
        if args.strategy and engine.factor_attempts:
            last_attempt = engine.factor_attempts[-1].to_dict()
            print(f"策略：{args.strategy}；因子尝试 {len(engine.factor_attempts)} 套，"
                  f"最终集 {last_attempt['factors']}，验证固定切分 {last_attempt['fixed_corr']}、"
                  f"滚动向前 {last_attempt['wf_mean']}，"
                  f"结论：{'结果不好' if last_attempt['is_bad'] else '验证通过'}")
        if args.autonomous:
            print(f"自主模式：计划 {len(auto_state.plan)} 步，"
                  f"本轮新教训 {len(auto_state.lessons)} 条（已写进 lessons.md）")
    finally:
        engine.close()
        trace.close()


if __name__ == "__main__":
    main()
