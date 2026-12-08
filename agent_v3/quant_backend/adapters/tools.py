"""适配层：量化工具。把引擎的方法包成视频 Tool 的样子（name / description /
parameters / execute），循环只认这四样。

工具返回给 LLM 的一律是摘要（行数、指标、Top5），不把全量预测塞进 prompt（v2 的原话）。
execute 返回结果的 JSON 字符串；失败时抛异常，由 service 包成 error 观测。
"""
from __future__ import annotations

import json

from ..domain import CATALOG_TEXT, Tool


def _dump(result) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)


class SelectFactorsTool(Tool):
    """策略选因子（v3 新增）：从因子目录里选 3–10 个因子，供 train_model 用。"""
    name = "select_factors"
    description = ("按策略从因子目录里选 3–10 个因子，供 train_model 用。只能选目录里的名字，"
                   "编造的一律拒绝。\n" + CATALOG_TEXT)
    parameters = {"type": "object",
                  "properties": {"factors": {"type": "array", "items": {"type": "string"},
                                             "description": "因子名列表，3–10 个，只能从目录里选"}},
                  "required": ["factors"]}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.select_factors((args or {}).get("factors")))


class FetchDataTool(Tool):
    name = "fetch_data"
    description = "拉取数据：Tushare/缓存取股票池、日线与沪深300基准"
    parameters = {"type": "object",
                  "properties": {"source": {"type": "string",
                                            "description": "tushare|auto|baostock，默认 tushare"}},
                  "required": []}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_fetch_data(args or {}))


class BuildFactorsTool(Tool):
    name = "build_factors"
    description = "构建因子：动量/波动/换手/size/价值，截面 winsorize+z-score"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_build_factors(args or {}))


class TrainModelTool(Tool):
    name = "train_model"
    description = "训练随机森林：时间顺序切分验证，返回验证指标与特征重要性"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_train_model(args or {}))


class PredictReturnsTool(Tool):
    name = "predict_returns"
    description = "预测：某调仓日全部候选股的下月收益预测摘要"
    parameters = {"type": "object",
                  "properties": {"date": {"type": "string", "description": "调仓日，YYYY-MM-DD"}},
                  "required": ["date"]}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_predict(args or {}))


class DecideRebalanceTool(Tool):
    name = "decide_rebalance"
    description = "某调仓日调仓决策，入参 {scene, date, topn_limit?}"
    parameters = {"type": "object",
                  "properties": {"scene": {"type": "string", "description": "long 或 short"},
                                 "date": {"type": "string", "description": "调仓日，YYYY-MM-DD"},
                                 "topn_limit": {"type": "integer", "description": "可选，默认按配置"}},
                  "required": ["scene", "date"]}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_decide_rebalance(args or {}))


class OptimizeWeightsTool(Tool):
    name = "optimize_weights"
    description = "某调仓日组合优化，入参 {scene, date}"
    parameters = {"type": "object",
                  "properties": {"scene": {"type": "string", "description": "long 或 short"},
                                 "date": {"type": "string", "description": "调仓日，YYYY-MM-DD"}},
                  "required": ["scene", "date"]}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_optimize_weights(args or {}))


class RunBacktestTool(Tool):
    name = "run_backtest"
    description = "跑回测并返回指标，入参 {scene: long|short|both}"
    parameters = {"type": "object",
                  "properties": {"scene": {"type": "string", "description": "long、short 或 both"}},
                  "required": []}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_run_backtest(args or {}))


class RunExperimentTool(Tool):
    name = "run_experiment"
    description = ("跑一个候选实验并按固定规则判定采用/丢弃，入参 {candidate}，"
                   "可选：rf_price3 / histgbr_7 / ridge_7 / rf_rank_7 / histgbr_15 / rf_15 / "
                   "histgbr_23 / rf_23 / histgbr_strategy（策略模式：HistGBR 训在当前选中的策略因子上）")
    parameters = {"type": "object",
                  "properties": {"candidate": {"type": "string",
                                               "description": "rf_price3 / histgbr_7 / ridge_7 / rf_rank_7 / histgbr_15 / rf_15 / histgbr_23 / rf_23 / histgbr_strategy"}},
                  "required": ["candidate"]}

    def __init__(self, engine):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump(self.engine.tool_run_experiment(args or {}))


class FinishTool(Tool):
    """结束本轮：模型做完就调这个。service 在分发前就拦截 finish，
    所以 execute 永远不会被调到；留着只是为了让 finish 出现在原生
    tools 清单里，模型才能直接调用它（不在清单里的工具原生调用调不到）。"""
    name = "finish"
    description = "本轮目标已完成，结束本轮"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, engine=None):
        self.engine = engine

    def execute(self, args: dict) -> str:
        return _dump({"done": True})


class UpdatePlanTool(Tool):
    """自主模式专用：写计划 / 标完成。计划存在 AutonomousState 里，
    每轮的状态提醒会把它打出来，模型照着走、偏了就改。"""
    name = "update_plan"
    description = ("写一份执行计划，或标完成。入参二选一：{steps: [\"第一步…\", \"第二步…\"]} "
                   "重写整份计划；{done: [1, 3]} 把第 1、3 步标为已完成（从 1 数）。")
    parameters = {"type": "object",
                  "properties": {
                      "steps": {"type": "array", "items": {"type": "string"},
                                "description": "计划步骤列表，重写整份计划"},
                      "done": {"type": "array", "items": {"type": "integer"},
                               "description": "标为已完成的步骤序号（从 1 数）"}},
                  "required": []}

    def __init__(self, state):
        self.state = state

    def execute(self, args: dict) -> str:
        args = args or {}
        if "steps" in args and args["steps"] is not None:
            steps = [str(s).strip() for s in args["steps"] if str(s).strip()]
            if not steps:
                raise ValueError("update_plan 的 steps 不能为空")
            self.state.plan = [{"step": s, "done": False} for s in steps]
        if "done" in args and args["done"] is not None:
            for i in args["done"]:
                idx = int(i) - 1
                if 0 <= idx < len(self.state.plan):
                    self.state.plan[idx]["done"] = True
        return _dump({"plan": self.state.plan})


class RecordLessonTool(Tool):
    """自主模式专用：记一条教训。立刻写进本轮状态和 lessons.md 文件，
    下一轮跑前会读进目标里，不用等本轮结束。"""
    name = "record_lesson"
    description = ("记一条教训（中文，一句话，写清错在哪、以后怎么做），"
                   "入参 {lesson: \"…\"}。立刻写进 lessons.md，下一轮接着用。")
    parameters = {"type": "object",
                  "properties": {"lesson": {"type": "string", "description": "教训，一句话"}},
                  "required": ["lesson"]}

    def __init__(self, state, lessons_path=None):
        self.state = state
        self.lessons_path = lessons_path

    def execute(self, args: dict) -> str:
        lesson = str((args or {}).get("lesson", "")).strip()
        if not lesson:
            raise ValueError("record_lesson 的 lesson 不能为空")
        self.state.lessons.append(lesson)
        if self.lessons_path is not None:
            with open(self.lessons_path, "a", encoding="utf-8") as f:
                f.write(f"- {lesson}\n")
        return _dump({"lessons_this_run": len(self.state.lessons), "lesson": lesson})
