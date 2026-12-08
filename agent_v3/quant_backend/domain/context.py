"""领域层：上下文与角色。视频的定义 + v3 的一处改动：审核员规则化。

视频里审核员是第二个模型角色（ToolCallReviewer.context 拼出审核指令，
让模型回 Decision）。v3 里审核改成确定性规则（QuantToolCallReviewer.review），
原因写在 AGENT_V3.md：量化工具的安全可规则判定，用模型审每步多一次 LLM 调用
（实测一次决策就要 141–235 秒），太慢且没必要。
换成模型审核员的接口保留着：service 只调 reviewer.review()，把这里换成
调模型回 Decision 的实现即可，循环不用改。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import (
    ALLOWED_EXPERIMENTS,
    CATALOG_NAMES,
    MAX_FACTOR_SWAPS,
    MAX_FACTORS,
    MIN_FACTORS,
)
from .messages import AssistantMessage, Message, ToolCall
from .session import Session


@dataclass
class Decision:
    """审核员的输出：结构化的决定，不是随便一句话。"""
    should_allow: bool
    reason: str = ""


@dataclass
class Context:
    """发给模型的那一包东西。instruction / tools / messages / output_type
    四个字段缺一不可（视频的定义）；phase / phase_ctx 是 v3 加的两个字段，
    告诉确定性替身（RuleModelClient）当前是第几轮、轮内上下文是什么，
    真模型用不上它们。
    """
    instruction: str
    tools: list = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    output_type: type = AssistantMessage
    phase: str = ""
    phase_ctx: dict = field(default_factory=dict)


@dataclass
class Assistant:
    """正常干活的角色，对应一个 Role。"""
    instruction: str = "你是 Agent，按需调用白名单工具，工具结果出来后再给最终答案。"
    tools: list = field(default_factory=list)

    def context(self, session: Session) -> Context:
        # messages 用 list(session.messages) 复制一份，不直接传原列表，防模型端改了会话。
        return Context(self.instruction, self.tools, list(session.messages), AssistantMessage)


class Reviewer:
    """审核员接口：service 只认这个方法，具体是规则还是模型，由组装根决定。"""
    def review(self, call: ToolCall, allowed_tools: list) -> Decision:
        raise NotImplementedError


@dataclass
class QuantToolCallReviewer(Reviewer):
    """v3 的审核员：确定性规则，不调模型。

    state 是量化引擎（duck-typing，只读这几个属性：experiments_tried /
    max_experiments / backtest_calls / max_backtests / selected_factors /
    factor_swaps）。组装根在 main.py 里把 engine 传进来。
    拒绝时返回 Decision(False, 原因)，service 把“拒绝：原因”当 ToolResult
    塞回会话让模型换办法，不抛异常（视频的原话）。
    """
    instruction: str = (
        "审核这次工具调用是否合规：因子名必须在目录里、数量 3–10 个、换因子最多 2 轮；"
        "实验只能从允许清单里选、最多 2 个；调仓决策必须带 scene 和 date；"
        "回测最多 2 次；不在本轮白名单的工具一律拒绝。其余批准。"
    )
    state: object | None = None

    def context(self, session: Session, call: ToolCall) -> Context:
        # 视频原版的接口保留着：如果以后换回模型审核员，用这个 Context 发给模型，
        # output_type 是 Decision，不是 AssistantMessage。
        return Context(f"{self.instruction}\n待审核：{call.name} {call.args}",
                       [], list(session.messages), Decision)

    def review(self, call: ToolCall, allowed_tools: list) -> Decision:
        if call.name not in allowed_tools and call.name != "finish":
            return Decision(False, f"工具 {call.name} 不在本轮白名单里（可用：{allowed_tools}）")
        if call.name == "select_factors":
            factors = call.args.get("factors") or []
            if not isinstance(factors, list):
                return Decision(False, "select_factors 的 factors 须是因子名列表")
            unknown = [f for f in factors if f not in CATALOG_NAMES]
            if unknown:
                return Decision(False, f"未知因子：{', '.join(str(f) for f in unknown)}，"
                                       f"可选：{', '.join(CATALOG_NAMES)}")
            if len(factors) < MIN_FACTORS or len(factors) > MAX_FACTORS:
                return Decision(False, f"因子数量须在 {MIN_FACTORS}–{MAX_FACTORS} 个之间，"
                                       f"当前 {len(factors)} 个")
            st = self.state
            if (st is not None and getattr(st, "selected_factors", None) is not None
                    and getattr(st, "factor_swaps", 0) >= MAX_FACTOR_SWAPS):
                return Decision(False, f"换因子轮数已满（最多换 {MAX_FACTOR_SWAPS} 轮，"
                                       f"总共最多 {MAX_FACTOR_SWAPS + 1} 套因子集），不再接受新因子集")
        if call.name == "run_experiment":
            cand = str(call.args.get("candidate", "")).strip()
            if cand not in ALLOWED_EXPERIMENTS:
                return Decision(False, f"实验 {cand} 不在允许清单里：{sorted(ALLOWED_EXPERIMENTS)}")
            st = self.state
            if (cand == "histgbr_strategy"
                    and (st is None or not getattr(st, "selected_factors", None))):
                return Decision(False, "histgbr_strategy 须先调 select_factors 选好策略因子才能跑")
            if st is not None and getattr(st, "experiments_tried", 0) >= getattr(st, "max_experiments", 2):
                return Decision(False, f"实验预算已用完（最多 {getattr(st, 'max_experiments', 2)} 个），不再接受新实验")
        if call.name == "decide_rebalance":
            if str(call.args.get("scene", "")).strip() not in ("long", "short"):
                return Decision(False, "decide_rebalance 缺 scene（须为 long 或 short）")
            if not str(call.args.get("date", "")).strip():
                return Decision(False, "decide_rebalance 缺 date（YYYY-MM-DD）")
        if call.name == "run_backtest":
            st = self.state
            if st is not None and getattr(st, "backtest_calls", 0) >= getattr(st, "max_backtests", 2):
                return Decision(False, f"回测调用已达上限（{getattr(st, 'max_backtests', 2)} 次：首轮 + 最多一轮调整后重跑）")
        return Decision(True, "")
