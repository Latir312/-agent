"""自主模式（--autonomous）：把顺序和策略的决定权从代码交给模型。

与默认三段式（setup → 逐调仓日 → final）的区别只在编排，不在数值逻辑：
- 一个开放循环：没有分阶段流程，模型自己决定先干什么、什么时候回测、
  什么时候 finish；10 个量化工具 + update_plan + record_lesson 一次全给，
  不再按阶段分白名单；
- 规划：模型开头调 update_plan 写计划，每步的状态提醒里会把计划打出来，
  偏了就自己改计划；
- 工作记忆：状态提醒由 service.fallback（就是 engine）的确定性状态推导，
  不是模型自己编的——取数/建因子/训基线/实验/决策/回测各做到哪一步，
  每轮都如实列出来；
- 反思：每 8 步提醒一次，对照计划回顾进度、卡点和下一步；
- 跨轮教训：lessons.md（agent_v3/lessons.md）跑前读进目标里，跑中模型
  调 record_lesson 随时往里记，下一轮接着用；
- 护栏不动：确定性审核员照常拦（因子名、实验清单、实验/回测预算），
  decide 校验失败时自主模式多给模型 2 次带错误反馈的重出机会（见 engine.decide），
  仍不行才回退机械 TopN；循环总步数上限 AUTO_MAX_STEPS，预算也在提醒里。

默认模式一行都不动：autonomous.py 只被 main.py 的 --autonomous 分支调用。
"""
from __future__ import annotations

from dataclasses import dataclass, field

AUTO_MAX_STEPS = 48
REFLECT_EVERY = 8

REFLECT_PROMPT = (
    "【反思】先停一下，对照计划回顾：已完成什么、卡在哪、下一步改什么。"
    "要改计划就调 update_plan；学到教训就调 record_lesson 记下来；"
    "然后继续执行，不要只回文字。"
)


@dataclass
class AutonomousState:
    """自主模式的共享状态：计划 + 本轮记的教训。工具和 service 共用同一个对象。

    plan：一项 {"step": str, "done": bool}；lessons：本轮新记的教训（字符串）。
    跨轮的教训存在 lessons.md 文件里，跑前由 main.py 读进目标，不存在这里。
    """
    plan: list = field(default_factory=list)
    lessons: list = field(default_factory=list)


def _checklist(fallback) -> list:
    """从引擎的确定性状态推导完成清单（不是模型说的，是实际发生的）。"""
    st = getattr(fallback, "state", {}) or {}
    decisions = getattr(fallback, "decisions", {}) or {}
    return [
        ("取数", "universe" in st),
        ("建因子", "factored" in st),
        ("训基线", "model" in st),
        ("实验", f"{getattr(fallback, 'experiments_tried', 0)}/2"),
        ("调仓决策", f"{len(decisions)}/6"),
        ("回测", f"{getattr(fallback, 'backtest_calls', 0)}/2"),
    ]


def make_status_reminder(service, state: AutonomousState, max_steps: int):
    """每轮的状态提醒：计划 + 清单 + 剩余预算；每 REFLECT_EVERY 步换成反思提醒。

    返回 reminder(step) -> str | None；service.send_message 每轮开头调它
    （第 0 步不调，目标里已经写了计划要求）。
    """
    def reminder(step: int) -> str | None:
        checks = _checklist(service.fallback)
        done = " ".join(f"{name}{'✓' if ok is True else '○' if ok is False else ok}"
                        for name, ok in checks)
        plan_txt = ("；".join(
            f"{i + 1}.{'✓' if p.get('done') else '○'}{p.get('step', '')}"
            for i, p in enumerate(state.plan)) if state.plan else "（还没写计划，先调 update_plan）")
        budget = (f"剩余 {max_steps - step} 步；实验已用 "
                  f"{getattr(service.fallback, 'experiments_tried', 0)}/2，"
                  f"回测已用 {getattr(service.fallback, 'backtest_calls', 0)}/2")
        status = f"【进度 第 {step}/{max_steps} 步】计划：{plan_txt}；已完成：{done}；{budget}。"
        if step % REFLECT_EVERY == 0:
            return REFLECT_PROMPT + "\n" + status
        return status + "对照计划走，偏了就调 update_plan。"
    return reminder


def run_autonomous(service, session_id: str, goal_text: str, allowed_tools: list,
                   state: AutonomousState, ctx: dict | None = None,
                   max_steps: int = AUTO_MAX_STEPS) -> bool:
    """自主模式的一次开放循环：直接复用 service.send_message，只换参数。

    phase="autonomous"（trace 里 purpose 是 react_autonomous）；
    allowed_tools 是全部工具（审核员的确定性规则照常生效）；
    reminder 每轮注入计划 + 清单 + 预算。
    """
    reminder = make_status_reminder(service, state, max_steps)
    return service.send_message(session_id, goal_text, allowed_tools, "autonomous",
                                ctx or {}, max_steps=max_steps, reminder=reminder)
