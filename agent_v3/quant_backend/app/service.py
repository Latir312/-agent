"""应用层：量化 Agent 服务——ReAct 循环的编排。

照搬视频 AgentService 的结构（new_session / list_sessions / send_message
主循环：发上下文给模型 → 有工具调用先审核 → 执行 → 结果塞回再发），
改动只在量化语义上（v2 的 run_react 原样搬过来）：

- 每轮有自己的白名单（setup / rebalance / final 三张表，照 v2）；
- 模型必须显式调 finish 才算一轮做完——视频里“没工具调用就结束”，
  v3 里不行：没调工具的纯文本算解析失败，要让模型重出一次（react_parse_fail，
  2 次后走固定顺序兜底）。调用走原生 tool_calls 优先：提示词让模型直接调工具，
  finish 也在 tools 清单里；模型万一还是只回 JSON 文本 {"thought","tool","args"}，
  客户端兼容解析成一次调用（兜底，不依赖它）；
- 无 LLM 时走固定顺序：模型客户端是 RuleModelClient（确定性替身），
  它按 fallback.next_step() 的顺序出工具调用；循环里记 llm_skip，
  与 v2 的 _llm 在 no_llm 模式下的 trace 完全一致；
- 审核是规则审核员（QuantToolCallReviewer.review），不是第二个模型；
  拒绝时把“拒绝：原因”当 ToolResult 塞回会话，不抛异常。

fallback 约定：组装根传进来一个带 next_step(phase, ctx) / reset_steps() /
mark_step(tool, scene) 三个方法的对象（v3 里就是 engine 本身）。
service 不认识 engine 的类，只认这三个方法。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

from ..domain import (
    Assistant,
    AssistantMessage,
    Context,
    Decision,
    Message,
    Session,
    ToolCall,
    ToolResult,
    UserMessage,
)
from .trace import TraceWriter

log = logging.getLogger("quant-agent-v3")

PARSE_FAIL_HINT = (
    "上一步没有调用任何工具：请直接调用白名单里的工具完成下一步，"
    "不要只回文字、不要输出 JSON 文本；本轮做完请调用 finish。"
)
ERROR_HINT = "注意：返回里有 error，请据此决定是换参数重试、换工具，还是 finish 交给规则回退。"


@dataclass
class ModelSettings:
    """调模型时的设置。model 是模型名，effort 是推理力度（视频的 6 档）。

    助理默认 effort=3（中等），审核员默认 effort=1（只判 Yes/No，快就行）。
    v3 的 OpenAICompatibleClient 目前只把 temperature 发给模型（v2 验证过的
    请求体就是 model/messages/temperature，不敢多加 reasoning_effort，
    DeepSeek-V3.2 不吃这个字段），effort 先只记在设置里、供以后映射。
    """
    model: str = "fake"
    effort: int = 3


class QuantAgentService:
    def __init__(self, model_client, store, assistant_instruction: str, reviewer,
                 tools: dict, fallback, trace: TraceWriter, max_iterations: int = 12,
                 assistant_model_settings: ModelSettings | None = None,
                 reviewer_model_settings: ModelSettings | None = None):
        self.model_client = model_client  # 真模型或 RuleModelClient，只要有 generate()
        self.store = store                # 会话存储，只要有 save()/get()/list_sessions()
        self.assistant_instruction = assistant_instruction
        self.reviewer = reviewer          # 审核员，只要有 review(call, allowed_tools)
        self.tools = dict(tools)          # 工具注册表：name -> Tool（白名单的查表实现）
        self.fallback = fallback          # 固定顺序兜底：next_step/reset_steps/mark_step
        self.trace = trace
        self.max_iterations = max_iterations  # 防死循环的上限，v2 的 max_steps=12
        self.assistant_model_settings = assistant_model_settings or ModelSettings(model="fake", effort=3)
        self.reviewer_model_settings = reviewer_model_settings or ModelSettings(model="fake", effort=1)
        self.llm_calls = 0
        self.fallbacks = 0

    @property
    def _rule_based(self) -> bool:
        return bool(getattr(self.model_client, "is_rule_based", False))

    # -- 会话 ------------------------------------------------------------
    def new_session(self, session_id: str | None = None) -> Session:
        # v3 里每轮一个会话，调用方可以按轮名给 id（如 f"{trace_id}-setup"），
        # 不给就随机生成（视频原版的行为）。
        s = Session(id=session_id) if session_id else Session()
        self.store.save(s)
        return s

    def list_sessions(self):
        return self.store.list_sessions()

    # -- 模型调用（含 trace，与 v2 的 _llm 同格式） ------------------------
    def _generate(self, phase: str, context: Context, settings: ModelSettings):
        """发一轮上下文给模型，返回 AssistantMessage；真模型失败返回 None（走兜底）。"""
        if self._rule_based:
            # 确定性替身：不调模型，按固定顺序出工具调用；trace 里记 llm_skip，
            # 与 v2 no-llm 模式下每次 _llm 都记 llm_skip 完全一致。
            reply = self.model_client.generate(context, settings)
            self.trace.record("llm_skip", {"purpose": f"react_{phase}", "reason": "no_llm 模式"})
            self.fallbacks += 1
            return reply
        t0 = time.time()
        try:
            reply = self.model_client.generate(context, settings)
        except Exception as e:  # noqa: BLE001 - 失败即回退，不中断本轮
            self.fallbacks += 1
            self.trace.record("llm_fail", {"purpose": f"react_{phase}", "error": str(e)[:500]})
            log.warning("LLM 调用失败（react_%s），回退规则版：%s", phase, e)
            return None
        self.llm_calls += 1
        last_user = next((m.text for m in reversed(context.messages)
                          if isinstance(m, UserMessage)), "")
        resp = reply.text or ""
        if reply.tool_calls:
            resp += " | tool_calls: " + json.dumps(
                [{"tool": c.name, "args": c.args} for c in reply.tool_calls], ensure_ascii=False)
        self.trace.record("llm_call", {"purpose": f"react_{phase}", "seconds": round(time.time() - t0, 2),
                                       "prompt": last_user[:2000], "response": resp[:4000],
                                       "via": getattr(reply, "via", "")})
        return reply

    # -- 工具分发 --------------------------------------------------------
    def _dispatch(self, name: str, args: dict) -> dict:
        """执行一个工具并记 tool_call；工具失败记 tool_fail 后以 error 观测返回给 LLM（不抛断循环）。"""
        t0 = time.time()
        try:
            result_text = self.tools[name].execute(args or {})
            try:
                result = json.loads(result_text) if result_text else {}
            except Exception:  # noqa: BLE001 - 工具返回的不是 JSON 就原样包成 text
                result = {"text": result_text}
            self.trace.record("tool_call", {"tool": name, "args": args or {},
                                            "seconds": round(time.time() - t0, 2), "result": result})
            return result
        except Exception as e:  # noqa: BLE001 - 工具失败交给 LLM 下一步处理
            self.trace.record("tool_fail", {"tool": name, "args": args or {}, "error": str(e)[:500]})
            return {"error": str(e)[:500]}

    def _fallback_step(self, phase: str, ctx: dict) -> bool:
        """走一步固定顺序。返回 True=走了一步，False=固定顺序已走完。"""
        nxt = self.fallback.next_step(phase, ctx)
        if nxt is None:
            return False
        tool, a = nxt
        self.fallback.mark_step(tool, a.get("scene", ""))
        self._dispatch(tool, a)
        return True

    # -- 兜底：某轮提前 finish 或步数用完导致没走完时，按固定顺序补齐 ----
    def ensure_setup(self, ctx: dict):
        while self._fallback_step("setup", ctx):
            log.warning("兜底补齐 setup 步骤")

    def ensure_rebalance(self, date_str: str):
        ctx = {"date_str": date_str}
        while True:
            nxt = self.fallback.next_step("rebalance", ctx)
            if nxt is None:
                return
            tool, a = nxt
            self.fallback.mark_step(tool, a.get("scene", ""))
            log.warning("兜底补齐调仓步骤：%s %s", tool, a)
            self._dispatch(tool, a)

    def ensure_backtest(self):
        if getattr(self.fallback, "backtest_calls", 0) == 0:
            log.warning("兜底：最终阶段未跑回测，直接跑一次")
            self._dispatch("run_backtest", {"scene": "both"})

    # -- 主循环：一轮 ReAct ----------------------------------------------
    def send_message(self, session_id: str, text: str, allowed_tools: list,
                     phase: str, ctx: dict | None = None,
                     max_steps: int | None = None, reminder=None) -> bool:
        """一轮 ReAct 循环。返回 True=模型说了 finish（或固定顺序走完），False=步数用完。

        session_id 是本轮的会话（每轮一个，id 形如 f"{trace_id}-{phase}"）；
        text 是本轮目标；allowed_tools 是本轮白名单；phase 是轮名（setup /
        rebalance_YYYY-MM-DD / final / autonomous）；ctx 是轮内上下文（setup 传 source，
        rebalance 传 date_str，final 传空 dict）。
        max_steps：本轮步数上限，不传用构造时的 max_iterations（默认 12）；
        自主模式传更大的值（AUTO_MAX_STEPS）。
        reminder：自主模式用的钩子，reminder(step) -> str | None，第 0 步之后
        每轮开头追加一条状态/反思提醒；不传就不追加。默认模式不受影响。
        """
        ctx = ctx or {}
        self.fallback.reset_steps()
        session = self.store.get(session_id) or Session(id=session_id)
        tools_desc = []
        for t in allowed_tools:
            if t in self.tools:
                tools_desc.append(f"- {t}：{self.tools[t].description}")
        session.append(UserMessage(text=text + "\n可用工具：\n" + "\n".join(tools_desc)))
        self.store.save(session)

        round_tools = [self.tools[t] for t in allowed_tools if t in self.tools]
        parse_retries = 0
        limit = max_steps or self.max_iterations
        for i in range(limit):
            if i > 0 and reminder is not None:
                msg = reminder(i)
                if msg:
                    session.append(UserMessage(text=msg))
                    self.store.save(session)
            assistant = Assistant(instruction=self.assistant_instruction, tools=round_tools)
            context = assistant.context(session)
            context.phase = phase
            context.phase_ctx = ctx
            reply = self._generate(phase, context, self.assistant_model_settings)
            if reply is None:
                # LLM 不可用：按固定顺序走一步；走完了就 finish。
                nxt = self.fallback.next_step(phase, ctx)
                if nxt is None:
                    self.trace.record("react_finish", {"phase": phase, "how": "fallback_done"})
                    return True
                tool, a = nxt
                self.fallback.mark_step(tool, a.get("scene", ""))
                obs = self._dispatch(tool, a)
                session.append(AssistantMessage(
                    text=json.dumps({"thought": "无 LLM，按固定顺序执行", "tool": tool, "args": a},
                                    ensure_ascii=False)))
                session.append(UserMessage(
                    text=f"工具 {tool} 返回：{json.dumps(obs, ensure_ascii=False)[:2000]}"))
                self.store.save(session)
                continue

            session.append(reply)
            self.store.save(session)

            if not reply.tool_calls:
                # 没调工具 = 解析失败（v2 语义）：让模型重出一次，2 次后走固定顺序。
                parse_retries += 1
                self.trace.record("react_parse_fail", {"phase": phase, "error": "返回里没有工具调用",
                                                       "raw": (reply.text or "")[:1000]})
                if parse_retries >= 2:
                    parse_retries = 0
                    nxt = self.fallback.next_step(phase, ctx)
                    if nxt is None:
                        self.trace.record("react_finish", {"phase": phase, "how": "fallback_done"})
                        return True
                    tool, a = nxt
                    self.fallback.mark_step(tool, a.get("scene", ""))
                    obs = self._dispatch(tool, a)
                    session.append(UserMessage(
                        text=f"工具 {tool} 返回：{json.dumps(obs, ensure_ascii=False)[:2000]}"))
                    self.store.save(session)
                    continue
                session.append(UserMessage(text=PARSE_FAIL_HINT))
                self.store.save(session)
                continue
            parse_retries = 0

            for call in reply.tool_calls:
                if call.name == "finish":
                    self.trace.record("react_finish", {"phase": phase,
                                                       "how": "fallback_done" if self._rule_based else "llm_finish"})
                    return True
                tool_obj = self.tools.get(call.name)
                if tool_obj is None:
                    self.trace.record("react_bad_tool", {"phase": phase, "tool": call.name})
                    session.append(ToolResult(tool_call_id=call.id,
                                              content=f"未知工具 {call.name}"))
                    self.store.save(session)
                    continue
                decision = self.reviewer.review(call, allowed_tools)
                if not decision.should_allow:
                    # 拒绝了也不直接报错退出，而是把“拒绝 + 原因”当成一条 ToolResult 塞回会话，
                    # 让模型自己看到、自己换个办法（视频的原话）。
                    session.append(ToolResult(tool_call_id=call.id,
                                              content=f"拒绝：{decision.reason}"))
                    self.store.save(session)
                    continue
                self.fallback.mark_step(call.name, (call.args or {}).get("scene", ""))
                obs = self._dispatch(call.name, call.args or {})
                if not self._rule_based:
                    self.trace.record("react_step", {"phase": phase, "thought": (reply.text or "")[:300],
                                                     "tool": call.name, "args": call.args or {},
                                                     "observation": json.dumps(obs, ensure_ascii=False)[:1000]})
                session.append(ToolResult(tool_call_id=call.id,
                                          content=json.dumps(obs, ensure_ascii=False)))
                self.store.save(session)
                if isinstance(obs, dict) and "error" in obs:
                    session.append(UserMessage(text=ERROR_HINT))
                    self.store.save(session)
            # for 循环走完所有工具调用后，回到最上面再问一次模型。
            # 这次历史里多了工具结果，模型才能基于结果给最终答案，或者再调下一个工具。

        self.trace.record("react_exhausted", {"phase": phase, "max_steps": limit})
        log.warning("ReAct 循环 %s 步数用完（%d 步），未 finish", phase, limit)
        return False
