"""应用层：LLM 直接调用器（decide / interpret 用的那条路，不走 ReAct 循环）。

语义照搬 v2 的 Agent._llm：一模一样的 trace（llm_call 记 prompt 前 2000 字、
response 前 4000 字；llm_fail 记 error；no_llm 记 llm_skip），失败返回 None
由调用方回退，不中断全流程。计数器（llm_calls / fallbacks）与 v2 的 Agent
同名，main.py 最后汇总打印。
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger("quant-agent-v3")


class LlmCaller:
    def __init__(self, client, trace, no_llm: bool = False):
        self.client = client  # OpenAICompatibleClient（或 None，no_llm 时不用）
        self.trace = trace
        self.no_llm = no_llm
        self.llm_calls = 0
        self.fallbacks = 0

    def call(self, purpose: str, messages: list) -> str | None:
        """调 LLM 并记 trace；失败返回 None（调用方回退）。"""
        if self.no_llm:
            self.trace.record("llm_skip", {"purpose": purpose, "reason": "no_llm 模式"})
            self.fallbacks += 1
            return None
        t0 = time.time()
        try:
            text = self.client.chat(messages)
            self.llm_calls += 1
            self.trace.record("llm_call", {"purpose": purpose, "seconds": round(time.time() - t0, 2),
                                           "prompt": messages[-1]["content"][:2000],
                                           "response": text[:4000]})
            return text
        except Exception as e:  # noqa: BLE001 - 失败即回退，不中断全流程
            self.fallbacks += 1
            self.trace.record("llm_fail", {"purpose": purpose, "error": str(e)[:500]})
            log.warning("LLM 调用失败（%s），回退规则版：%s", purpose, e)
            return None
