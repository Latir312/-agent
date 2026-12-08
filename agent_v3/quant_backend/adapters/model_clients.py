"""适配层：模型客户端。把外部的模型翻译进来。

OpenAICompatibleClient：接任何兼容 OpenAI 格式的模型（默认硅基流动
DeepSeek-V3.2）。generate() 的核心工作是“翻译”：把 Context 翻成 OpenAI 的
messages + tools，再把返回翻回 AssistantMessage。
RuleModelClient：无 LLM key 时的确定性替身，按固定顺序出工具调用
（即 v2 --no-llm 的行为），不假装自己是模型。
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
import uuid

from ..domain import AssistantMessage, Context, Decision, ToolCall


def extract_json(text: str):
    """从 LLM 返回中抠出第一个 JSON 对象（容忍前后有解释文字）。v2 原样搬过来。"""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("返回中没有 JSON 对象")
    return json.loads(text[start:end + 1])


class OpenAICompatibleClient:
    """真模型客户端。generate() 与 chat() 共用一个 _post()（v2 llm_chat 的逻辑）。"""
    is_rule_based = False

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0,
                 timeout_s: int = 180, retries: int = 1, extra_headers: dict | None = None,
                 surrogate_credential: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.retries = retries
        self.extra_headers = extra_headers or {}
        # 保险库凭证模式：传 "custom.siliconflow" 时，每次请求都向 authd 要一个
        # 新的 surrogate，由出口处换成真 key；真 key 永不进本进程。默认 None，
        # 走环境变量 OPENAI_API_KEY 的老路。
        self.surrogate_credential = surrogate_credential

    def _post(self, payload: dict) -> dict:
        last_err = None
        for _ in range(self.retries + 1):
            headers = {"Content-Type": "application/json"}
            if not self.surrogate_credential:
                headers["Authorization"] = "Bearer " + self.api_key
            headers.update(self.extra_headers)  # 部分网关要求附加 header；值只从环境变量读
            req = urllib.request.Request(self.base_url + "/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers)
            if self.surrogate_credential:
                # 每次尝试都换一个新的 surrogate（重试不复用旧的）。
                _bin = "/opt/muse/skills/custom-connector-setup/bin"
                if _bin not in sys.path:
                    sys.path.insert(0, _bin)
                from dynamic_credentials import add_surrogate_to_request
                host = urllib.parse.urlparse(self.base_url).hostname or ""
                add_surrogate_to_request(req, self.surrogate_credential,
                                         allowed_hosts=[host])
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    return json.load(r)
            except Exception as e:  # noqa: BLE001 - 网络失败统一重试/回退
                last_err = e
                time.sleep(2)
        raise RuntimeError(f"LLM 调用失败：{last_err}")

    def chat(self, messages: list) -> str:
        """直接对话（decide / interpret 用）：返回模型回的文本。失败抛 RuntimeError。"""
        out = self._post({"model": self.model, "messages": messages,
                          "temperature": self.temperature})
        return out["choices"][0]["message"]["content"]

    def generate(self, context: Context, settings) -> AssistantMessage | Decision:
        # 1. 把 Context 翻成 OpenAI 的 messages：第一条是 system，放 instruction；
        #    后面按 messages 顺序翻：user → user，assistant → assistant（带 tool_calls 也照翻），
        #    tool → tool（带 tool_call_id，模型才能对上是哪个调用的结果）。
        messages = [{"role": "system", "content": context.instruction}]
        for m in context.messages:
            role = getattr(m, "role", "")
            if role == "user":
                messages.append({"role": "user", "content": m.text})
            elif role == "assistant":
                msg = {"role": "assistant", "content": m.text or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)}}
                        for c in m.tool_calls]
                messages.append(msg)
            else:
                messages.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})

        # 2. 组装请求体：model + messages + temperature（v2 验证过的请求体，不多加字段；
        #    reasoning_effort 不发，DeepSeek-V3.2 不吃这个字段，见 AGENT_V3.md）。
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        # 3. 如果 Context 里有工具，就把工具也翻成 OpenAI 的 tools 格式，告诉模型你能调什么。
        if context.tools:
            payload["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in context.tools]

        data = self._post(payload)
        ch = data["choices"][0]["message"]

        # 4a. 审核员在问（output_type 是 Decision）：看模型回的话里有没有“拒绝”两个字。
        if context.output_type is Decision:
            txt = ch.get("content") or ""
            return Decision("拒绝" not in txt, txt)
        # 4b. 优先用原生 tool_calls：模型真调了工具，直接翻回 ToolCall。
        tool_calls = ch.get("tool_calls") or []
        if tool_calls:
            calls = []
            for i, tc in enumerate(tool_calls):
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:  # noqa: BLE001 - 参数不是合法 JSON 就当空参数
                    args = {}
                calls.append(ToolCall(id=tc.get("id", f"c{i}"), name=tc["function"]["name"],
                                      args=args if isinstance(args, dict) else {}))
            return AssistantMessage(text=ch.get("content") or "", tool_calls=calls, via="native")
        # 4c. 兼容：模型只回了 JSON 文本 {"thought","tool","args"}（v2 的协议），
        #     按 v2 的 extract_json 解析成一次工具调用。解析不出就当纯文本回。
        content = ch.get("content") or ""
        try:
            step = extract_json(content)
            tool = str(step.get("tool", "")).strip() if isinstance(step, dict) else ""
            if tool:
                return AssistantMessage(text=str(step.get("thought", "")),
                                        tool_calls=[ToolCall(id="c0", name=tool,
                                                             args=step.get("args") or {})],
                                        via="json_text")
        except Exception:  # noqa: BLE001 - 不是 JSON 文本就按纯文本处理
            pass
        return AssistantMessage(text=content, via="text")


class RuleModelClient:
    """假模型客户端：无 LLM key 时的确定性替身，不花钱、不联网、不假装是模型。

    generate() 按 fallback.next_step(phase, ctx) 的固定顺序出工具调用，
    走完了就调一次 finish（service 看到 finish 就结束本轮）。
    这就是 v2 --no-llm 的行为：循环按固定顺序走完，调仓回退机械 TopN，
    最后还是出完整的 trace、决策记录和报告。
    """
    is_rule_based = True

    def __init__(self, fallback):
        self.fallback = fallback  # 带 next_step(phase, ctx) 的对象（v3 里是 engine）

    def generate(self, context: Context, settings) -> AssistantMessage | Decision:
        if context.output_type is Decision:
            return Decision(True, "")
        nxt = self.fallback.next_step(context.phase, context.phase_ctx or {})
        if nxt is None:
            return AssistantMessage(text="固定顺序已走完。",
                                    tool_calls=[ToolCall(id="f-" + uuid.uuid4().hex[:6],
                                                         name="finish", args={})])
        tool, a = nxt
        return AssistantMessage(text="无 LLM，按固定顺序执行",
                                tool_calls=[ToolCall(id="r-" + uuid.uuid4().hex[:6],
                                                     name=tool, args=a)])
