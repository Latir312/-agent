"""领域层：消息。照搬视频单文件版的定义，一字不改语义。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolCall:
    """一次工具调用：模型想调哪个工具、传什么参数。

    id 很重要：工具执行完的结果要用同一个 id 还回去，模型才能对上。
    """
    id: str
    name: str  # 工具名，比如 "fetch_data"、"select_factors"，必须在白名单里
    args: dict = field(default_factory=dict)


@dataclass
class UserMessage:
    role: str = "user"
    text: str = ""


@dataclass
class AssistantMessage:
    """模型回的话。text 是它说的话，tool_calls 是它想调的工具。

    没有 tool_calls = 模型没调工具。v3 里光没调工具还不算结束——
    必须显式调 finish 才算一轮做完。
    via：这次回复走的哪条调用路径（"native" 原生 tool_calls / "json_text"
    JSON 文本兼容 / "text" 纯文本），只用来复核，写进 trace 的 llm_call 里。
    """
    role: str = "assistant"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    via: str = ""


@dataclass
class ToolResult:
    """工具执行完的结果。tool_call_id 必须对上 ToolCall.id。

    content 是结果文本；被审核员拒绝时 content 是 "拒绝：原因"。
    """
    role: str = "tool"
    tool_call_id: str = ""
    content: str = ""


# Message 是三种消息的并集，Session.messages 里只会装这三种。
Message = UserMessage | AssistantMessage | ToolResult
