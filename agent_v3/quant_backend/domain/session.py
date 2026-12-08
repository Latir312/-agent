"""领域层：会话。照搬视频单文件版的定义。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .messages import Message


@dataclass
class Session:
    """一次会话：一个 id + 一个消息列表，就是全部历史。

    v3 里每轮 ReAct（setup / 某调仓日 / final）各开一个会话，
    会话 id 是 f"{trace_id}-{phase}"，存盘见 adapters/jsonl_store.py。
    """
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[Message] = field(default_factory=list)

    def append(self, msg: Message):
        # 只管往列表尾巴加一条消息，不做别的。存盘由调用方负责。
        self.messages.append(msg)
