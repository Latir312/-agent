"""适配层：会话存储。照搬视频单文件版的 JsonlSessionStore。

会话存在 sessions.jsonl，一行一个会话的 JSON。save() 是先读全量、再按 id
覆盖、再写回，所以能断点续聊，也能覆盖旧会话。
v3 里每个 ReAct 轮一个会话，文件放在 outdir 里（不污染项目根目录）。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..domain import AssistantMessage, Session, ToolCall, ToolResult, UserMessage


def _to_dict(s: Session) -> dict:
    msgs = []
    for m in s.messages:
        if isinstance(m, UserMessage):
            msgs.append({"role": "user", "text": m.text})
        elif isinstance(m, AssistantMessage):
            msgs.append({"role": "assistant", "text": m.text,
                         "tool_calls": [{"id": c.id, "name": c.name, "args": c.args}
                                        for c in m.tool_calls]})
        else:
            msgs.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return {"id": s.id, "messages": msgs}


def _from_dict(d: dict) -> Session:
    msgs = []
    for m in d.get("messages", []):
        if m["role"] == "user":
            msgs.append(UserMessage(text=m["text"]))
        elif m["role"] == "assistant":
            msgs.append(AssistantMessage(text=m["text"],
                                         tool_calls=[ToolCall(**c) for c in m.get("tool_calls", [])]))
        else:
            msgs.append(ToolResult(tool_call_id=m["tool_call_id"], content=m["content"]))
    return Session(id=d["id"], messages=msgs)


class JsonlSessionStore:
    def __init__(self, path):
        self.path = Path(path)

    def list_sessions(self):
        if not self.path.exists():
            return []
        return [json.loads(line)["id"] for line in
                self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def save(self, session: Session):
        # 每加一条消息就存一次（service 里每次 append 后都调 save），断了也不丢。
        rows = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    rows[d["id"]] = d
        rows[session.id] = _to_dict(session)
        self.path.write_text("\n".join(json.dumps(r, ensure_ascii=False)
                                       for r in rows.values()) + "\n", encoding="utf-8")

    def get(self, session_id: str):
        if not self.path.exists():
            return None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if d["id"] == session_id:
                    return _from_dict(d)
        return None
