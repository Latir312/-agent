"""应用层：trace 写出器。

记录格式与 v2 的 Agent._trace 一字不改：每条 {"ts", "trace_id", "step",
"kind", ...payload}，step 全局递增；kind 名与 v2 一致（llm_call / llm_fail /
llm_skip / tool_call / tool_fail / react_step / react_finish / react_exhausted /
react_parse_fail / react_bad_tool / experiment_done / experiment_fail /
backtest_done / decide_fallback / optimize_fallback），v3 新增 factor_attempt
（因子尝试记录）与 factor_swap 不再单记——换因子只体现在 factor_attempts.jsonl
的 n 上，trace 里不另开 kind。
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class TraceWriter:
    def __init__(self, path, trace_id: str):
        self.path = Path(path)
        self.trace_id = trace_id
        self.step = 0
        self.f = open(self.path, "w", encoding="utf-8")

    def record(self, kind: str, payload: dict):
        self.step += 1
        rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "trace_id": self.trace_id,
               "step": self.step, "kind": kind, **payload}
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()
