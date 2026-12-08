"""HybridSessionStore 单元验证：写 → 读（Redis 命中）→ TTL → 删 Redis 键 →
读（PGSQL 回退 + 回填）→ list_sessions。"""
import sys

sys.path.insert(0, "agent_v3")
from quant_backend.adapters import HybridSessionStore
from quant_backend.domain import AssistantMessage, Session, UserMessage

store = HybridSessionStore(ttl_seconds=3600)
s = Session(id="verify-001")
s.messages.append(UserMessage(text="你好"))
s.messages.append(AssistantMessage(text="在的", tool_calls=[]))

store.save(s)
print("save ok")

# 1. Redis 命中
got = store.get("verify-001")
assert got is not None and len(got.messages) == 2, "Redis 命中读回失败"
print("Redis 命中读回 ok，消息数:", len(got.messages))

# 2. TTL 已设
ttl = store.redis.ttl("session:verify-001")
assert 0 < ttl <= 3600, f"TTL 异常: {ttl}"
print("TTL ok:", ttl, "秒")

# 3. 删 Redis 键，模拟过期 → 必须从 PGSQL 回退，并回填 Redis
store.redis.delete("session:verify-001")
assert store.redis.get("session:verify-001") is None
got2 = store.get("verify-001")
assert got2 is not None and len(got2.messages) == 2, "PGSQL 回退读回失败"
print("PGSQL 回退读回 ok")
assert store.redis.get("session:verify-001") is not None, "回填 Redis 失败"
print("回填 Redis ok，新 TTL:", store.redis.ttl("session:verify-001"), "秒")

# 4. list_sessions 走 PGSQL
ids = store.list_sessions()
assert "verify-001" in ids, f"list_sessions 缺 verify-001: {ids}"
print("list_sessions ok:", ids)

# 5. 不存在的会话返回 None
assert store.get("不存在的会话") is None
print("不存在的会话返回 None ok")

# 清理验证数据
store.redis.delete("session:verify-001")
with store.conn.cursor() as cur:
    cur.execute("DELETE FROM sessions WHERE id = 'verify-001'")
print("全部通过，已清理验证数据")
