"""适配层：会话存储（Redis 热 + PGSQL 持久）。

与 JsonlSessionStore 同一个接口：save / get / list_sessions，service 不用改。

写：先写 PGSQL（持久化，全量事实来源），再写 Redis（热数据，带 TTL）。
读：先读 Redis（命中直接回）；没命中读 PGSQL，命中则回填 Redis（重新设 TTL）再回；
    两边都没有返回 None。
list_sessions：只问 PGSQL（Redis 是缓存，不是全量）。

表结构（建表语句在 __init__ 里 IF NOT EXISTS）：
    sessions(id TEXT PRIMARY KEY, data JSONB NOT NULL,
             updated_at TIMESTAMPTZ NOT NULL DEFAULT now())

默认 TTL 4 小时（14400 秒），可由 SESSION_TTL_SECONDS 改。
连接：REDIS_URL（默认 redis://localhost:6379/0）、PGSQL_DSN（须由环境变量提供，
不设默认密码；本地示例 postgresql://<用户>:<密码>@127.0.0.1:5432/quant_agent）。
启动时连不上就直接报错，不静默回退到 JSONL——免得跑出来的数说不清用的是哪个存储。
"""
from __future__ import annotations

import json
import os

import psycopg
import redis

from ..domain import Session
from .jsonl_store import _from_dict, _to_dict

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_TTL_SECONDS = 14400  # 4 小时


class HybridSessionStore:
    def __init__(self, redis_url=None, dsn=None, ttl_seconds=None, key_prefix="session:"):
        self.redis_url = redis_url or os.environ.get("REDIS_URL", DEFAULT_REDIS_URL)
        self.dsn = dsn or os.environ.get("PGSQL_DSN")
        if not self.dsn:
            raise ValueError("PGSQL_DSN 未设置：请 export PGSQL_DSN=postgresql://<用户>:<密码>@127.0.0.1:5432/quant_agent")
        self.ttl_seconds = int(ttl_seconds or os.environ.get("SESSION_TTL_SECONDS",
                                                             DEFAULT_TTL_SECONDS))
        self.key_prefix = key_prefix
        # 连不上就报错，不静默回退。
        self.redis = redis.Redis.from_url(self.redis_url, decode_responses=True)
        self.redis.ping()
        self.conn = psycopg.connect(self.dsn, autocommit=True)
        with self.conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                "id TEXT PRIMARY KEY, data JSONB NOT NULL, "
                "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())")

    def _key(self, session_id: str) -> str:
        return f"{self.key_prefix}{session_id}"

    def save(self, session: Session):
        payload = json.dumps(_to_dict(session), ensure_ascii=False)
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO sessions (id, data) VALUES (%s, %s::jsonb) "
                "ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data, "
                "updated_at = now()",
                (session.id, payload))
        # 热数据进 Redis，带 TTL；Redis 写失败不影响已落盘的 PGSQL。
        self.redis.set(self._key(session.id), payload, ex=self.ttl_seconds)

    def get(self, session_id: str):
        payload = self.redis.get(self._key(session_id))
        if payload is not None:
            return _from_dict(json.loads(payload))
        with self.conn.cursor() as cur:
            cur.execute("SELECT data FROM sessions WHERE id = %s", (session_id,))
            row = cur.fetchone()
        if row is None:
            return None
        # PGSQL 命中，回填 Redis（重新设 TTL），下次直接走热数据。
        self.redis.set(self._key(session_id), json.dumps(row[0], ensure_ascii=False),
                       ex=self.ttl_seconds)
        return _from_dict(row[0])

    def list_sessions(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT id FROM sessions ORDER BY updated_at")
            return [row[0] for row in cur.fetchall()]
