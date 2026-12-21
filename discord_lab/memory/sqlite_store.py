"""SQLite-backed MemoryStore for zero-config local development and unit testing."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from discord_lab.memory.models import (
    MemoryMessage,
    MemoryStats,
    ServerConfig,
    UserPrivacySettings,
)
from discord_lab.memory.store import MemoryStore, truncate_for_storage


class SQLiteMemoryStore(MemoryStore):
    """Async-safe SQLite conversation memory store with strict guild isolation."""

    def __init__(
        self,
        db_path: str | Path = "discord_lab.db",
        *,
        default_max_messages: int = 10,
        default_retention_days: int = 30,
        max_stored_chars: int = 4000,
    ) -> None:
        self.db_path = str(db_path)
        self.default_max_messages = default_max_messages
        self.default_retention_days = default_retention_days
        self.max_stored_chars = max_stored_chars
        self._lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    async def initialize(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        conn = self._get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS server_configs (
                guild_id INTEGER PRIMARY KEY,
                memory_enabled INTEGER NOT NULL DEFAULT 1,
                max_history_messages INTEGER NOT NULL DEFAULT 10,
                retention_days INTEGER NOT NULL DEFAULT 30,
                allow_user_context INTEGER NOT NULL DEFAULT 1,
                server_rules TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS user_privacy (
                guild_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                memory_opt_in INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (guild_id, user_id)
            );

            CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                guild_id INTEGER NOT NULL,
                channel_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_conv_scope
                ON conversation_messages (guild_id, channel_id, user_id, id);

            CREATE INDEX IF NOT EXISTS idx_conv_retention
                ON conversation_messages (guild_id, created_at);
            """
        )
        conn.commit()

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None

    async def get_server_config(self, guild_id: int) -> ServerConfig:
        async with self._lock:
            return await asyncio.to_thread(self._get_server_config_sync, guild_id)

    def _get_server_config_sync(self, guild_id: int) -> ServerConfig:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT guild_id, memory_enabled, max_history_messages, retention_days,
                   allow_user_context, server_rules
            FROM server_configs
            WHERE guild_id = ?
            """,
            (guild_id,),
        ).fetchone()
        if row is None:
            return ServerConfig(
                guild_id=guild_id,
                max_history_messages=self.default_max_messages,
                retention_days=self.default_retention_days,
            )
        return ServerConfig(
            guild_id=int(row["guild_id"]),
            memory_enabled=bool(row["memory_enabled"]),
            max_history_messages=int(row["max_history_messages"]),
            retention_days=int(row["retention_days"]),
            allow_user_context=bool(row["allow_user_context"]),
            server_rules=str(row["server_rules"]),
        )

    async def upsert_server_config(self, config: ServerConfig) -> ServerConfig:
        async with self._lock:
            return await asyncio.to_thread(self._upsert_server_config_sync, config)

    def _upsert_server_config_sync(self, config: ServerConfig) -> ServerConfig:
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO server_configs (
                guild_id, memory_enabled, max_history_messages, retention_days,
                allow_user_context, server_rules
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(guild_id) DO UPDATE SET
                memory_enabled = excluded.memory_enabled,
                max_history_messages = excluded.max_history_messages,
                retention_days = excluded.retention_days,
                allow_user_context = excluded.allow_user_context,
                server_rules = excluded.server_rules
            """,
            (
                config.guild_id,
                int(config.memory_enabled),
                config.max_history_messages,
                config.retention_days,
                int(config.allow_user_context),
                config.server_rules,
            ),
        )
        conn.commit()
        return config

    async def get_user_privacy(self, guild_id: int, user_id: int) -> UserPrivacySettings:
        async with self._lock:
            return await asyncio.to_thread(self._get_user_privacy_sync, guild_id, user_id)

    def _get_user_privacy_sync(self, guild_id: int, user_id: int) -> UserPrivacySettings:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT memory_opt_in FROM user_privacy WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        opt_in = True if row is None else bool(row["memory_opt_in"])
        return UserPrivacySettings(guild_id=guild_id, user_id=user_id, memory_opt_in=opt_in)

    async def set_user_opt_in(
        self,
        guild_id: int,
        user_id: int,
        opt_in: bool,
    ) -> UserPrivacySettings:
        async with self._lock:
            return await asyncio.to_thread(self._set_user_opt_in_sync, guild_id, user_id, opt_in)

    def _set_user_opt_in_sync(
        self,
        guild_id: int,
        user_id: int,
        opt_in: bool,
    ) -> UserPrivacySettings:
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO user_privacy (guild_id, user_id, memory_opt_in)
            VALUES (?, ?, ?)
            ON CONFLICT(guild_id, user_id) DO UPDATE SET
                memory_opt_in = excluded.memory_opt_in
            """,
            (guild_id, user_id, int(opt_in)),
        )
        conn.commit()
        return UserPrivacySettings(guild_id=guild_id, user_id=user_id, memory_opt_in=opt_in)

    async def append_turn(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        user_content: str,
        assistant_content: str,
        *,
        max_messages: int,
        retention_days: int,
    ) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._append_turn_sync,
                guild_id,
                channel_id,
                user_id,
                user_content,
                assistant_content,
                max_messages,
                retention_days,
            )

    def _append_turn_sync(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        user_content: str,
        assistant_content: str,
        max_messages: int,
        retention_days: int,
    ) -> None:
        conn = self._get_conn()
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=max(1, retention_days))).isoformat()

        conn.execute(
            "DELETE FROM conversation_messages WHERE guild_id = ? AND created_at < ?",
            (guild_id, cutoff),
        )

        u_text = truncate_for_storage(user_content, self.max_stored_chars)
        a_text = truncate_for_storage(assistant_content, self.max_stored_chars)
        t1 = now.isoformat()
        t2 = (now + timedelta(microseconds=1)).isoformat()

        conn.execute(
            """
            INSERT INTO conversation_messages
                (guild_id, channel_id, user_id, role, content, created_at)
            VALUES (?, ?, ?, 'user', ?, ?), (?, ?, ?, 'assistant', ?, ?)
            """,
            (guild_id, channel_id, user_id, u_text, t1, guild_id, channel_id, user_id, a_text, t2),
        )

        limit = max(2, max_messages)
        conn.execute(
            """
            DELETE FROM conversation_messages
            WHERE guild_id = ? AND channel_id = ? AND user_id = ?
              AND id NOT IN (
                  SELECT id FROM conversation_messages
                  WHERE guild_id = ? AND channel_id = ? AND user_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (guild_id, channel_id, user_id, guild_id, channel_id, user_id, limit),
        )
        conn.commit()

    async def get_recent_history(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        *,
        limit: int,
        retention_days: int,
    ) -> list[MemoryMessage]:
        async with self._lock:
            return await asyncio.to_thread(
                self._get_recent_history_sync,
                guild_id,
                channel_id,
                user_id,
                limit,
                retention_days,
            )

    def _get_recent_history_sync(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        limit: int,
        retention_days: int,
    ) -> list[MemoryMessage]:
        if limit <= 0:
            return []
        conn = self._get_conn()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))).isoformat()
        rows = conn.execute(
            """
            SELECT id, guild_id, channel_id, user_id, role, content, created_at
            FROM conversation_messages
            WHERE guild_id = ? AND channel_id = ? AND user_id = ? AND created_at >= ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (guild_id, channel_id, user_id, cutoff, limit),
        ).fetchall()

        messages = [
            MemoryMessage(
                id=int(r["id"]),
                guild_id=int(r["guild_id"]),
                channel_id=int(r["channel_id"]),
                user_id=int(r["user_id"]),
                role=r["role"],
                content=str(r["content"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in reversed(rows)
        ]
        return messages

    async def get_user_stats(self, guild_id: int, user_id: int) -> MemoryStats:
        async with self._lock:
            return await asyncio.to_thread(self._get_user_stats_sync, guild_id, user_id)

    def _get_user_stats_sync(self, guild_id: int, user_id: int) -> MemoryStats:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, MIN(created_at) AS oldest, MAX(created_at) AS newest
            FROM conversation_messages
            WHERE guild_id = ? AND user_id = ?
            """,
            (guild_id, user_id),
        ).fetchone()
        if row is None or int(row["cnt"]) == 0:
            return MemoryStats(message_count=0)
        return MemoryStats(
            message_count=int(row["cnt"]),
            oldest_at=datetime.fromisoformat(row["oldest"]) if row["oldest"] else None,
            newest_at=datetime.fromisoformat(row["newest"]) if row["newest"] else None,
        )

    async def delete_user_history(self, guild_id: int, user_id: int) -> int:
        async with self._lock:
            return await asyncio.to_thread(self._delete_user_history_sync, guild_id, user_id)

    def _delete_user_history_sync(self, guild_id: int, user_id: int) -> int:
        conn = self._get_conn()
        cur = conn.execute(
            "DELETE FROM conversation_messages WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        )
        conn.commit()
        return int(cur.rowcount or 0)

    async def delete_server_history(self, guild_id: int) -> int:
        async with self._lock:
            return await asyncio.to_thread(self._delete_server_history_sync, guild_id)

    def _delete_server_history_sync(self, guild_id: int) -> int:
        conn = self._get_conn()
        cur = conn.execute(
            "DELETE FROM conversation_messages WHERE guild_id = ?",
            (guild_id,),
        )
        conn.commit()
        return int(cur.rowcount or 0)

    async def purge_expired(self, guild_id: int | None = None, retention_days: int = 30) -> int:
        async with self._lock:
            return await asyncio.to_thread(self._purge_expired_sync, guild_id, retention_days)

    def _purge_expired_sync(self, guild_id: int | None, retention_days: int) -> int:
        conn = self._get_conn()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))).isoformat()
        if guild_id is None:
            cur = conn.execute(
                "DELETE FROM conversation_messages WHERE created_at < ?",
                (cutoff,),
            )
        else:
            cur = conn.execute(
                "DELETE FROM conversation_messages WHERE guild_id = ? AND created_at < ?",
                (guild_id, cutoff),
            )
        conn.commit()
        return int(cur.rowcount or 0)
