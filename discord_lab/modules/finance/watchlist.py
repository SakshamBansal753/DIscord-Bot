"""Server-isolated watchlist persistence for Discord Lab."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

MAX_WATCHLIST_ITEMS = 25


class WatchlistStore:
    """Stores per-user stock watchlists strictly isolated by Discord guild_id."""

    def __init__(self, db_path: str | Path = "data/watchlists.db") -> None:
        self.db_path = str(db_path)
        self._lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._init_schema(self._conn)
        return self._conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlists (
                guild_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                added_at_utc TEXT NOT NULL,
                PRIMARY KEY (guild_id, user_id, symbol)
            )
            """
        )
        conn.commit()

    @staticmethod
    def _scope(guild_id: int | None) -> int:
        return int(guild_id) if guild_id is not None else 0

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None

    async def list_symbols(self, guild_id: int | None, user_id: int) -> list[str]:
        scope = self._scope(guild_id)
        async with self._lock:
            return await asyncio.to_thread(self._list_sync, scope, user_id)

    def _list_sync(self, guild_id: int, user_id: int) -> list[str]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT symbol FROM watchlists WHERE guild_id = ? AND user_id = ? ORDER BY symbol ASC",
            (guild_id, user_id),
        ).fetchall()
        return [str(r[0]) for r in rows]

    async def add_symbol(
        self,
        guild_id: int | None,
        user_id: int,
        symbol: str,
    ) -> tuple[bool, str]:
        """Add a symbol to the user's watchlist in this server; returns (added, message)."""
        scope = self._scope(guild_id)
        clean = symbol.strip().upper()
        async with self._lock:
            return await asyncio.to_thread(self._add_sync, scope, user_id, clean)

    def _add_sync(self, guild_id: int, user_id: int, symbol: str) -> tuple[bool, str]:
        conn = self._get_conn()
        existing = self._list_sync(guild_id, user_id)
        if symbol in existing:
            return False, f"`{symbol}` is already on your watchlist."
        if len(existing) >= MAX_WATCHLIST_ITEMS:
            return False, f"Watchlist limit reached ({MAX_WATCHLIST_ITEMS} tickers max per server)."
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        conn.execute(
            "INSERT INTO watchlists (guild_id, user_id, symbol, added_at_utc) VALUES (?, ?, ?, ?)",
            (guild_id, user_id, symbol, now),
        )
        conn.commit()
        return True, f"Added `{symbol}` to your server watchlist."

    async def remove_symbol(
        self,
        guild_id: int | None,
        user_id: int,
        symbol: str,
    ) -> tuple[bool, str]:
        scope = self._scope(guild_id)
        clean = symbol.strip().upper()
        async with self._lock:
            return await asyncio.to_thread(self._remove_sync, scope, user_id, clean)

    def _remove_sync(self, guild_id: int, user_id: int, symbol: str) -> tuple[bool, str]:
        conn = self._get_conn()
        cur = conn.execute(
            "DELETE FROM watchlists WHERE guild_id = ? AND user_id = ? AND symbol = ?",
            (guild_id, user_id, symbol),
        )
        conn.commit()
        if cur.rowcount:
            return True, f"Removed `{symbol}` from your server watchlist."
        return False, f"`{symbol}` was not on your watchlist."

    async def clear(self, guild_id: int | None, user_id: int) -> int:
        scope = self._scope(guild_id)
        async with self._lock:
            return await asyncio.to_thread(self._clear_sync, scope, user_id)

    def _clear_sync(self, guild_id: int, user_id: int) -> int:
        conn = self._get_conn()
        cur = conn.execute(
            "DELETE FROM watchlists WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        )
        conn.commit()
        return int(cur.rowcount or 0)
