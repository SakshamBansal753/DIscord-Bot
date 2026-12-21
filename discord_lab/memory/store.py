"""Abstract storage contract for server-isolated conversation memory."""

from __future__ import annotations

from abc import ABC, abstractmethod

from discord_lab.memory.models import (
    MemoryMessage,
    MemoryStats,
    ServerConfig,
    UserPrivacySettings,
)


def normalize_guild_scope(guild_id: int | None) -> int:
    """Map DMs (None) to isolated guild scope 0; real servers keep positive IDs."""
    return int(guild_id) if guild_id is not None else 0


def truncate_for_storage(text: str, max_chars: int = 4000) -> str:
    """Enforce per-message storage limits safely."""
    cleaned = text.replace("\x00", "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


class MemoryStore(ABC):
    """Interface implemented by PostgreSQL and SQLite conversation memory backends."""

    @abstractmethod
    async def initialize(self) -> None:
        """Create schema/tables and prepare database connections."""

    @abstractmethod
    async def close(self) -> None:
        """Close database connections cleanly."""

    @abstractmethod
    async def get_server_config(self, guild_id: int) -> ServerConfig:
        """Return ServerConfig for guild_id (or defaults if not yet customized)."""

    @abstractmethod
    async def upsert_server_config(self, config: ServerConfig) -> ServerConfig:
        """Insert or update ServerConfig for guild_id."""

    @abstractmethod
    async def get_user_privacy(self, guild_id: int, user_id: int) -> UserPrivacySettings:
        """Return user privacy settings strictly within guild_id."""

    @abstractmethod
    async def set_user_opt_in(
        self,
        guild_id: int,
        user_id: int,
        opt_in: bool,
    ) -> UserPrivacySettings:
        """Update user memory opt-in preference strictly within guild_id."""

    @abstractmethod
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
        """Store a user+assistant turn and enforce retention and storage limits."""

    @abstractmethod
    async def get_recent_history(
        self,
        guild_id: int,
        channel_id: int,
        user_id: int,
        *,
        limit: int,
        retention_days: int,
    ) -> list[MemoryMessage]:
        """Fetch recent non-expired messages scoped strictly to (guild_id, channel_id, user_id)."""

    @abstractmethod
    async def get_user_stats(self, guild_id: int, user_id: int) -> MemoryStats:
        """Return count and timestamps of stored messages for (guild_id, user_id)."""

    @abstractmethod
    async def delete_user_history(self, guild_id: int, user_id: int) -> int:
        """Delete all stored messages for user_id inside guild_id only."""

    @abstractmethod
    async def delete_server_history(self, guild_id: int) -> int:
        """Delete all stored messages for guild_id."""

    @abstractmethod
    async def purge_expired(self, guild_id: int | None = None, retention_days: int = 30) -> int:
        """Delete expired messages older than retention_days."""
