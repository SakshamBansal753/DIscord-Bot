"""Data models for server-isolated conversation memory and privacy settings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Per-server memory, retention, and community-rules configuration."""

    guild_id: int
    memory_enabled: bool = True
    max_history_messages: int = 10
    retention_days: int = 30
    allow_user_context: bool = True
    server_rules: str = ""


@dataclass(frozen=True, slots=True)
class UserPrivacySettings:
    """Per-user privacy preference scoped to a single Discord server."""

    guild_id: int
    user_id: int
    memory_opt_in: bool = True


@dataclass(frozen=True, slots=True)
class MemoryMessage:
    """A stored conversation turn message scoped to guild, channel, and user."""

    id: int | None
    guild_id: int
    channel_id: int
    user_id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class MemoryStats:
    """Summary of stored conversation messages for a user in a server."""

    message_count: int
    oldest_at: datetime | None = None
    newest_at: datetime | None = None
