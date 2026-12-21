"""Built-in safe utility tools registered in Phase 2."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from discord_lab import __phase__, __version__
from discord_lab.orchestrator.tools import ToolContext, ToolDefinition, ToolRegistry, ToolResult


async def _get_current_utc_time(
    arguments: dict[str, Any],
    context: ToolContext,
) -> ToolResult:
    now = datetime.now(timezone.utc)
    return ToolResult(
        tool_name="get_current_utc_time",
        success=True,
        data={
            "utc_iso": now.isoformat(),
            "utc_date": now.strftime("%Y-%m-%d"),
            "utc_time": now.strftime("%H:%M:%S UTC"),
            "weekday": now.strftime("%A"),
        },
    )


async def _get_discord_lab_info(
    arguments: dict[str, Any],
    context: ToolContext,
) -> ToolResult:
    return ToolResult(
        tool_name="get_discord_lab_info",
        success=True,
        data={
            "name": "Discord Lab",
            "version": __version__,
            "phase": __phase__,
            "in_server": context.guild_id is not None,
            "active_commands": [
                "/ask",
                "/math eval",
                "/math algebra",
                "/math system",
                "/math calculus",
                "/math matrix",
                "/math stats",
                "/math convert",
                "/math plot",
                "/game recommend",
                "/game compare",
                "/game guide",
                "/game deals",
                "/stock price",
                "/stock research",
                "/stock compare",
                "/stock history",
                "/stock news",
                "/stock calc",
                "/stock watchlist",
                "/help",
                "/ping",
            ],
            "active_modules": [
                "Mathematics (SymPy/NumPy/Matplotlib)",
                "Gaming Assistant (Steam/FreeToGame/CheapShark)",
                "Stock & Financial Research (yfinance/NumPy/Matplotlib)",
            ],
            "planned_modules": [
                "Consent-based Voice Transcription & Notes",
                "Permissions & Security Hardening",
                "Server-isolated Memory (PostgreSQL - scheduled last)",
            ],
        },
    )


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Register safe, deterministic Phase 2 tools."""
    registry.register(
        ToolDefinition(
            name="get_current_utc_time",
            description=(
                "Get the exact current date, day of week, and UTC time. "
                "Use this whenever the user asks for today's date or current UTC time."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_get_current_utc_time,
            category="utility",
        )
    )
    registry.register(
        ToolDefinition(
            name="get_discord_lab_info",
            description=(
                "Get information about Discord Lab's current version, active commands, "
                "and planned modules."
            ),
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=_get_discord_lab_info,
            category="utility",
        )
    )
