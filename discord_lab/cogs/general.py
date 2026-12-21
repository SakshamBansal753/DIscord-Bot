"""General utility slash commands (/help and /ping) for Discord Lab."""

from __future__ import annotations

from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab import __phase__, __version__

if TYPE_CHECKING:
    from discord_lab.bot import DiscordLabBot


class GeneralCog(commands.Cog):
    """Provides /help and /ping commands for status verification and discovery."""

    def __init__(self, bot: DiscordLabBot) -> None:
        self.bot = bot

    @app_commands.command(
        name="help",
        description="List available Discord Lab commands and current capabilities.",
    )
    async def help_command(self, interaction: discord.Interaction) -> None:
        """Display active commands, registered tools, and upcoming modules."""
        tool_names = ", ".join(
            f"`{t.name}`" for t in self.bot.tool_registry.list_tools()
        ) or "None"
        fallback_count = len(self.bot.settings.llm_fallbacks)

        embed = discord.Embed(
            title=f"Discord Lab (v{__version__} - Phase {__phase__})",
            description=(
                "An intelligent, multi-purpose AI assistant operating directly inside Discord."
            ),
            color=discord.Color.blurple(),
        )
        embed.add_field(
            name="Available Commands",
            value=(
                "`/ask <prompt> [private]` — Ask Discord Lab (domain-scoped + tool routing).\n"
                "`/math eval|algebra|system|calculus|matrix|stats|convert|plot` — Deterministic Python math.\n"
                "`/game recommend|compare|guide|deals` — Gaming assistant & live Steam/deal lookups.\n"
                "`/stock price|research|compare|history|news|calc|watchlist` — Stock & financial research.\n"
                "`/ping` — Check bot latency, model, and fallback status.\n"
                "`/help` — Show this command overview."
            ),
            inline=False,
        )
        embed.add_field(
            name="Active Engines (Phase 6)",
            value=(
                f"Registered tools: {tool_names}\n"
                f"Fallback LLM providers configured: **{fallback_count}**"
            ),
            inline=False,
        )
        embed.add_field(
            name="Upcoming Modules",
            value=(
                "Consent-Based Voice Notes (Phase 7) • Permissions & Security Hardening (Phase 8) • "
                "Server-Isolated Memory (Deferred to End)"
            ),
            inline=False,
        )
        await interaction.response.send_message(embed=embed, ephemeral=True)

    @app_commands.command(
        name="ping",
        description="Verify that Discord Lab is online and responsive.",
    )
    async def ping(self, interaction: discord.Interaction) -> None:
        """Reply with Discord gateway latency and configured LLM status."""
        latency_ms = round(self.bot.latency * 1000)
        fallback_count = len(self.bot.settings.llm_fallbacks)
        tool_count = len(self.bot.tool_registry.list_tools())
        await interaction.response.send_message(
            f"Pong! Gateway latency: **{latency_ms} ms** | "
            f"Primary model: `{self.bot.settings.llm_model}` | "
            f"Fallbacks: **{fallback_count}** | Tools: **{tool_count}**",
            ephemeral=True,
        )


async def setup(bot: DiscordLabBot) -> None:
    """Register the GeneralCog with the Discord Lab bot."""
    await bot.add_cog(GeneralCog(bot))
