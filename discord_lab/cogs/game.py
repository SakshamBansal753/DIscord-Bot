"""Dedicated /game slash-command group for gaming recommendations, comparisons, builds & deals."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab.llm.base import LLMError
from discord_lab.orchestrator import ToolContext
from discord_lab.utils.text import sanitize_user_prompt, split_discord_message

if TYPE_CHECKING:
    from discord_lab.bot import DiscordLabBot

logger = logging.getLogger(__name__)


class GameCog(
    commands.GroupCog,
    name="game",
    description="Gaming recommendations, comparisons, mechanics, builds, and live deals.",
):
    """Handles /game slash subcommands."""

    def __init__(self, bot: DiscordLabBot) -> None:
        self.bot = bot
        super().__init__()

    @app_commands.command(
        name="recommend",
        description="Recommend games tailored to your preferences, budget, platform, and hardware.",
    )
    @app_commands.describe(
        preferences="Genres, vibe, solo/co-op, or games you liked",
        budget_usd="Optional max budget in USD (use 0 for free-to-play)",
        platform="Target platform (e.g. PC, Steam Deck, PS5, Xbox, Switch)",
        hardware="Optional PC/device specs (e.g. 8GB RAM, GTX 1650, integrated GPU)",
        private="If true, only you can see the response",
    )
    async def recommend(
        self,
        interaction: discord.Interaction,
        preferences: str,
        budget_usd: float | None = None,
        platform: str = "PC",
        hardware: str | None = None,
        private: bool = False,
    ) -> None:
        try:
            clean_prefs = sanitize_user_prompt(preferences, max_length=600)
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return

        if budget_usd is not None and budget_usd < 0:
            await interaction.response.send_message("Budget cannot be negative.", ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)

        parts = [
            f"Recommend games for a player with preferences: {clean_prefs}.",
            f"Platform: {platform.strip() or 'PC'}.",
        ]
        if budget_usd is not None:
            if budget_usd == 0:
                parts.append("Budget: Free-to-play ($0). Use gaming_search_catalog with free_only=true.")
            else:
                parts.append(
                    f"Budget: up to ${budget_usd:.2f} USD. Check live prices/deals using "
                    "gaming_budget_deals or gaming_search_catalog."
                )
        if hardware and hardware.strip():
            parts.append(
                f"Hardware specs: {hardware.strip()}. Check minimum PC requirements via "
                "gaming_lookup_details when recommending PC titles."
            )
        parts.append("Explain why each pick fits, its genre, price status, and hardware fit.")

        await self._run_orchestrated_reply(interaction, "\n".join(parts), private=private)

    @app_commands.command(
        name="compare",
        description="Compare two games side by side using live metadata and mechanics analysis.",
    )
    @app_commands.describe(
        game_a="First game title",
        game_b="Second game title",
        focus="Optional focus (e.g. combat, co-op, replayability, PC requirements)",
        private="If true, only you can see the response",
    )
    async def compare(
        self,
        interaction: discord.Interaction,
        game_a: str,
        game_b: str,
        focus: str | None = None,
        private: bool = False,
    ) -> None:
        try:
            clean_a = sanitize_user_prompt(game_a, max_length=120)
            clean_b = sanitize_user_prompt(game_b, max_length=120)
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)
        prompt = (
            f"Compare the games '{clean_a}' and '{clean_b}'. First call gaming_lookup_details "
            f"with titles=['{clean_a}', '{clean_b}'] to verify live prices, genres, platforms, "
            "and PC requirements. Compare gameplay mechanics, progression, solo/co-op experience, "
            "performance/requirements, and who should pick which."
        )
        if focus and focus.strip():
            prompt += f" Focus especially on: {focus.strip()[:200]}."

        await self._run_orchestrated_reply(interaction, prompt, private=private)

    @app_commands.command(
        name="guide",
        description="Explain game mechanics, strategies, or suggest character builds and loadouts.",
    )
    @app_commands.describe(
        game="Game title (e.g. Elden Ring, Valorant, Hades II)",
        mode="Type of help: mechanics, strategy, or build",
        details="Specific boss, weapon, role, playstyle, or question",
        private="If true, only you can see the response",
    )
    async def guide(
        self,
        interaction: discord.Interaction,
        game: str,
        mode: Literal["mechanics", "strategy", "build"],
        details: str | None = None,
        private: bool = False,
    ) -> None:
        try:
            clean_game = sanitize_user_prompt(game, max_length=120)
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)

        mode_instructions = {
            "mechanics": "Explain the core mechanics clearly, including interactions, edge cases, and tips.",
            "strategy": "Provide practical, actionable strategy, positioning/economy/progression advice, and common mistakes to avoid.",
            "build": "Suggest a concrete character build or loadout (roles/stats/gear/synergies, strengths, weaknesses, and alternatives).",
        }
        prompt = (
            f"Gaming guide request for '{clean_game}' (mode={mode}). "
            f"Use `rag_web_search` for current patch meta, guides, or builds for '{clean_game}', "
            f"and optionally check `gaming_lookup_details`. "
            f"{mode_instructions[mode]} Cite sources when using retrieved web info and never invent fake patch notes."
        )
        if details and details.strip():
            prompt += f"\nPlayer details/question: {details.strip()[:500]}"

        await self._run_orchestrated_reply(interaction, prompt, private=private)

    @app_commands.command(
        name="deals",
        description="Fetch live discounted PC game deals under a USD budget (no AI guessing).",
    )
    @app_commands.describe(
        max_price_usd="Maximum USD sale price (default: 15)",
        query="Optional game title filter",
        private="If true, only you can see the response",
    )
    async def deals(
        self,
        interaction: discord.Interaction,
        max_price_usd: float = 15.0,
        query: str | None = None,
        private: bool = False,
    ) -> None:
        if max_price_usd < 0 or max_price_usd > 200:
            await interaction.response.send_message(
                "Please enter a budget between $0 and $200.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True, ephemeral=private)
        deals = await self.bot.gaming_client.search_budget_deals(
            max_price_usd=max_price_usd,
            title=query,
            limit=6,
        )
        if not deals:
            await interaction.followup.send(
                f"No live PC deals found under `${max_price_usd:.2f}` right now.",
                ephemeral=private,
            )
            return

        embed = discord.Embed(
            title=f"Live PC Game Deals (<= ${max_price_usd:.2f})",
            color=discord.Color.purple(),
        )
        for deal in deals:
            meta = f" | Metacritic: {deal.metacritic_score}" if deal.metacritic_score else ""
            discount = f" (-{deal.discount_percent}%)" if deal.discount_percent else ""
            link = f" • [View Deal]({deal.url})" if deal.url else ""
            embed.add_field(
                name=deal.title,
                value=f"**{deal.price_display}**{discount}{meta}{link}",
                inline=False,
            )
        embed.set_footer(text="Live pricing retrieved from CheapShark Deals API")
        await interaction.followup.send(embed=embed, ephemeral=private)

    async def _run_orchestrated_reply(
        self,
        interaction: discord.Interaction,
        prompt: str,
        *,
        private: bool,
    ) -> None:
        context = ToolContext(
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            user_id=interaction.user.id,
            username=str(interaction.user),
        )
        try:
            result = await self.bot.orchestrator.run(
                prompt,
                context=context,
                tool_categories=("gaming", "rag"),
            )
        except LLMError as exc:
            logger.warning(
                "/game failed for guild_id=%s user_id=%s: %s",
                interaction.guild_id,
                interaction.user.id,
                exc,
            )
            await interaction.followup.send(exc.user_message, ephemeral=True)
            return

        reply_text = result.content
        if result.tools_used:
            unique_tools = ", ".join(dict.fromkeys(result.tools_used))
            reply_text = f"{reply_text}\n\n-# Tools used: `{unique_tools}`"

        for chunk in split_discord_message(reply_text):
            await interaction.followup.send(chunk, ephemeral=private)


async def setup(bot: DiscordLabBot) -> None:
    """Register the GameCog with the Discord Lab bot."""
    await bot.add_cog(GameCog(bot))
