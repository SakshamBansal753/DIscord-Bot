"""Conversational /ask slash command cog routed through AIOrchestrator."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab.llm.base import LLMError
from discord_lab.orchestrator import ToolContext
from discord_lab.utils.text import sanitize_user_prompt, split_discord_message

if TYPE_CHECKING:
    from discord_lab.bot import DiscordLabBot

logger = logging.getLogger(__name__)


class AskCog(commands.Cog):
    """Handles natural-language /ask queries through the AI orchestrator."""

    def __init__(self, bot: DiscordLabBot) -> None:
        self.bot = bot

    @app_commands.command(
        name="ask",
        description="Ask Discord Lab a question or start a helpful explanation.",
    )
    @app_commands.describe(
        prompt="Your question or request for Discord Lab",
        private="If true, only you can see the response",
    )
    async def ask(
        self,
        interaction: discord.Interaction,
        prompt: str,
        private: bool = False,
    ) -> None:
        """Route a user's prompt through AIOrchestrator and reply in Discord."""
        try:
            clean_prompt = sanitize_user_prompt(prompt)
        except ValueError as exc:
            await interaction.response.send_message(str(exc), ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)

        context = ToolContext(
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            user_id=interaction.user.id,
            username=str(interaction.user),
        )

        try:
            result = await self.bot.orchestrator.run(clean_prompt, context=context)
        except LLMError as exc:
            logger.warning(
                "/ask failed for guild_id=%s user_id=%s: %s",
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
    """Register the AskCog with the Discord Lab bot."""
    await bot.add_cog(AskCog(bot))
