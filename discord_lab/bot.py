"""Discord Lab bot initialization, cog loading, and command error handling."""

from __future__ import annotations

import logging

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab.config import Settings
from discord_lab.llm.base import LLMProvider
from discord_lab.modules.finance import (
    FinanceDataClient,
    WatchlistStore,
    register_finance_tools,
)
from discord_lab.modules.gaming import GamingAPIClient, register_gaming_tools
from discord_lab.modules.math_assistant.tools import register_math_tools
from discord_lab.orchestrator import (
    AIOrchestrator,
    ToolRegistry,
    register_builtin_tools,
)
from discord_lab.rag import WebRAGRetriever, register_rag_tools

logger = logging.getLogger(__name__)

INITIAL_COGS = (
    "discord_lab.cogs.ask",
    "discord_lab.cogs.general",
    "discord_lab.cogs.math",
    "discord_lab.cogs.game",
    "discord_lab.cogs.stock",
)


class DiscordLabBot(commands.Bot):
    """Main Discord.py bot instance for Discord Lab."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        *,
        gaming_client: GamingAPIClient | None = None,
        finance_client: FinanceDataClient | None = None,
        watchlist_store: WatchlistStore | None = None,
        rag_retriever: WebRAGRetriever | None = None,
        tool_registry: ToolRegistry | None = None,
        orchestrator: AIOrchestrator | None = None,
    ) -> None:
        intents = discord.Intents.default()
        intents.message_content = settings.enable_message_content_intent

        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
        )
        self.settings = settings
        self.llm_provider = llm_provider
        self.gaming_client = gaming_client or GamingAPIClient()
        self.finance_client = finance_client or FinanceDataClient()
        self.watchlist_store = watchlist_store or WatchlistStore()
        self.rag_retriever = rag_retriever or WebRAGRetriever(
            google_cse_api_key=settings.google_cse_api_key,
            google_cse_cx=settings.google_cse_cx,
        )

        if tool_registry is None:
            tool_registry = ToolRegistry()
            register_builtin_tools(tool_registry)
            register_math_tools(tool_registry)
            register_gaming_tools(tool_registry, self.gaming_client)
            register_finance_tools(tool_registry, self.finance_client, self.watchlist_store)
            register_rag_tools(tool_registry, self.rag_retriever)
        self.tool_registry = tool_registry

        self.orchestrator = orchestrator or AIOrchestrator(
            llm_provider=llm_provider,
            tool_registry=self.tool_registry,
        )

    async def setup_hook(self) -> None:
        """Load cogs, register error handlers, and sync slash commands."""
        for extension in INITIAL_COGS:
            await self.load_extension(extension)
            logger.info("Loaded extension: %s", extension)

        self.tree.on_error = self._on_app_command_error

        if self.settings.discord_guild_id is not None:
            guild = discord.Object(id=self.settings.discord_guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info(
                "Synced %d slash command(s) to guild_id=%s",
                len(synced),
                self.settings.discord_guild_id,
            )
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global slash command(s)", len(synced))

    async def on_ready(self) -> None:
        """Log connection readiness without exposing credentials."""
        user_label = str(self.user) if self.user else "unknown"
        logger.info(
            "Discord Lab connected as %s across %d guild(s) (%d tool(s) registered)",
            user_label,
            len(self.guilds),
            len(self.tool_registry.list_tools()),
        )

    async def _on_app_command_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        """Handle uncaught slash-command errors cleanly."""
        logger.exception("Unhandled error in slash command: %s", type(error).__name__)
        message = "Something went wrong while running that command. Please try again."
        if interaction.response.is_done():
            await interaction.followup.send(message, ephemeral=True)
        else:
            await interaction.response.send_message(message, ephemeral=True)

    async def close(self) -> None:
        """Close external clients cleanly when shutting down."""
        await self.rag_retriever.close()
        await self.watchlist_store.close()
        await self.gaming_client.close()
        await self.llm_provider.close()
        await super().close()
