"""Entrypoint to start the Discord Lab bot."""

from __future__ import annotations

import logging
import sys

import discord

from discord_lab.bot import DiscordLabBot
from discord_lab.config import ConfigError, Settings, load_settings
from discord_lab.llm.fallback import FallbackLLMProvider
from discord_lab.llm.openai_compat import OpenAICompatibleProvider
from discord_lab.logging_setup import setup_logging


def _build_llm_provider(settings: Settings) -> FallbackLLMProvider:
    providers = [
        OpenAICompatibleProvider(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            model=cfg.model,
            provider_name=cfg.name,
            timeout_seconds=settings.llm_timeout_seconds,
            default_max_tokens=settings.llm_max_tokens,
            default_temperature=settings.llm_temperature,
        )
        for cfg in settings.llm_providers()
    ]
    return FallbackLLMProvider(providers)


def main() -> int:
    """Load configuration, initialize logging and services, and start the bot."""
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1

    setup_logging(level=settings.log_level, secrets=settings.secret_values())
    logger = logging.getLogger("discord_lab.run")
    logger.info(
        "Starting Discord Lab with primary model=%s (%d fallback provider(s))",
        settings.llm_model,
        len(settings.llm_fallbacks),
    )

    llm_provider = _build_llm_provider(settings)
    bot = DiscordLabBot(settings=settings, llm_provider=llm_provider)

    try:
        bot.run(settings.discord_token, log_handler=None)
    except discord.LoginFailure:
        logger.error(
            "Discord rejected DISCORD_TOKEN. Verify the token in .env and reset it in the "
            "Discord Developer Portal if needed."
        )
        return 1
    except discord.PrivilegedIntentsRequired:
        logger.error(
            "A privileged Discord intent was requested but is not enabled in the "
            "Developer Portal. Set ENABLE_MESSAGE_CONTENT_INTENT=false in .env or enable "
            "Message Content Intent in Bot settings."
        )
        return 1
    except KeyboardInterrupt:
        logger.info("Discord Lab stopped by user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
