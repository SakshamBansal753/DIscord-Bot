"""Unit tests for Discord Lab Phase 1 components."""

from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from discord_lab.config import ConfigError, load_settings
from discord_lab.logging_setup import SecretRedactionFilter
from discord_lab.utils.text import sanitize_user_prompt, split_discord_message

HAS_HTTPX = importlib.util.find_spec("httpx") is not None
HAS_DISCORD = importlib.util.find_spec("discord") is not None


class TestConfigLoading(unittest.TestCase):
    """Tests for environment configuration loading and validation."""

    def _clean_env(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("DISCORD_", "LLM_", "LOG_LEVEL", "ENABLE_MESSAGE_"))
        }

    def test_missing_discord_token_raises_config_error(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=True):
            with tempfile.TemporaryDirectory() as tmp:
                env_file = Path(tmp) / ".env"
                env_file.write_text("LLM_API_KEY=sk-test1234567890abcdef\n", encoding="utf-8")
                with self.assertRaises(ConfigError) as ctx:
                    load_settings(dotenv_path=env_file)
                self.assertIn("DISCORD_TOKEN", str(ctx.exception))

    def test_placeholder_token_rejected(self) -> None:
        env = self._clean_env()
        env["DISCORD_TOKEN"] = "your_discord_bot_token_here"
        env["LLM_API_KEY"] = "sk-test1234567890abcdef"
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ConfigError):
                load_settings(dotenv_path=Path("nonexistent.env"))

    def test_local_ollama_allows_blank_api_key(self) -> None:
        env = self._clean_env()
        env["DISCORD_TOKEN"] = "fake_token_value_12345678901234567890"
        env["LLM_BASE_URL"] = "http://localhost:11434/v1"
        env["LLM_MODEL"] = "llama3.2"
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings(dotenv_path=Path("nonexistent.env"))
        self.assertEqual(settings.llm_api_key, "local-no-key")
        self.assertEqual(settings.llm_model, "llama3.2")

    def test_valid_dotenv_loaded(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=True):
            with tempfile.TemporaryDirectory() as tmp:
                env_file = Path(tmp) / ".env"
                env_file.write_text(
                    "\n".join(
                        [
                            "DISCORD_TOKEN=abc12345678901234567890",
                            "DISCORD_GUILD_ID=123456789012345678",
                            "LLM_BASE_URL=https://api.openai.com/v1/",
                            "LLM_API_KEY=sk-test1234567890abcdef",
                            "LLM_MODEL=gpt-4o-mini",
                            "LLM_TEMPERATURE=0.2",
                            "LOG_LEVEL=debug",
                        ]
                    ),
                    encoding="utf-8",
                )
                settings = load_settings(dotenv_path=env_file)
                self.assertEqual(settings.discord_guild_id, 123456789012345678)
                self.assertEqual(settings.llm_base_url, "https://api.openai.com/v1")
                self.assertEqual(settings.llm_temperature, 0.2)
                self.assertEqual(settings.log_level, "DEBUG")

    def test_invalid_guild_id_rejected(self) -> None:
        env = self._clean_env()
        env["DISCORD_TOKEN"] = "abc12345678901234567890"
        env["DISCORD_GUILD_ID"] = "not-a-number"
        env["LLM_API_KEY"] = "sk-test1234567890abcdef"
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ConfigError):
                load_settings(dotenv_path=Path("nonexistent.env"))


class TestSecretRedactionFilter(unittest.TestCase):
    """Tests for secret redaction in logs."""

    def test_redacts_known_secrets_and_patterns(self) -> None:
        flt = SecretRedactionFilter(secrets=("my-super-secret-discord-token",))
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Token=%s auth=Bearer secret-bearer-xyz key=sk-abcdefghijklmnop1234",
            args=("my-super-secret-discord-token",),
            exc_info=None,
        )
        self.assertTrue(flt.filter(record))
        formatted = record.getMessage()
        self.assertNotIn("my-super-secret-discord-token", formatted)
        self.assertNotIn("secret-bearer-xyz", formatted)
        self.assertNotIn("sk-abcdefghijklmnop1234", formatted)
        self.assertIn("[REDACTED]", formatted)


class TestTextHelpers(unittest.TestCase):
    """Tests for prompt sanitization and Discord message splitting."""

    def test_sanitize_prompt_rejects_empty_and_oversized(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_user_prompt("   \x00  ")
        with self.assertRaises(ValueError):
            sanitize_user_prompt("a" * 2001)
        self.assertEqual(sanitize_user_prompt("  hello\x00 world "), "hello world")

    def test_split_preserves_short_text_and_splits_long_code_blocks(self) -> None:
        self.assertEqual(split_discord_message("Hello!"), ["Hello!"])

        long_code = "```python\n" + "\n".join(f"print({i})" for i in range(400)) + "\n```"
        chunks = split_discord_message(long_code, max_len=300)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 300)
            self.assertEqual(chunk.count("```") % 2, 0)

    def test_format_for_discord_converts_markdown_tables_to_cards(self) -> None:
        from discord_lab.utils.text import format_for_discord

        raw = (
            "Live Steam data\n\n"
            "| Game | Price | Discount | Metacritic |\n"
            "|------|-------|----------|------------|\n"
            "| **Phantom Blade Zero** | $59.99 | 0% | 88 |\n"
            "| **Black Myth: Wukong** | $41.99 | 30% | – |\n"
        )
        formatted = format_for_discord(raw)
        self.assertNotIn("|------|", formatted)
        self.assertIn("**1.** **Phantom Blade Zero**", formatted)
        self.assertIn("• **Price:** $59.99", formatted)
        self.assertIn("• **Metacritic:** 88", formatted)
        self.assertIn("**2.** **Black Myth: Wukong**", formatted)
        self.assertNotIn("• **Metacritic:** –", formatted)


@unittest.skipUnless(HAS_HTTPX, "httpx not installed yet")
class TestOpenAICompatibleProvider(unittest.IsolatedAsyncioTestCase):
    """Tests for OpenAICompatibleProvider using a mocked httpx.AsyncClient."""

    async def test_generate_success(self) -> None:
        import httpx
        from discord_lab.llm.base import LLMMessage
        from discord_lab.llm.openai_compat import OpenAICompatibleProvider

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "Hello from Discord Lab!"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            api_key="sk-test1234567890abcdef",
            model="gpt-4o-mini",
            client=client,
        )
        try:
            resp = await provider.generate([LLMMessage(role="user", content="Hi")])
            self.assertEqual(resp.content, "Hello from Discord Lab!")
            self.assertEqual(resp.prompt_tokens, 10)
        finally:
            await client.aclose()

    async def test_generate_auth_error_raises_safe_llm_error(self) -> None:
        import httpx
        from discord_lab.llm.base import LLMError, LLMMessage
        from discord_lab.llm.openai_compat import OpenAICompatibleProvider

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(
            base_url="https://api.example.com/v1",
            api_key="sk-badkey1234567890abcd",
            model="gpt-4o-mini",
            client=client,
        )
        try:
            with self.assertRaises(LLMError) as ctx:
                await provider.generate([LLMMessage(role="user", content="Hi")])
            self.assertIn("authentication failed", ctx.exception.user_message.lower())
        finally:
            await client.aclose()


@unittest.skipUnless(HAS_DISCORD, "discord.py not installed yet")
class TestAskCog(unittest.IsolatedAsyncioTestCase):
    """Tests for the /ask Discord slash command handler."""

    async def test_ask_sends_orchestrator_reply(self) -> None:
        from discord_lab.cogs.ask import AskCog
        from discord_lab.orchestrator import OrchestratorResult

        mock_bot = MagicMock()
        mock_bot.orchestrator.run = AsyncMock(
            return_value=OrchestratorResult(
                content="42 is the answer.",
                model="test-model",
                provider_name="primary",
                tools_used=(),
                rounds=1,
            )
        )
        cog = AskCog(mock_bot)

        interaction = MagicMock()
        interaction.guild_id = 123
        interaction.channel_id = 789
        interaction.user.id = 456
        interaction.user.__str__ = lambda self: "Tester#0001"
        interaction.response.defer = AsyncMock()
        interaction.followup.send = AsyncMock()

        await cog.ask.callback(cog, interaction, prompt="What is the answer?", private=False)

        interaction.response.defer.assert_awaited_once_with(thinking=True, ephemeral=False)
        interaction.followup.send.assert_awaited_once_with("42 is the answer.", ephemeral=False)


if __name__ == "__main__":
    unittest.main()
