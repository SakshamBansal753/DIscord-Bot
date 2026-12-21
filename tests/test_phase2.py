"""Unit tests for Discord Lab Phase 2 (orchestrator, tool routing, and fallback)."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import unittest
from unittest.mock import patch

from discord_lab.config import ConfigError, load_settings
from discord_lab.llm.base import LLMError, LLMMessage, LLMProvider, LLMResponse, ToolCall
from discord_lab.llm.fallback import FallbackLLMProvider
from discord_lab.logging_setup import SecretRedactionFilter
from discord_lab.orchestrator import (
    AIOrchestrator,
    ToolContext,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
    register_builtin_tools,
)

HAS_HTTPX = importlib.util.find_spec("httpx") is not None


class _FakeLLMProvider(LLMProvider):
    """Scripted fake LLMProvider for deterministic orchestrator/fallback tests."""

    def __init__(
        self,
        responses: list[LLMResponse | Exception],
        provider_name: str = "fake",
    ) -> None:
        self._responses = list(responses)
        self.provider_name = provider_name
        self.calls: list[dict[str, object]] = []

    async def generate(
        self,
        messages,
        *,
        tools=None,
        max_tokens=None,
        temperature=None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TestFallbackConfigAndRedaction(unittest.TestCase):
    """Tests for multi-provider fallback config and Groq/Gemini key redaction."""

    def _base_env(self) -> dict[str, str]:
        return {
            "DISCORD_TOKEN": "fake_token_value_12345678901234567890",
            "LLM_BASE_URL": "https://api.groq.com/openai/v1",
            "LLM_API_KEY": "gsk_primary1234567890abcdef",
            "LLM_MODEL": "openai/gpt-oss-20b",
        }

    def test_loads_fallback_providers_and_includes_secrets(self) -> None:
        env = self._base_env()
        env.update(
            {
                "LLM_FALLBACK_1_NAME": "gemini",
                "LLM_FALLBACK_1_BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai",
                "LLM_FALLBACK_1_API_KEY": "AIzaSyTestKeyValue1234567890",
                "LLM_FALLBACK_1_MODEL": "gemini-2.5-flash",
            }
        )
        from pathlib import Path
        with patch.dict(os.environ, env, clear=True):
            settings = load_settings(dotenv_path=Path("nonexistent.env"))

        providers = settings.llm_providers()
        self.assertEqual(len(providers), 2)
        self.assertEqual(providers[0].name, "primary")
        self.assertEqual(providers[1].name, "gemini")
        self.assertIn("AIzaSyTestKeyValue1234567890", settings.secret_values())

    def test_partial_fallback_raises_config_error(self) -> None:
        from pathlib import Path
        env = self._base_env()
        env["LLM_FALLBACK_1_BASE_URL"] = "https://openrouter.ai/api/v1"
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ConfigError):
                load_settings(dotenv_path=Path("nonexistent.env"))

    def test_redacts_groq_and_gemini_key_patterns(self) -> None:
        flt = SecretRedactionFilter()
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="groq=gsk_1234567890abcdefghij gemini=AIzaSyAbCdEfGhIjKlMnOpQrStUvWx",
            args=(),
            exc_info=None,
        )
        flt.filter(record)
        msg = record.getMessage()
        self.assertNotIn("gsk_1234567890abcdefghij", msg)
        self.assertNotIn("AIzaSyAbCdEfGhIjKlMnOpQrStUvWx", msg)
        self.assertIn("gsk_[REDACTED]", msg)
        self.assertIn("AIza[REDACTED]", msg)


class TestFallbackLLMProvider(unittest.IsolatedAsyncioTestCase):
    """Tests for FallbackLLMProvider retryable vs non-retryable handling."""

    async def test_falls_back_on_retryable_error(self) -> None:
        p1 = _FakeLLMProvider(
            [LLMError("rate limit", retryable=True, status_code=429)],
            provider_name="groq",
        )
        p2 = _FakeLLMProvider(
            [LLMResponse(content="From Gemini", model="gemini-2.5-flash", provider_name="gemini")],
            provider_name="gemini",
        )
        fallback = FallbackLLMProvider([p1, p2])
        resp = await fallback.generate([LLMMessage(role="user", content="hi")])
        self.assertEqual(resp.content, "From Gemini")
        self.assertEqual(resp.provider_name, "gemini")

    async def test_does_not_fallback_on_non_retryable_auth_error(self) -> None:
        p1 = _FakeLLMProvider(
            [LLMError("bad auth", retryable=False, status_code=401)],
            provider_name="groq",
        )
        p2 = _FakeLLMProvider(
            [LLMResponse(content="Should not run", model="m", provider_name="gemini")],
            provider_name="gemini",
        )
        fallback = FallbackLLMProvider([p1, p2])
        with self.assertRaises(LLMError):
            await fallback.generate([LLMMessage(role="user", content="hi")])
        self.assertEqual(len(p2.calls), 0)


class TestToolRegistryAndOrchestrator(unittest.IsolatedAsyncioTestCase):
    """Tests for ToolRegistry and AIOrchestrator tool-calling loops."""

    def _ctx(self, perms: frozenset[str] = frozenset()) -> ToolContext:
        return ToolContext(
            guild_id=111,
            channel_id=222,
            user_id=333,
            username="Tester#0001",
            permissions=perms,
        )

    async def test_builtin_tools_execute_safely(self) -> None:
        registry = ToolRegistry()
        register_builtin_tools(registry)
        res = await registry.execute("get_current_utc_time", {}, self._ctx())
        self.assertTrue(res.success)
        self.assertIn("utc_iso", res.data)

        unknown = await registry.execute("delete_server", {}, self._ctx())
        self.assertFalse(unknown.success)
        self.assertIn("Unknown tool", unknown.error or "")

    async def test_permission_restricted_tool_blocked(self) -> None:
        registry = ToolRegistry()

        async def admin_tool(args, ctx):
            return ToolResult(tool_name="admin_only", success=True, data="ok")

        registry.register(
            ToolDefinition(
                name="admin_only",
                description="Admin tool",
                parameters={"type": "object", "properties": {}},
                handler=admin_tool,
                required_permission="admin",
            )
        )
        denied = await registry.execute("admin_only", {}, self._ctx())
        self.assertFalse(denied.success)
        self.assertEqual(registry.openai_schemas(self._ctx()), [])

        allowed = await registry.execute("admin_only", {}, self._ctx(frozenset({"admin"})))
        self.assertTrue(allowed.success)

    async def test_orchestrator_runs_tool_loop_and_synthesizes(self) -> None:
        registry = ToolRegistry()
        register_builtin_tools(registry)

        fake_llm = _FakeLLMProvider(
            [
                LLMResponse(
                    content="",
                    model="test-model",
                    provider_name="groq",
                    tool_calls=(ToolCall(id="tc_1", name="get_discord_lab_info", arguments={}),),
                ),
                LLMResponse(
                    content="Discord Lab is currently on Phase 2!",
                    model="test-model",
                    provider_name="groq",
                ),
            ]
        )
        orchestrator = AIOrchestrator(llm_provider=fake_llm, tool_registry=registry)
        result = await orchestrator.run("What phase is Discord Lab on?", context=self._ctx())

        self.assertEqual(result.content, "Discord Lab is currently on Phase 2!")
        self.assertEqual(result.tools_used, ("get_discord_lab_info",))
        self.assertEqual(result.rounds, 2)
        second_call_msgs = fake_llm.calls[1]["messages"]
        tool_msgs = [m for m in second_call_msgs if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        payload = json.loads(tool_msgs[0].content)
        self.assertTrue(payload["ok"])
        from discord_lab import __phase__

        self.assertEqual(payload["result"]["phase"], __phase__)

    async def test_orchestrator_retries_without_tools_on_http_400(self) -> None:
        registry = ToolRegistry()
        register_builtin_tools(registry)

        fake_llm = _FakeLLMProvider(
            [
                LLMError("tools unsupported", retryable=False, status_code=400),
                LLMResponse(content="Plain reply works!", model="plain-model", provider_name="fake"),
            ]
        )
        orchestrator = AIOrchestrator(llm_provider=fake_llm, tool_registry=registry)
        result = await orchestrator.run("Hello", context=self._ctx())

        self.assertEqual(result.content, "Plain reply works!")
        self.assertIsNotNone(fake_llm.calls[0]["tools"])
        self.assertIsNone(fake_llm.calls[1]["tools"])

    async def test_category_filtering_limits_sent_tool_schemas(self) -> None:
        from discord_lab.modules.math_assistant.tools import register_math_tools

        registry = ToolRegistry()
        register_builtin_tools(registry)
        register_math_tools(registry)

        fake_llm = _FakeLLMProvider(
            [LLMResponse(content="Done", model="m", provider_name="fake")]
        )
        orchestrator = AIOrchestrator(llm_provider=fake_llm, tool_registry=registry)
        await orchestrator.run(
            "Check time",
            context=self._ctx(),
            tool_categories=("utility",),
        )
        sent_tools = fake_llm.calls[0]["tools"]
        sent_names = {t["function"]["name"] for t in sent_tools}
        self.assertEqual(sent_names, {"get_current_utc_time", "get_discord_lab_info"})


@unittest.skipUnless(HAS_HTTPX, "httpx not installed yet")
class TestOpenAICompatToolParsing(unittest.IsolatedAsyncioTestCase):
    """Tests OpenAICompatibleProvider sending tools and parsing tool_calls."""

    async def test_parses_tool_calls_from_response(self) -> None:
        import httpx
        from discord_lab.llm.openai_compat import OpenAICompatibleProvider

        captured_payload: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_payload.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-20b",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "get_current_utc_time",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = OpenAICompatibleProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk_test1234567890abcdef",
            model="openai/gpt-oss-20b",
            provider_name="groq",
            client=client,
        )
        try:
            resp = await provider.generate(
                [LLMMessage(role="user", content="What time is it?")],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_current_utc_time",
                            "description": "Get UTC time",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            )
            self.assertEqual(captured_payload["tool_choice"], "auto")
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].name, "get_current_utc_time")
            self.assertEqual(resp.tool_calls[0].id, "call_abc")
        finally:
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
