"""OpenAI-compatible async HTTP LLM provider with tool-calling support."""

from __future__ import annotations

import json
import logging
from typing import Any, Sequence

import httpx

from discord_lab.llm.base import LLMError, LLMMessage, LLMProvider, LLMResponse, ToolCall

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(LLMProvider):
    """Async client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        provider_name: str = "primary",
        timeout_seconds: float = 45.0,
        default_max_tokens: int = 1200,
        default_temperature: float = 0.4,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.provider_name = provider_name
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
        )

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must contain at least one message.")

        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_message(m) for m in messages],
            "max_tokens": max_tokens or self.default_max_tokens,
            "temperature": (
                self.default_temperature if temperature is None else temperature
            ),
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(endpoint, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            logger.warning(
                "LLM request timed out for provider=%s model=%s",
                self.provider_name,
                self.model,
            )
            raise LLMError(
                "LLM request timed out.",
                user_message="The AI model took too long to respond. Please try again.",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            logger.error(
                "Network error calling provider=%s: %s",
                self.provider_name,
                type(exc).__name__,
            )
            raise LLMError(
                f"Network error calling LLM endpoint: {type(exc).__name__}",
                user_message=(
                    "Could not connect to the configured AI provider. "
                    "Check LLM_BASE_URL and your internet or local server status."
                ),
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            self._raise_for_http_error(response)

        try:
            data = response.json()
        except ValueError as exc:
            logger.error(
                "LLM endpoint returned invalid JSON (provider=%s status=%s)",
                self.provider_name,
                response.status_code,
            )
            raise LLMError(
                "LLM provider returned invalid JSON.",
                retryable=True,
            ) from exc

        content, tool_calls = _extract_message_parts(data)
        usage = data.get("usage") if isinstance(data, dict) else None
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_tokens = (
            usage.get("completion_tokens") if isinstance(usage, dict) else None
        )
        returned_model = str(data.get("model") or self.model)

        return LLMResponse(
            content=content,
            model=returned_model,
            provider_name=self.provider_name,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _raise_for_http_error(self, response: httpx.Response) -> None:
        status = response.status_code
        detail = _safe_error_detail(response)
        logger.error(
            "LLM HTTP error provider=%s status=%s detail=%s",
            self.provider_name,
            status,
            detail,
        )

        if status in (401, 403):
            raise LLMError(
                f"LLM authentication failed (HTTP {status}).",
                user_message=(
                    "AI provider authentication failed. "
                    "Please ask the bot owner to verify LLM_API_KEY in .env."
                ),
                retryable=False,
                status_code=status,
            )
        if status == 400:
            raise LLMError(
                f"LLM rejected request (HTTP 400): {detail}",
                user_message="The AI model rejected the request format.",
                retryable=False,
                status_code=status,
            )
        if status == 404:
            raise LLMError(
                f"LLM endpoint or model not found (HTTP 404): {detail}",
                user_message=(
                    "The configured AI model or endpoint was not found. "
                    "Please check LLM_BASE_URL and LLM_MODEL in .env."
                ),
                retryable=True,
                status_code=status,
            )
        if status == 429:
            raise LLMError(
                f"LLM rate limited (HTTP 429): {detail}",
                user_message="The AI provider is temporarily rate-limited. Please wait a moment and try again.",
                retryable=True,
                status_code=status,
            )
        raise LLMError(
            f"LLM provider error (HTTP {status}): {detail}",
            user_message="The AI provider returned an unexpected error. Please try again later.",
            retryable=status >= 500,
            status_code=status,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _serialize_message(message: LLMMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": message.role,
        "content": message.content,
    }
    if message.name:
        payload["name"] = message.name
    if message.tool_call_id:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in message.tool_calls
        ]
    return payload


def _extract_message_parts(data: Any) -> tuple[str, tuple[ToolCall, ...]]:
    if not isinstance(data, dict):
        raise LLMError("Unexpected LLM response payload format.")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response contained no choices.")

    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise LLMError("LLM response choice did not include a message.")

    tool_calls = _parse_tool_calls(message.get("tool_calls"))
    raw_content = message.get("content")
    text = _normalize_content(raw_content)

    if not text and not tool_calls:
        raise LLMError("LLM returned an empty message.")
    return text, tool_calls


def _normalize_content(raw_content: Any) -> str:
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts = [
            part.get("text", "")
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


def _parse_tool_calls(raw_calls: Any) -> tuple[ToolCall, ...]:
    if not isinstance(raw_calls, list):
        return ()
    parsed: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        func = item.get("function")
        if not isinstance(func, dict):
            continue
        name = str(func.get("name") or "").strip()
        if not name:
            continue
        call_id = str(item.get("id") or f"call_{idx}")
        args_raw = func.get("arguments", "{}")
        arguments = _parse_arguments(args_raw)
        parsed.append(ToolCall(id=call_id, name=name, arguments=arguments))
    return tuple(parsed)


def _parse_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, dict):
                return loaded
        except ValueError:
            logger.warning("Failed to parse tool call JSON arguments; using empty dict.")
    return {}


def _safe_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            msg = payload["error"].get("message")
            if isinstance(msg, str):
                return msg[:300]
    except ValueError:
        pass
    return response.text[:200] if response.text else "no details"
