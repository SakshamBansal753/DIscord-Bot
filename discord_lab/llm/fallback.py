"""Multi-provider LLM fallback chain."""

from __future__ import annotations

import logging
from typing import Any, Sequence

from discord_lab.llm.base import LLMError, LLMMessage, LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class FallbackLLMProvider(LLMProvider):
    """Tries configured LLM providers in order on retryable failures."""

    def __init__(self, providers: Sequence[LLMProvider]) -> None:
        if not providers:
            raise ValueError("FallbackLLMProvider requires at least one provider.")
        self._providers = list(providers)
        self.provider_name = self._providers[0].provider_name

    @property
    def providers(self) -> tuple[LLMProvider, ...]:
        """Return configured providers in priority order."""
        return tuple(self._providers)

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        last_error: LLMError | None = None
        total = len(self._providers)

        for idx, provider in enumerate(self._providers):
            try:
                return await provider.generate(
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except LLMError as exc:
                last_error = exc
                has_next = idx < total - 1
                if not exc.retryable or not has_next:
                    raise
                next_provider = self._providers[idx + 1]
                logger.warning(
                    "Provider '%s' failed (%s); falling back to '%s'.",
                    provider.provider_name,
                    exc,
                    next_provider.provider_name,
                )

        if last_error is not None:
            raise last_error
        raise LLMError("No LLM providers succeeded.")

    async def close(self) -> None:
        for provider in self._providers:
            await provider.close()
