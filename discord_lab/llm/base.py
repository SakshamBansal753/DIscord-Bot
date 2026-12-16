"""Abstract LLM provider contracts, tool-call types, and shared errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A structured tool/function call requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """A single chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned by an LLM provider."""

    content: str
    model: str
    provider_name: str = "primary"
    tool_calls: tuple[ToolCall, ...] = ()
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMError(RuntimeError):
    """Raised when an LLM request fails, carrying a safe user-facing message."""

    def __init__(
        self,
        message: str,
        user_message: str | None = None,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.user_message = (
            user_message
            or "Sorry, I couldn't reach the AI model right now. Please try again shortly."
        )


class LLMProvider(ABC):
    """Interface implemented by all LLM backends."""

    provider_name: str = "llm"

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Generate a completion (or tool calls) for the given messages."""

    async def close(self) -> None:
        """Release underlying network or client resources."""
        return None
