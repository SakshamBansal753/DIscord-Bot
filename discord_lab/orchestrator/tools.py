"""Tool registry, contracts, and safe execution wrappers."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Execution context scoped to a single Discord interaction."""

    guild_id: int | None
    channel_id: int | None
    user_id: int
    username: str
    permissions: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured result returned by a tool handler."""

    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None

    def to_json(self) -> str:
        """Serialize the tool result safely for an LLM tool-response message."""
        payload = (
            {"ok": True, "tool": self.tool_name, "result": self.data}
            if self.success
            else {
                "ok": False,
                "tool": self.tool_name,
                "error": self.error or "Tool execution failed.",
            }
        )
        return json.dumps(payload, default=str, ensure_ascii=False)


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Metadata and handler for a tool callable by the AI orchestrator."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    required_permission: str | None = None
    category: str = "general"

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry for tools available to the AI orchestrator."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition after validating its name and schema."""
        if not _TOOL_NAME_RE.match(tool.name):
            raise ValueError(
                f"Invalid tool name {tool.name!r}: must match ^[a-zA-Z0-9_-]{{1,64}}$."
            )
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a tool definition by name."""
        return self._tools.get(name)

    def list_tools(self) -> tuple[ToolDefinition, ...]:
        """Return all registered tool definitions."""
        return tuple(self._tools.values())

    def openai_schemas(
        self,
        context: ToolContext | None = None,
        *,
        categories: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas permitted for the given context and categories."""
        allowed_cats = {c.lower() for c in categories} if categories is not None else None
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if allowed_cats is not None and tool.category.lower() not in allowed_cats:
                continue
            if (
                tool.required_permission
                and context is not None
                and tool.required_permission not in context.permissions
            ):
                continue
            schemas.append(tool.to_openai_schema())
        return schemas

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """Execute a registered tool with permission checks and error containment."""
        tool = self._tools.get(name)
        if tool is None:
            logger.warning("Blocked call to unknown tool=%s", name)
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Unknown tool '{name}'.",
            )

        if (
            tool.required_permission
            and tool.required_permission not in context.permissions
        ):
            logger.warning(
                "Permission denied for tool=%s user_id=%s guild_id=%s",
                name,
                context.user_id,
                context.guild_id,
            )
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Permission '{tool.required_permission}' is required to use '{name}'.",
            )

        if not isinstance(arguments, dict):
            return ToolResult(
                tool_name=name,
                success=False,
                error="Tool arguments must be a JSON object.",
            )

        try:
            return await tool.handler(arguments, context)
        except Exception:
            logger.exception("Unhandled exception inside tool=%s", name)
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' encountered an internal error.",
            )
