"""AI orchestrator, scope guard, and tool routing (Phases 2-3)."""

from discord_lab.orchestrator.builtin_tools import register_builtin_tools
from discord_lab.orchestrator.orchestrator import AIOrchestrator, OrchestratorResult
from discord_lab.orchestrator.scope import (
    SCOPE_REFUSAL_MESSAGE,
    ScopeDecision,
    check_prompt_scope,
    infer_tool_categories,
)
from discord_lab.orchestrator.tools import (
    ToolContext,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
)

__all__ = [
    "AIOrchestrator",
    "OrchestratorResult",
    "SCOPE_REFUSAL_MESSAGE",
    "ScopeDecision",
    "ToolContext",
    "ToolDefinition",
    "ToolRegistry",
    "ToolResult",
    "check_prompt_scope",
    "infer_tool_categories",
    "register_builtin_tools",
]
