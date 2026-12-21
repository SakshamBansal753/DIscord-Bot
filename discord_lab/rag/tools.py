"""Orchestrator tool wrappers for live web search and webpage RAG retrieval."""

from __future__ import annotations

from typing import Any

from discord_lab.orchestrator.tools import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from discord_lab.rag.retriever import RAGError, WebRAGRetriever


def register_rag_tools(registry: ToolRegistry, retriever: WebRAGRetriever) -> None:
    """Register live web search and webpage RAG tools into ToolRegistry."""

    async def _web_search(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        topic = str(args.get("topic") or "general").strip().lower()
        deep_fetch = bool(args.get("deep_fetch", True))
        max_results = int(args.get("max_results") or 5)

        try:
            data = await retriever.search_and_retrieve(
                query,
                max_results=max_results,
                topic=topic,
                fetch_top_pages=2 if deep_fetch else 0,
            )
        except RAGError as exc:
            return ToolResult(tool_name="rag_web_search", success=False, error=str(exc))

        return ToolResult(tool_name="rag_web_search", success=True, data=data)

    async def _read_webpage(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        url = str(args.get("url") or "").strip()
        query = str(args.get("query") or "").strip() or "summary key details"
        top_k = int(args.get("top_k") or 3)

        try:
            passages = await retriever.retrieve_from_url(url, query, top_k=top_k)
        except RAGError as exc:
            return ToolResult(tool_name="rag_read_webpage", success=False, error=str(exc))

        return ToolResult(
            tool_name="rag_read_webpage",
            success=True,
            data={
                "url": url,
                "count": len(passages),
                "passages": [p.to_dict() for p in passages],
            },
        )

    registry.register(
        ToolDefinition(
            name="rag_web_search",
            description=(
                "Search Google/web and news sites for current, up-to-date information "
                "(recent game updates/patches/builds/releases, company news, Discord updates) "
                "and retrieve ranked passages from top result pages."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Specific web search query"},
                    "topic": {"type": "string", "enum": ["general", "news"]},
                    "deep_fetch": {
                        "type": "boolean",
                        "description": "If true (default), fetch and extract top passages from top 2 sites",
                    },
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_web_search,
            category="rag",
        )
    )
    registry.register(
        ToolDefinition(
            name="rag_read_webpage",
            description=(
                "Fetch a specific public webpage URL and retrieve the top passages matching a query."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public http(s) URL to read"},
                    "query": {"type": "string", "description": "What information to look for on the page"},
                    "top_k": {"type": "integer"},
                },
                "required": ["url", "query"],
            },
            handler=_read_webpage,
            category="rag",
        )
    )
