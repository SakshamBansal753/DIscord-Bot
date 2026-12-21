"""Orchestrator tool wrappers around GamingAPIClient."""

from __future__ import annotations

from typing import Any

from discord_lab.modules.gaming.client import GamingAPIClient
from discord_lab.orchestrator.tools import ToolContext, ToolDefinition, ToolRegistry, ToolResult


def register_gaming_tools(registry: ToolRegistry, client: GamingAPIClient) -> None:
    """Register live gaming search, deals, and lookup tools into ToolRegistry."""

    async def _search_catalog(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        genre = str(args.get("genre") or "").strip() or None
        platform = str(args.get("platform") or "").strip() or None
        free_only = bool(args.get("free_only", False))
        limit = int(args.get("limit") or 5)

        if free_only or (not query and genre):
            games = await client.search_freetogame(genre=genre, platform=platform, limit=limit)
        else:
            games = await client.search_steam_games(query or (genre or "popular"), limit=limit)

        return ToolResult(
            tool_name="gaming_search_catalog",
            success=True,
            data={
                "count": len(games),
                "games": [g.to_dict() for g in games],
            },
        )

    async def _budget_deals(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            max_price = float(args.get("max_price_usd", 15.0))
        except (TypeError, ValueError):
            return ToolResult(
                tool_name="gaming_budget_deals",
                success=False,
                error="max_price_usd must be a valid number.",
            )
        title = str(args.get("title") or "").strip() or None
        limit = int(args.get("limit") or 6)
        deals = await client.search_budget_deals(
            max_price_usd=max_price,
            title=title,
            limit=limit,
        )
        return ToolResult(
            tool_name="gaming_budget_deals",
            success=True,
            data={
                "max_price_usd": max_price,
                "count": len(deals),
                "deals": [d.to_dict() for d in deals],
            },
        )

    async def _lookup_details(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_titles = args.get("titles")
        if not isinstance(raw_titles, list) or not raw_titles:
            return ToolResult(
                tool_name="gaming_lookup_details",
                success=False,
                error="Provide a non-empty list of game titles in 'titles'.",
            )
        found: list[dict[str, Any]] = []
        not_found: list[str] = []
        for raw in raw_titles[:4]:
            title = str(raw).strip()
            if not title:
                continue
            game = await client.lookup_game(title)
            if game is not None:
                found.append(game.to_dict())
            else:
                not_found.append(title)
        return ToolResult(
            tool_name="gaming_lookup_details",
            success=True,
            data={"found": found, "not_found": not_found},
        )

    registry.register(
        ToolDefinition(
            name="gaming_search_catalog",
            description=(
                "Search live Steam or FreeToGame catalogs for games by keyword, genre, "
                "platform, or free-to-play filter, returning current prices and PC requirements."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Game title or keyword search"},
                    "genre": {"type": "string", "description": "Genre like shooter, rpg, strategy, mmorpg"},
                    "platform": {"type": "string", "description": "pc, browser, or all"},
                    "free_only": {"type": "boolean", "description": "If true, search FreeToGame catalog"},
                    "limit": {"type": "integer"},
                },
            },
            handler=_search_catalog,
            category="gaming",
        )
    )
    registry.register(
        ToolDefinition(
            name="gaming_budget_deals",
            description="Find live discounted PC game deals under a USD budget cap via CheapShark.",
            parameters={
                "type": "object",
                "properties": {
                    "max_price_usd": {"type": "number", "description": "Maximum USD price (e.g. 15)"},
                    "title": {"type": "string", "description": "Optional title filter"},
                    "limit": {"type": "integer"},
                },
                "required": ["max_price_usd"],
            },
            handler=_budget_deals,
            category="gaming",
        )
    )
    registry.register(
        ToolDefinition(
            name="gaming_lookup_details",
            description=(
                "Look up live Steam Store details (price, genres, platforms, Metacritic score, "
                "and minimum PC hardware requirements) for up to 4 game titles for comparisons or specs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "titles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 1 to 4 game titles",
                    },
                },
                "required": ["titles"],
            },
            handler=_lookup_details,
            category="gaming",
        )
    )
