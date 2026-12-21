"""Unit tests for Discord Lab Phase 5 (Gaming Assistant module & /game cog)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, MagicMock

import httpx

from discord_lab.cogs.game import GameCog
from discord_lab.modules.gaming import GamingAPIClient, GameSummary, register_gaming_tools
from discord_lab.orchestrator import OrchestratorResult, ToolContext, ToolRegistry


class TestGamingAPIClient(unittest.IsolatedAsyncioTestCase):
    """Tests GamingAPIClient parsing and error handling using MockTransport."""

    async def test_steam_search_and_app_details(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "storesearch" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "id": 1245620,
                                "name": "ELDEN RING",
                                "platforms": {"windows": True, "mac": False, "linux": False},
                                "price": {"final": 5999, "discount_percent": 0},
                                "metascore": "94",
                            }
                        ]
                    },
                )
            if "appdetails" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "1245620": {
                            "success": True,
                            "data": {
                                "name": "ELDEN RING",
                                "is_free": False,
                                "platforms": {"windows": True, "mac": False, "linux": False},
                                "genres": [{"description": "Action"}, {"description": "RPG"}],
                                "price_overview": {
                                    "final_formatted": "$59.99",
                                    "discount_percent": 0,
                                },
                                "pc_requirements": {
                                    "minimum": "<strong>Minimum:</strong> OS: Windows 10, RAM: 12 GB"
                                },
                                "metacritic": {"score": 94},
                                "release_date": {"date": "25 Feb, 2022"},
                                "short_description": "<p>Action RPG adventure.</p>",
                            },
                        }
                    },
                )
            return httpx.Response(404)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api = GamingAPIClient(client=client)
        try:
            games = await api.search_steam_games("Elden Ring", limit=1)
            self.assertEqual(len(games), 1)
            g = games[0]
            self.assertEqual(g.title, "ELDEN RING")
            self.assertEqual(g.price_display, "$59.99")
            self.assertEqual(g.genres, ("Action", "RPG"))
            self.assertIn("RAM: 12 GB", g.pc_min_requirements)
            self.assertEqual(g.metacritic_score, 94)
        finally:
            await client.aclose()

    async def test_freetogame_and_cheapshark_deals(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "freetogame.com" in url:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "title": "Warframe",
                            "platform": "PC (Windows)",
                            "genre": "Shooter",
                            "release_date": "2013-03-25",
                            "short_description": "Co-op sci-fi action shooter.",
                            "game_url": "https://www.freetogame.com/open/warframe",
                        }
                    ],
                )
            if "cheapshark.com" in url:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "title": "Hollow Knight",
                            "salePrice": "7.49",
                            "normalPrice": "14.99",
                            "savings": "50.0",
                            "metacriticScore": "87",
                            "dealID": "abc123",
                        }
                    ],
                )
            return httpx.Response(500)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api = GamingAPIClient(client=client)
        try:
            free_games = await api.search_freetogame(genre="shooter", platform="pc", limit=2)
            self.assertEqual(len(free_games), 1)
            self.assertEqual(free_games[0].title, "Warframe")
            self.assertEqual(free_games[0].price_display, "Free to Play")

            deals = await api.search_budget_deals(max_price_usd=10.0, limit=2)
            self.assertEqual(len(deals), 1)
            self.assertEqual(deals[0].title, "Hollow Knight")
            self.assertEqual(deals[0].discount_percent, 50)
            self.assertIn("$7.49", deals[0].price_display)
        finally:
            await client.aclose()

    async def test_api_failure_returns_empty_list_safely(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api = GamingAPIClient(client=client)
        try:
            self.assertEqual(await api.search_budget_deals(max_price_usd=10.0), [])
            self.assertEqual(await api.search_freetogame(), [])
        finally:
            await client.aclose()


class TestGamingToolsAndCog(unittest.IsolatedAsyncioTestCase):
    """Tests gaming orchestrator tools and /game cog handlers."""

    async def test_gaming_tools_register_and_execute(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "cheapshark" in str(request.url):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "title": "Hades",
                            "salePrice": "9.99",
                            "normalPrice": "24.99",
                            "savings": "60.0",
                            "metacriticScore": "93",
                            "dealID": "hades1",
                        }
                    ],
                )
            return httpx.Response(200, json={"items": []})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        api = GamingAPIClient(client=client)
        registry = ToolRegistry()
        register_gaming_tools(registry, api)
        ctx = ToolContext(guild_id=1, channel_id=2, user_id=3, username="Gamer")

        try:
            res = await registry.execute("gaming_budget_deals", {"max_price_usd": 12}, ctx)
            self.assertTrue(res.success)
            self.assertEqual(res.data["count"], 1)
            self.assertEqual(res.data["deals"][0]["title"], "Hades")
        finally:
            await client.aclose()

    async def test_game_deals_and_recommend_commands(self) -> None:
        mock_bot = MagicMock()
        mock_bot.gaming_client.search_budget_deals = AsyncMock(
            return_value=[
                GameSummary(
                    title="Celeste",
                    source="CheapShark Deals",
                    platforms=("PC",),
                    genres=(),
                    price_display="$4.99 (was $19.99)",
                    discount_percent=75,
                    metacritic_score=92,
                    url="https://www.cheapshark.com/redirect?dealID=celeste",
                )
            ]
        )
        mock_bot.orchestrator.run = AsyncMock(
            return_value=OrchestratorResult(
                content="Try **Hades** for fast-paced roguelike action under $15.",
                model="test-model",
                provider_name="groq",
                tools_used=("gaming_budget_deals",),
                rounds=2,
            )
        )
        cog = GameCog(mock_bot)

        interaction = MagicMock()
        interaction.guild_id = 10
        interaction.channel_id = 20
        interaction.user.id = 30
        interaction.user.__str__ = lambda self: "Player#1"
        interaction.response.defer = AsyncMock()
        interaction.followup.send = AsyncMock()

        await cog.deals.callback(cog, interaction, max_price_usd=10.0, query=None, private=False)
        interaction.followup.send.assert_awaited_once()
        sent_embed = interaction.followup.send.call_args.kwargs["embed"]
        self.assertIn("Live PC Game Deals", sent_embed.title)
        self.assertEqual(sent_embed.fields[0].name, "Celeste")

        interaction.followup.send.reset_mock()
        await cog.recommend.callback(
            cog,
            interaction,
            preferences="roguelike action",
            budget_usd=15.0,
            platform="PC",
            hardware="8GB RAM",
            private=True,
        )
        interaction.followup.send.assert_awaited_once()
        sent_text = interaction.followup.send.call_args.args[0]
        self.assertIn("Hades", sent_text)
        self.assertIn("gaming_budget_deals", sent_text)


if __name__ == "__main__":
    unittest.main()
