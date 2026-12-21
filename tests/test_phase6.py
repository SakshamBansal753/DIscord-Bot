"""Unit tests for Discord Lab Phase 6 (Finance module, WatchlistStore, and /stock cog)."""

from __future__ import annotations

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from discord_lab.cogs.stock import StockCog
from discord_lab.modules.finance import (
    FinanceDataClient,
    FinanceInputError,
    WatchlistStore,
    calculate_stock_metric,
    register_finance_tools,
    validate_symbol,
)
from discord_lab.orchestrator import ToolContext, ToolRegistry

HAS_PANDAS = importlib.util.find_spec("pandas") is not None


class TestStockCalculatorAndValidation(unittest.TestCase):
    """Tests deterministic stock math and ticker validation."""

    def test_validate_symbol(self) -> None:
        self.assertEqual(validate_symbol(" aapl "), "AAPL")
        self.assertEqual(validate_symbol("reliance.ns"), "RELIANCE.NS")
        self.assertEqual(validate_symbol("^gspc"), "^GSPC")
        for bad in ("", "AAPL; DROP TABLE", "TOO_LONG_SYMBOL_NAME_123"):
            with self.assertRaises(FinanceInputError):
                validate_symbol(bad)

    def test_stock_calculations(self) -> None:
        ret = calculate_stock_metric("return", buy_price=100.0, sell_price=125.0, shares=10)
        self.assertAlmostEqual(ret["return_pct"], 25.0)
        self.assertAlmostEqual(ret["profit_loss"], 250.0)

        cagr = calculate_stock_metric("cagr", buy_price=100.0, sell_price=400.0, years=2.0)
        self.assertAlmostEqual(cagr["cagr_pct"], 100.0)

        div = calculate_stock_metric("dividend_yield", buy_price=50.0, annual_dividend=2.0, shares=100)
        self.assertAlmostEqual(div["dividend_yield_pct"], 4.0)
        self.assertAlmostEqual(div["estimated_annual_income"], 200.0)

        pe = calculate_stock_metric("pe_ratio", buy_price=150.0, eps=6.0)
        self.assertAlmostEqual(pe["pe_ratio"], 25.0)

        pos = calculate_stock_metric(
            "position_size",
            account_size=10000.0,
            risk_percent=1.0,
            buy_price=50.0,
            stop_loss_price=45.0,
        )
        self.assertEqual(pos["recommended_max_shares"], 20)
        self.assertAlmostEqual(pos["max_risk_amount"], 100.0)


class TestWatchlistStoreIsolation(unittest.IsolatedAsyncioTestCase):
    """Tests server-isolated WatchlistStore operations."""

    async def test_server_isolation_and_crud(self) -> None:
        store = WatchlistStore(":memory:")
        try:
            ok, _ = await store.add_symbol(100, 1, "AAPL")
            self.assertTrue(ok)
            dup, _ = await store.add_symbol(100, 1, "aapl")
            self.assertFalse(dup)

            await store.add_symbol(200, 1, "MSFT")
            self.assertEqual(await store.list_symbols(100, 1), ["AAPL"])
            self.assertEqual(await store.list_symbols(200, 1), ["MSFT"])

            removed, _ = await store.remove_symbol(100, 1, "AAPL")
            self.assertTrue(removed)
            self.assertEqual(await store.list_symbols(100, 1), [])
            self.assertEqual(await store.list_symbols(200, 1), ["MSFT"])

            cleared = await store.clear(200, 1)
            self.assertEqual(cleared, 1)
            self.assertEqual(await store.list_symbols(200, 1), [])
        finally:
            await store.close()


@unittest.skipUnless(HAS_PANDAS, "pandas/yfinance not installed yet")
class TestFinanceDataClientAndCog(unittest.IsolatedAsyncioTestCase):
    """Tests FinanceDataClient, finance tools, and /stock cog with mocked yfinance Ticker."""

    def _make_fake_ticker(self, symbol: str):
        import pandas as pd

        dates = pd.date_range("2025-01-01", periods=60, freq="B")
        closes = [100.0 + i * 0.5 for i in range(60)]
        hist_df = pd.DataFrame(
            {
                "Open": closes,
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [1_000_000] * 60,
            },
            index=dates,
        )

        class _FakeTicker:
            info = {
                "shortName": "Apple Inc.",
                "currency": "USD",
                "currentPrice": 210.50,
                "previousClose": 208.00,
                "dayHigh": 212.00,
                "dayLow": 207.50,
                "volume": 45_000_000,
                "marketCap": 3_200_000_000_000,
                "exchange": "NMS",
                "marketState": "REGULAR",
                "regularMarketTime": 1766340000,
                "sector": "Technology",
                "industry": "Consumer Electronics",
                "longBusinessSummary": "Designs consumer electronics and software.",
                "trailingPE": 31.2,
                "forwardPE": 28.1,
                "profitMargins": 0.26,
                "returnOnEquity": 1.45,
            }
            fast_info = {"last_price": 210.50}
            news = [
                {
                    "content": {
                        "title": "Apple releases quarterly update",
                        "pubDate": "2026-12-20T14:30:00Z",
                        "provider": {"displayName": "MarketWire"},
                        "canonicalUrl": {"url": "https://example.com/news/1"},
                        "summary": "Quarterly results overview.",
                    }
                }
            ]

            def history(self, period="1y"):
                return hist_df

        return _FakeTicker()

    async def test_client_quote_fundamentals_history_chart_news(self) -> None:
        client = FinanceDataClient(ticker_factory=self._make_fake_ticker)

        quote = await client.get_quote("aapl")
        self.assertEqual(quote.symbol, "AAPL")
        self.assertAlmostEqual(quote.price or 0.0, 210.50)
        self.assertEqual(quote.market_state, "REGULAR")
        self.assertIn("Market OPEN", quote.data_freshness)

        funds = await client.get_fundamentals("AAPL")
        self.assertEqual(funds.sector, "Technology")
        self.assertAlmostEqual(funds.pe_trailing or 0.0, 31.2)

        hist = await client.get_historical_analysis("AAPL", period="3mo")
        self.assertEqual(hist.data_points, 60)
        self.assertGreater(hist.total_return_pct, 0.0)
        self.assertLessEqual(hist.max_drawdown_pct, 0.0)

        chart = await client.get_price_chart_png("AAPL", period="3mo")
        self.assertTrue(chart.png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        news = await client.get_news("AAPL", limit=3)
        self.assertEqual(len(news), 1)
        self.assertEqual(news[0].publisher, "MarketWire")

    async def test_finance_tools_and_stock_cog(self) -> None:
        client = FinanceDataClient(ticker_factory=self._make_fake_ticker)
        wl = WatchlistStore(":memory:")
        registry = ToolRegistry()
        register_finance_tools(registry, client, wl)
        ctx = ToolContext(guild_id=42, channel_id=9, user_id=7, username="Investor")

        try:
            q_res = await registry.execute("finance_get_quote", {"symbol": "AAPL"}, ctx)
            self.assertTrue(q_res.success)
            self.assertEqual(q_res.data["symbol"], "AAPL")

            w_res = await registry.execute("finance_watchlist", {"action": "add", "symbol": "AAPL"}, ctx)
            self.assertTrue(w_res.success)
            self.assertTrue(w_res.data["changed"])

            mock_bot = SimpleNamespace(
                finance_client=client,
                watchlist_store=wl,
                orchestrator=MagicMock(),
            )
            cog = StockCog(mock_bot)  # type: ignore[arg-type]

            interaction = MagicMock()
            interaction.guild_id = 42
            interaction.user.id = 7
            interaction.response.defer = AsyncMock()
            interaction.response.send_message = AsyncMock()
            interaction.followup.send = AsyncMock()

            await cog.price.callback(cog, interaction, symbol="AAPL", private=False)
            embed = interaction.followup.send.call_args.kwargs["embed"]
            self.assertIn("AAPL", embed.title)

            await cog.calc.callback(
                cog,
                interaction,
                operation="return",
                buy_price=100.0,
                sell_price=120.0,
                shares=5.0,
                private=True,
            )
            interaction.response.send_message.assert_awaited_once()
        finally:
            await wl.close()


if __name__ == "__main__":
    unittest.main()
