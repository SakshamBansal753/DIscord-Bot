"""Orchestrator tool wrappers around FinanceDataClient, calculator, and WatchlistStore."""

from __future__ import annotations

from typing import Any

from discord_lab.modules.finance.calculator import FinanceInputError, calculate_stock_metric
from discord_lab.modules.finance.client import FinanceDataClient, validate_symbol
from discord_lab.modules.finance.watchlist import WatchlistStore
from discord_lab.orchestrator.tools import ToolContext, ToolDefinition, ToolRegistry, ToolResult


def register_finance_tools(
    registry: ToolRegistry,
    client: FinanceDataClient,
    watchlist_store: WatchlistStore,
) -> None:
    """Register live financial research, calculation, and watchlist tools."""

    async def _get_quote(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            quote = await client.get_quote(str(args.get("symbol", "")))
        except FinanceInputError as exc:
            return ToolResult(tool_name="finance_get_quote", success=False, error=str(exc))
        return ToolResult(tool_name="finance_get_quote", success=True, data=quote.to_dict())

    async def _get_fundamentals(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            fundamentals = await client.get_fundamentals(str(args.get("symbol", "")))
        except FinanceInputError as exc:
            return ToolResult(tool_name="finance_get_fundamentals", success=False, error=str(exc))
        return ToolResult(
            tool_name="finance_get_fundamentals",
            success=True,
            data=fundamentals.to_dict(),
        )

    async def _historical_analysis(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        symbol = str(args.get("symbol", ""))
        period = str(args.get("period") or "1y")
        try:
            analysis = await client.get_historical_analysis(symbol, period=period)
        except FinanceInputError as exc:
            return ToolResult(tool_name="finance_historical_analysis", success=False, error=str(exc))
        return ToolResult(
            tool_name="finance_historical_analysis",
            success=True,
            data=analysis.to_dict(),
        )

    async def _get_news(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        symbol = str(args.get("symbol", ""))
        limit = int(args.get("limit") or 5)
        try:
            items = await client.get_news(symbol, limit=limit)
        except FinanceInputError as exc:
            return ToolResult(tool_name="finance_get_news", success=False, error=str(exc))
        return ToolResult(
            tool_name="finance_get_news",
            success=True,
            data={"symbol": symbol.upper(), "count": len(items), "news": [i.to_dict() for i in items]},
        )

    async def _calculate(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        def _opt_float(key: str) -> float | None:
            val = args.get(key)
            return float(val) if val is not None else None

        try:
            result = calculate_stock_metric(
                str(args.get("operation", "")),
                buy_price=_opt_float("buy_price"),
                sell_price=_opt_float("sell_price"),
                shares=_opt_float("shares"),
                years=_opt_float("years"),
                annual_dividend=_opt_float("annual_dividend"),
                eps=_opt_float("eps"),
                account_size=_opt_float("account_size"),
                risk_percent=_opt_float("risk_percent"),
                stop_loss_price=_opt_float("stop_loss_price"),
            )
        except (FinanceInputError, TypeError, ValueError) as exc:
            return ToolResult(tool_name="finance_calculate", success=False, error=str(exc))
        return ToolResult(tool_name="finance_calculate", success=True, data=result)

    async def _watchlist(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        action = str(args.get("action") or "list").strip().lower()
        symbol_raw = str(args.get("symbol") or "").strip()

        if action == "list":
            symbols = await watchlist_store.list_symbols(ctx.guild_id, ctx.user_id)
            return ToolResult(
                tool_name="finance_watchlist",
                success=True,
                data={"action": "list", "symbols": symbols},
            )
        if action in {"add", "remove"}:
            try:
                sym = validate_symbol(symbol_raw)
            except FinanceInputError as exc:
                return ToolResult(tool_name="finance_watchlist", success=False, error=str(exc))
            if action == "add":
                ok, msg = await watchlist_store.add_symbol(ctx.guild_id, ctx.user_id, sym)
            else:
                ok, msg = await watchlist_store.remove_symbol(ctx.guild_id, ctx.user_id, sym)
            return ToolResult(
                tool_name="finance_watchlist",
                success=True,
                data={"action": action, "changed": ok, "message": msg, "symbol": sym},
            )
        return ToolResult(
            tool_name="finance_watchlist",
            success=False,
            error="Unknown watchlist action. Choose list, add, or remove.",
        )

    registry.register(
        ToolDefinition(
            name="finance_get_quote",
            description="Fetch live/latest stock quote, price change, volume, market cap, market status, and timestamp.",
            parameters={
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "Ticker e.g. AAPL, MSFT, RELIANCE.NS"}},
                "required": ["symbol"],
            },
            handler=_get_quote,
            category="finance",
        )
    )
    registry.register(
        ToolDefinition(
            name="finance_get_fundamentals",
            description="Fetch company profile, sector, P/E, PEG, P/B, P/S, margins, ROE, debt-to-equity, cash flow, and 52-week range.",
            parameters={
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
            handler=_get_fundamentals,
            category="finance",
        )
    )
    registry.register(
        ToolDefinition(
            name="finance_historical_analysis",
            description="Compute deterministic historical return, CAGR, annualized volatility, and max drawdown for a stock.",
            parameters={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "period": {"type": "string", "enum": ["1mo", "3mo", "6mo", "1y", "2y", "5y"]},
                },
                "required": ["symbol"],
            },
            handler=_historical_analysis,
            category="finance",
        )
    )
    registry.register(
        ToolDefinition(
            name="finance_get_news",
            description="Fetch recent published company news headlines, publishers, and timestamps.",
            parameters={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["symbol"],
            },
            handler=_get_news,
            category="finance",
        )
    )
    registry.register(
        ToolDefinition(
            name="finance_calculate",
            description="Run deterministic stock calculations: return, cagr, dividend_yield, pe_ratio, or position_size.",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["return", "cagr", "dividend_yield", "pe_ratio", "position_size"]},
                    "buy_price": {"type": "number"},
                    "sell_price": {"type": "number"},
                    "shares": {"type": "number"},
                    "years": {"type": "number"},
                    "annual_dividend": {"type": "number"},
                    "eps": {"type": "number"},
                    "account_size": {"type": "number"},
                    "risk_percent": {"type": "number"},
                    "stop_loss_price": {"type": "number"},
                },
                "required": ["operation"],
            },
            handler=_calculate,
            category="finance",
        )
    )
    registry.register(
        ToolDefinition(
            name="finance_watchlist",
            description="View, add, or remove a ticker from the user's server-isolated stock watchlist.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "add", "remove"]},
                    "symbol": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=_watchlist,
            category="finance",
        )
    )
