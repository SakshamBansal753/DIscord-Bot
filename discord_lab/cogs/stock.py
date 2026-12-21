"""Dedicated /stock slash-command group for stock & financial research."""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING, Literal

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab.llm.base import LLMError
from discord_lab.modules.finance import (
    FinanceInputError,
    StockQuote,
    calculate_stock_metric,
    validate_symbol,
)
from discord_lab.orchestrator import ToolContext
from discord_lab.utils.text import split_discord_message

if TYPE_CHECKING:
    from discord_lab.bot import DiscordLabBot

logger = logging.getLogger(__name__)

_DISCLAIMER = "Informational research only — not personalized financial advice. Market data may be delayed."


def _fmt_num(val: float | None, prefix: str = "", suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if abs(val) >= 1_000_000_000_000:
        return f"{prefix}{val / 1e12:.2f}T{suffix}"
    if abs(val) >= 1_000_000_000:
        return f"{prefix}{val / 1e9:.2f}B{suffix}"
    if abs(val) >= 1_000_000:
        return f"{prefix}{val / 1e6:.2f}M{suffix}"
    return f"{prefix}{val:,.2f}{suffix}"


def _build_quote_embed(quote: StockQuote) -> discord.Embed:
    color = discord.Color.green() if (quote.change or 0) >= 0 else discord.Color.red()
    embed = discord.Embed(
        title=f"{quote.company_name} ({quote.symbol})",
        description=f"**Freshness:** {quote.data_freshness}",
        color=color,
    )
    price_str = f"{quote.price:,.2f} {quote.currency}" if quote.price is not None else "N/A"
    if quote.change is not None and quote.change_percent is not None:
        sign = "+" if quote.change >= 0 else ""
        change_str = f"{sign}{quote.change:,.2f} ({sign}{quote.change_percent:.2f}%)"
    else:
        change_str = "N/A"

    embed.add_field(name="Price", value=f"**{price_str}**", inline=True)
    embed.add_field(name="Change", value=change_str, inline=True)
    embed.add_field(name="Market Status", value=f"{quote.market_state} ({quote.exchange})", inline=True)

    if quote.day_low is not None and quote.day_high is not None:
        embed.add_field(
            name="Day Range",
            value=f"{quote.day_low:,.2f} - {quote.day_high:,.2f} {quote.currency}",
            inline=True,
        )
    embed.add_field(
        name="Volume",
        value=f"{quote.volume:,}" if quote.volume is not None else "N/A",
        inline=True,
    )
    embed.add_field(name="Market Cap", value=_fmt_num(quote.market_cap), inline=True)
    embed.set_footer(text=f"Source: {quote.source} | Retrieved: {quote.retrieved_at_utc} | {_DISCLAIMER}")
    return embed


class StockCog(
    commands.GroupCog,
    name="stock",
    description="Stock prices, company research, ratios, history, news, watchlists & stock math.",
):
    """Handles /stock slash subcommands."""

    def __init__(self, bot: DiscordLabBot) -> None:
        self.bot = bot
        super().__init__()

    @app_commands.command(name="price", description="Look up live/latest stock quote with timestamp and market status.")
    @app_commands.describe(symbol="Ticker symbol (e.g. AAPL, MSFT, RELIANCE.NS, ^GSPC)", private="Hide response")
    async def price(
        self,
        interaction: discord.Interaction,
        symbol: str,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            quote = await self.bot.finance_client.get_quote(symbol)
        except FinanceInputError as exc:
            await interaction.followup.send(f"Stock lookup error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(embed=_build_quote_embed(quote), ephemeral=private)

    @app_commands.command(name="research", description="Run structured company research, ratios, bull/bear thesis & risk analysis.")
    @app_commands.describe(symbol="Ticker symbol (e.g. AAPL, NVDA, TSLA)", private="Hide response")
    async def research(
        self,
        interaction: discord.Interaction,
        symbol: str,
        private: bool = False,
    ) -> None:
        try:
            sym = validate_symbol(symbol)
        except FinanceInputError as exc:
            await interaction.response.send_message(f"Stock input error: {exc}", ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)
        prompt = (
            f"Perform structured financial research on ticker '{sym}'.\n"
            f"1. Call finance_get_quote, finance_get_fundamentals, finance_historical_analysis (period='1y'), "
            f"and finance_get_news (limit=4) for '{sym}'.\n"
            "2. Organize your answer clearly into:\n"
            "   - **Market Snapshot (Facts + Timestamp & Market Status)**\n"
            "   - **Company Overview & Key Financial Ratios** (explain what P/E, margins, ROE, debt-to-equity suggest)\n"
            "   - **1-Year Historical Performance & Volatility**\n"
            "   - **Recent News Highlights**\n"
            "   - **Bullish Arguments vs. Bearish Arguments (Analysis)**\n"
            "   - **Key Risks & Uncertainties (Speculation / Unknowns)**\n"
            "3. Never fabricate missing numbers, never guarantee returns, and end with a brief non-advice disclaimer."
        )
        await self._run_orchestrated_reply(interaction, prompt, private=private)

    @app_commands.command(name="compare", description="Compare two companies across price, valuation ratios, and historical risk/return.")
    @app_commands.describe(symbol_a="First ticker", symbol_b="Second ticker", private="Hide response")
    async def compare(
        self,
        interaction: discord.Interaction,
        symbol_a: str,
        symbol_b: str,
        private: bool = False,
    ) -> None:
        try:
            sym_a = validate_symbol(symbol_a)
            sym_b = validate_symbol(symbol_b)
        except FinanceInputError as exc:
            await interaction.response.send_message(f"Stock input error: {exc}", ephemeral=True)
            return

        await interaction.response.defer(thinking=True, ephemeral=private)
        prompt = (
            f"Compare '{sym_a}' and '{sym_b}'.\n"
            f"Call finance_get_quote, finance_get_fundamentals, and finance_historical_analysis (period='1y') "
            f"for both '{sym_a}' and '{sym_b}'.\n"
            "Include quote timestamps and market status, compare valuation (P/E, P/B, margins, ROE, debt), "
            "1Y return/volatility/max drawdown, bullish/bearish trade-offs, and key risks. "
            "Format with bold sections and bullets (NO Markdown pipe tables)."
        )
        await self._run_orchestrated_reply(interaction, prompt, private=private)

    @app_commands.command(name="history", description="Analyze historical returns, CAGR, volatility, drawdown & optional chart.")
    @app_commands.describe(
        symbol="Ticker symbol",
        period="Time window",
        include_chart="Attach a price + SMA chart PNG (default: True)",
        private="Hide response",
    )
    async def history(
        self,
        interaction: discord.Interaction,
        symbol: str,
        period: Literal["1mo", "3mo", "6mo", "1y", "2y", "5y"] = "1y",
        include_chart: bool = True,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            hist = await self.bot.finance_client.get_historical_analysis(symbol, period=period)
            chart = (
                await self.bot.finance_client.get_price_chart_png(symbol, period=period)
                if include_chart
                else None
            )
        except FinanceInputError as exc:
            await interaction.followup.send(f"Historical analysis error: {exc}", ephemeral=True)
            return

        embed = discord.Embed(
            title=f"{hist.symbol} Historical Analysis ({hist.period})",
            description=f"Window: `{hist.start_date}` to `{hist.end_date}` ({hist.data_points} trading sessions)",
            color=discord.Color.green() if hist.total_return_pct >= 0 else discord.Color.red(),
        )
        embed.add_field(name="Start -> End Close", value=f"`{hist.start_price:,.2f}` -> `{hist.end_price:,.2f}`", inline=True)
        embed.add_field(name="Total Return", value=f"`{hist.total_return_pct:+.2f}%`", inline=True)
        embed.add_field(
            name="CAGR",
            value=f"`{hist.cagr_pct:+.2f}%`" if hist.cagr_pct is not None else "N/A (<3mo)",
            inline=True,
        )
        embed.add_field(
            name="Annualized Volatility",
            value=f"`{hist.annualized_volatility_pct:.2f}%`" if hist.annualized_volatility_pct is not None else "N/A",
            inline=True,
        )
        embed.add_field(name="Max Drawdown", value=f"`{hist.max_drawdown_pct:.2f}%`", inline=True)
        embed.add_field(name="Period Low / High", value=f"`{hist.period_low:,.2f}` / `{hist.period_high:,.2f}`", inline=True)
        embed.set_footer(text=f"Source: {hist.source} | Retrieved: {hist.retrieved_at_utc} | {_DISCLAIMER}")

        if chart is not None:
            file = discord.File(io.BytesIO(chart.png_bytes), filename=f"{hist.symbol}_{hist.period}_chart.png")
            await interaction.followup.send(embed=embed, file=file, ephemeral=private)
        else:
            await interaction.followup.send(embed=embed, ephemeral=private)

    @app_commands.command(name="news", description="Fetch recent published news headlines and timestamps for a ticker.")
    @app_commands.describe(symbol="Ticker symbol", limit="Number of articles (1-8)", private="Hide response")
    async def news(
        self,
        interaction: discord.Interaction,
        symbol: str,
        limit: int = 5,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            sym = validate_symbol(symbol)
            items = await self.bot.finance_client.get_news(sym, limit=limit)
        except FinanceInputError as exc:
            await interaction.followup.send(f"News lookup error: {exc}", ephemeral=True)
            return

        if not items:
            await interaction.followup.send(f"No recent news articles found for `{sym}`.", ephemeral=private)
            return

        embed = discord.Embed(title=f"Recent News for {sym}", color=discord.Color.blue())
        for item in items:
            link_part = f" • [Read]({item.link})" if item.link else ""
            summary_part = f"\n{item.summary}" if item.summary else ""
            embed.add_field(
                name=item.title[:256],
                value=f"**{item.publisher}** | `{item.published_at_utc}`{link_part}{summary_part}"[:1024],
                inline=False,
            )
        embed.set_footer(text=f"Source: Yahoo Finance (yfinance) | {_DISCLAIMER}")
        await interaction.followup.send(embed=embed, ephemeral=private)

    @app_commands.command(name="calc", description="Run deterministic stock calculations (return, CAGR, dividend yield, P/E, position size).")
    @app_commands.describe(
        operation="Calculation type",
        buy_price="Buy/entry price (or current share price for dividend_yield / pe_ratio)",
        sell_price="Sell/ending price (for return / cagr)",
        shares="Number of shares (optional for return / dividend_yield)",
        years="Holding period in years (for cagr)",
        annual_dividend="Annual dividend per share (for dividend_yield)",
        eps="Earnings per share (for pe_ratio)",
        account_size="Total portfolio/account size (for position_size)",
        risk_percent="Max % of account to risk on trade, e.g. 1.5 (for position_size)",
        stop_loss_price="Stop-loss price per share (for position_size)",
        private="Hide response",
    )
    async def calc(
        self,
        interaction: discord.Interaction,
        operation: Literal["return", "cagr", "dividend_yield", "pe_ratio", "position_size"],
        buy_price: float | None = None,
        sell_price: float | None = None,
        shares: float | None = None,
        years: float | None = None,
        annual_dividend: float | None = None,
        eps: float | None = None,
        account_size: float | None = None,
        risk_percent: float | None = None,
        stop_loss_price: float | None = None,
        private: bool = False,
    ) -> None:
        try:
            result = calculate_stock_metric(
                operation,
                buy_price=buy_price,
                sell_price=sell_price,
                shares=shares,
                years=years,
                annual_dividend=annual_dividend,
                eps=eps,
                account_size=account_size,
                risk_percent=risk_percent,
                stop_loss_price=stop_loss_price,
            )
        except FinanceInputError as exc:
            await interaction.response.send_message(f"Calculation error: {exc}", ephemeral=True)
            return

        embed = discord.Embed(title=f"Stock Calculation ({operation})", color=discord.Color.green())
        for k, v in result.items():
            if k == "operation":
                continue
            embed.add_field(name=k.replace("_", " ").title(), value=f"`{v}`", inline=True)
        embed.set_footer(text="Computed deterministically in Python (zero LLM math)")
        await interaction.response.send_message(embed=embed, ephemeral=private)

    @app_commands.command(name="watchlist", description="Manage your server-isolated stock watchlist.")
    @app_commands.describe(
        action="Action to perform",
        symbol="Ticker symbol (required for add/remove)",
        private="Hide response",
    )
    async def watchlist(
        self,
        interaction: discord.Interaction,
        action: Literal["view", "add", "remove", "clear"],
        symbol: str | None = None,
        private: bool = True,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        store = self.bot.watchlist_store

        if action == "clear":
            removed = await store.clear(interaction.guild_id, interaction.user.id)
            await interaction.followup.send(
                f"Cleared {removed} ticker(s) from your watchlist in this server.",
                ephemeral=private,
            )
            return

        if action in {"add", "remove"}:
            if not symbol:
                await interaction.followup.send(f"Please provide a `symbol` to {action}.", ephemeral=True)
                return
            try:
                sym = validate_symbol(symbol)
            except FinanceInputError as exc:
                await interaction.followup.send(str(exc), ephemeral=True)
                return
            if action == "add":
                _, msg = await store.add_symbol(interaction.guild_id, interaction.user.id, sym)
            else:
                _, msg = await store.remove_symbol(interaction.guild_id, interaction.user.id, sym)
            await interaction.followup.send(msg, ephemeral=private)
            return

        symbols = await store.list_symbols(interaction.guild_id, interaction.user.id)
        if not symbols:
            await interaction.followup.send(
                "Your watchlist in this server is empty. Add one with `/stock watchlist action:add symbol:AAPL`.",
                ephemeral=private,
            )
            return

        embed = discord.Embed(
            title="Your Server Stock Watchlist",
            color=discord.Color.gold(),
        )
        for sym in symbols[:10]:
            try:
                q = await self.bot.finance_client.get_quote(sym)
                chg = (
                    f"{q.change:+.2f} ({q.change_percent:+.2f}%)"
                    if (q.change is not None and q.change_percent is not None)
                    else "N/A"
                )
                embed.add_field(
                    name=f"{sym} — {q.company_name}",
                    value=f"**{q.price:,.2f} {q.currency}** | {chg} | `{q.market_state}` ({q.quote_timestamp_utc})",
                    inline=False,
                )
            except FinanceInputError:
                embed.add_field(name=sym, value="Quote temporarily unavailable", inline=False)

        if len(symbols) > 10:
            embed.add_field(
                name="Additional Saved Tickers",
                value=", ".join(f"`{s}`" for s in symbols[10:]),
                inline=False,
            )
        embed.set_footer(text=f"Watchlist isolated to this server | {_DISCLAIMER}")
        await interaction.followup.send(embed=embed, ephemeral=private)

    async def _run_orchestrated_reply(
        self,
        interaction: discord.Interaction,
        prompt: str,
        *,
        private: bool,
    ) -> None:
        context = ToolContext(
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            user_id=interaction.user.id,
            username=str(interaction.user),
        )
        try:
            result = await self.bot.orchestrator.run(
                prompt,
                context=context,
                tool_categories=("finance", "rag", "math"),
            )
        except LLMError as exc:
            logger.warning(
                "/stock failed for guild_id=%s user_id=%s: %s",
                interaction.guild_id,
                interaction.user.id,
                exc,
            )
            await interaction.followup.send(exc.user_message, ephemeral=True)
            return

        reply_text = result.content
        if result.tools_used:
            unique_tools = ", ".join(dict.fromkeys(result.tools_used))
            reply_text = f"{reply_text}\n\n-# Tools used: `{unique_tools}`"

        for chunk in split_discord_message(reply_text):
            await interaction.followup.send(chunk, ephemeral=private)


async def setup(bot: DiscordLabBot) -> None:
    """Register the StockCog with the Discord Lab bot."""
    await bot.add_cog(StockCog(bot))
