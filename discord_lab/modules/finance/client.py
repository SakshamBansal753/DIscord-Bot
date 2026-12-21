"""Market data client backed by yfinance with explicit timestamps and freshness."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from discord_lab.modules.finance.calculator import FinanceInputError
from discord_lab.modules.finance.models import (
    ChartResult,
    CompanyFundamentals,
    HistoricalAnalysis,
    NewsItem,
    StockQuote,
)

logger = logging.getLogger(__name__)

_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,15}$")
_VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}


def validate_symbol(symbol: str) -> str:
    """Validate and normalize a stock/ETF/index ticker symbol."""
    cleaned = symbol.strip().upper()
    if not _TICKER_RE.match(cleaned):
        raise FinanceInputError(
            f"Invalid ticker symbol {symbol!r}. Use standard symbols like AAPL, MSFT, RELIANCE.NS, or ^GSPC."
        )
    return cleaned


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _format_unix_utc(ts: Any) -> str | None:
    try:
        if ts is None:
            return None
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (TypeError, ValueError, OSError):
        return None


def _default_ticker_factory(symbol: str) -> Any:
    import yfinance as yf

    return yf.Ticker(symbol)


class FinanceDataClient:
    """Fetches real market quotes, fundamentals, history, charts, and news."""

    def __init__(
        self,
        *,
        ticker_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._ticker_factory = ticker_factory or _default_ticker_factory

    async def get_quote(self, symbol: str) -> StockQuote:
        """Retrieve current or latest available quote with explicit freshness metadata."""
        sym = validate_symbol(symbol)
        return await asyncio.to_thread(self._get_quote_sync, sym)

    def _get_quote_sync(self, sym: str) -> StockQuote:
        ticker = self._ticker_factory(sym)
        retrieved = _utc_now_str()
        info = self._safe_info(ticker)
        fast = self._safe_fast_info(ticker)

        price = _safe_float(
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or fast.get("last_price")
            or fast.get("lastPrice")
        )
        prev_close = _safe_float(
            info.get("previousClose")
            or info.get("regularMarketPreviousClose")
            or fast.get("previous_close")
            or fast.get("previousClose")
        )

        # Fallback to most recent daily close if quote fields are empty.
        quote_ts = _format_unix_utc(info.get("regularMarketTime"))
        if price is None:
            hist = ticker.history(period="5d")
            if hist is not None and not hist.empty:
                price = _safe_float(hist["Close"].iloc[-1])
                if prev_close is None and len(hist) >= 2:
                    prev_close = _safe_float(hist["Close"].iloc[-2])
                last_idx = hist.index[-1]
                quote_ts = str(last_idx)

        if price is None:
            raise FinanceInputError(f"No market quote found for ticker '{sym}'.")

        change = (price - prev_close) if (price is not None and prev_close is not None) else None
        change_pct = (
            ((change / prev_close) * 100.0)
            if (change is not None and prev_close and prev_close != 0)
            else None
        )

        market_state = str(info.get("marketState") or "UNKNOWN").upper()
        freshness = _describe_freshness(market_state, quote_ts or retrieved)

        return StockQuote(
            symbol=sym,
            company_name=str(info.get("shortName") or info.get("longName") or sym),
            currency=str(info.get("currency") or fast.get("currency") or "USD"),
            price=price,
            previous_close=prev_close,
            change=change,
            change_percent=change_pct,
            day_high=_safe_float(info.get("dayHigh") or fast.get("day_high")),
            day_low=_safe_float(info.get("dayLow") or fast.get("day_low")),
            volume=_safe_int(info.get("volume") or info.get("regularMarketVolume") or fast.get("last_volume")),
            market_cap=_safe_float(info.get("marketCap") or fast.get("market_cap")),
            exchange=str(info.get("exchange") or info.get("fullExchangeName") or fast.get("exchange") or "Unknown"),
            market_state=market_state,
            quote_timestamp_utc=quote_ts or retrieved,
            retrieved_at_utc=retrieved,
            data_freshness=freshness,
        )

    async def get_fundamentals(self, symbol: str) -> CompanyFundamentals:
        """Retrieve company profile and fundamental valuation ratios."""
        sym = validate_symbol(symbol)
        return await asyncio.to_thread(self._get_fundamentals_sync, sym)

    def _get_fundamentals_sync(self, sym: str) -> CompanyFundamentals:
        ticker = self._ticker_factory(sym)
        info = self._safe_info(ticker)
        if not info:
            raise FinanceInputError(f"No fundamental data available for '{sym}'.")

        summary_raw = str(info.get("longBusinessSummary") or "")
        summary = (summary_raw[:450] + "...") if len(summary_raw) > 450 else summary_raw

        return CompanyFundamentals(
            symbol=sym,
            company_name=str(info.get("shortName") or info.get("longName") or sym),
            sector=str(info.get("sector") or "N/A"),
            industry=str(info.get("industry") or "N/A"),
            summary=summary,
            currency=str(info.get("currency") or "USD"),
            pe_trailing=_safe_float(info.get("trailingPE")),
            pe_forward=_safe_float(info.get("forwardPE")),
            peg_ratio=_safe_float(info.get("pegRatio")),
            price_to_book=_safe_float(info.get("priceToBook")),
            price_to_sales=_safe_float(info.get("priceToSalesTrailing12Months")),
            profit_margin=_safe_float(info.get("profitMargins")),
            operating_margin=_safe_float(info.get("operatingMargins")),
            return_on_equity=_safe_float(info.get("returnOnEquity")),
            debt_to_equity=_safe_float(info.get("debtToEquity")),
            current_ratio=_safe_float(info.get("currentRatio")),
            revenue=_safe_float(info.get("totalRevenue")),
            free_cash_flow=_safe_float(info.get("freeCashflow")),
            dividend_yield=_safe_float(info.get("dividendYield")),
            beta=_safe_float(info.get("beta")),
            fifty_two_week_high=_safe_float(info.get("fiftyTwoWeekHigh")),
            fifty_two_week_low=_safe_float(info.get("fiftyTwoWeekLow")),
            retrieved_at_utc=_utc_now_str(),
        )

    async def get_historical_analysis(
        self,
        symbol: str,
        period: str = "1y",
    ) -> HistoricalAnalysis:
        """Compute deterministic historical return, CAGR, volatility, and max drawdown."""
        sym = validate_symbol(symbol)
        clean_period = period.strip().lower()
        if clean_period not in _VALID_PERIODS:
            raise FinanceInputError(
                f"Invalid period {period!r}. Choose from {', '.join(sorted(_VALID_PERIODS))}."
            )
        return await asyncio.to_thread(self._get_historical_sync, sym, clean_period)

    def _get_historical_sync(self, sym: str, period: str) -> HistoricalAnalysis:
        ticker = self._ticker_factory(sym)
        hist = ticker.history(period=period)
        if hist is None or hist.empty or "Close" not in hist:
            raise FinanceInputError(f"No historical price data found for '{sym}' ({period}).")

        closes = np.asarray(hist["Close"].dropna(), dtype=float)
        if closes.size < 2:
            raise FinanceInputError(f"Insufficient historical points for '{sym}' ({period}).")

        start_price = float(closes[0])
        end_price = float(closes[-1])
        total_return = ((end_price / start_price) - 1.0) * 100.0 if start_price > 0 else 0.0

        start_dt = hist.index[0]
        end_dt = hist.index[-1]
        days = max(1, (end_dt - start_dt).days) if hasattr(end_dt - start_dt, "days") else closes.size
        years = days / 365.25
        cagr = (
            (((end_price / start_price) ** (1.0 / years)) - 1.0) * 100.0
            if (years >= 0.25 and start_price > 0 and end_price > 0)
            else None
        )

        daily_returns = np.diff(closes) / closes[:-1]
        ann_vol = (
            float(np.std(daily_returns, ddof=1) * math.sqrt(252) * 100.0)
            if daily_returns.size >= 2
            else None
        )

        running_peak = np.maximum.accumulate(closes)
        drawdowns = (closes - running_peak) / running_peak
        max_dd = float(np.min(drawdowns) * 100.0)

        period_high = float(np.max(hist["High"].dropna())) if "High" in hist else float(np.max(closes))
        period_low = float(np.min(hist["Low"].dropna())) if "Low" in hist else float(np.min(closes))

        return HistoricalAnalysis(
            symbol=sym,
            period=period,
            start_date=str(start_dt)[:10],
            end_date=str(end_dt)[:10],
            start_price=start_price,
            end_price=end_price,
            total_return_pct=round(total_return, 2),
            cagr_pct=round(cagr, 2) if cagr is not None else None,
            annualized_volatility_pct=round(ann_vol, 2) if ann_vol is not None else None,
            max_drawdown_pct=round(max_dd, 2),
            period_high=period_high,
            period_low=period_low,
            data_points=int(closes.size),
            retrieved_at_utc=_utc_now_str(),
        )

    async def get_price_chart_png(self, symbol: str, period: str = "6mo") -> ChartResult:
        """Render a PNG closing-price + moving-average chart."""
        sym = validate_symbol(symbol)
        clean_period = period.strip().lower()
        if clean_period not in _VALID_PERIODS:
            raise FinanceInputError(
                f"Invalid period {period!r}. Choose from {', '.join(sorted(_VALID_PERIODS))}."
            )
        return await asyncio.to_thread(self._get_chart_sync, sym, clean_period)

    def _get_chart_sync(self, sym: str, period: str) -> ChartResult:
        ticker = self._ticker_factory(sym)
        hist = ticker.history(period=period)
        if hist is None or hist.empty or "Close" not in hist:
            raise FinanceInputError(f"No chart data found for '{sym}' ({period}).")

        closes = hist["Close"].dropna()
        if closes.empty:
            raise FinanceInputError(f"No closing prices found for '{sym}' ({period}).")

        fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=140)
        fig.patch.set_facecolor("#1e1f22")
        ax.set_facecolor("#2b2d31")
        ax.plot(closes.index, closes.values, color="#57f287", linewidth=2.0, label="Close")

        if len(closes) >= 20:
            sma20 = closes.rolling(20).mean()
            ax.plot(closes.index, sma20.values, color="#fee75c", linewidth=1.3, label="SMA 20")
        if len(closes) >= 50:
            sma50 = closes.rolling(50).mean()
            ax.plot(closes.index, sma50.values, color="#5865f2", linewidth=1.3, label="SMA 50")

        ax.grid(True, color="#3f4147", linestyle="--", linewidth=0.6, alpha=0.8)
        ax.set_title(f"{sym} Price History ({period})", color="#f2f3f5", fontsize=12, pad=10)
        ax.set_ylabel("Price", color="#dbdee1")
        ax.tick_params(colors="#b5bac1")
        fig.autofmt_xdate()
        ax.legend(facecolor="#1e1f22", edgecolor="#3f4147", labelcolor="#f2f3f5")

        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", bbox_inches="tight")
        finally:
            plt.close(fig)

        return ChartResult(
            png_bytes=buf.getvalue(),
            symbol=sym,
            period=period,
            retrieved_at_utc=_utc_now_str(),
        )

    async def get_news(self, symbol: str, limit: int = 5) -> list[NewsItem]:
        """Retrieve recent published news items for a ticker."""
        sym = validate_symbol(symbol)
        capped = max(1, min(limit, 8))
        return await asyncio.to_thread(self._get_news_sync, sym, capped)

    def _get_news_sync(self, sym: str, limit: int) -> list[NewsItem]:
        ticker = self._ticker_factory(sym)
        raw_news = getattr(ticker, "news", None) or []
        items: list[NewsItem] = []

        for entry in raw_news[:limit]:
            if not isinstance(entry, dict):
                continue
            # yfinance >=0.2.50 wraps article details under 'content'.
            content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
            title = str(content.get("title") or "").strip()
            if not title:
                continue

            provider_obj = content.get("provider")
            publisher = (
                str(provider_obj.get("displayName"))
                if isinstance(provider_obj, dict) and provider_obj.get("displayName")
                else str(content.get("publisher") or "Unknown Publisher")
            )
            pub_date = (
                str(content.get("pubDate"))
                if content.get("pubDate")
                else (_format_unix_utc(content.get("providerPublishTime")) or "Timestamp unavailable")
            )
            canon = content.get("canonicalUrl")
            link = (
                str(canon.get("url"))
                if isinstance(canon, dict) and canon.get("url")
                else str(content.get("link") or "")
            )
            summary = str(content.get("summary") or "").strip()[:240]
            items.append(
                NewsItem(
                    title=title,
                    publisher=publisher,
                    published_at_utc=pub_date,
                    link=link,
                    summary=summary,
                )
            )
        return items

    @staticmethod
    def _safe_info(ticker: Any) -> dict[str, Any]:
        try:
            info = ticker.info
            return info if isinstance(info, dict) else {}
        except Exception as exc:
            logger.debug("yfinance info unavailable: %s", type(exc).__name__)
            return {}

    @staticmethod
    def _safe_fast_info(ticker: Any) -> dict[str, Any]:
        try:
            fi = ticker.fast_info
            return dict(fi) if fi is not None else {}
        except Exception as exc:
            logger.debug("yfinance fast_info unavailable: %s", type(exc).__name__)
            return {}


def _describe_freshness(market_state: str, ts: str) -> str:
    if market_state == "REGULAR":
        return f"Market OPEN (public feed, typically real-time/15m delayed; quote at {ts})"
    if market_state in {"PRE", "POST", "PREPRE", "POSTPOST"}:
        return f"Extended hours ({market_state}; quote at {ts})"
    if market_state == "CLOSED":
        return f"Market CLOSED (latest close as of {ts})"
    return f"Public feed snapshot (as of {ts})"
