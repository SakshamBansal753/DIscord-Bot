"""Data models for stock quotes, fundamentals, historical metrics, and news."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class StockQuote:
    """Live or delayed market quote with explicit freshness and market status."""

    symbol: str
    company_name: str
    currency: str
    price: float | None
    previous_close: float | None
    change: float | None
    change_percent: float | None
    day_high: float | None
    day_low: float | None
    volume: int | None
    market_cap: float | None
    exchange: str
    market_state: str
    quote_timestamp_utc: str
    retrieved_at_utc: str
    data_freshness: str
    source: str = "Yahoo Finance (yfinance)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "company_name": self.company_name,
            "currency": self.currency,
            "price": self.price,
            "previous_close": self.previous_close,
            "change": self.change,
            "change_percent": self.change_percent,
            "day_high": self.day_high,
            "day_low": self.day_low,
            "volume": self.volume,
            "market_cap": self.market_cap,
            "exchange": self.exchange,
            "market_state": self.market_state,
            "quote_timestamp_utc": self.quote_timestamp_utc,
            "retrieved_at_utc": self.retrieved_at_utc,
            "data_freshness": self.data_freshness,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class CompanyFundamentals:
    """Fundamental metrics and valuation ratios for a public company."""

    symbol: str
    company_name: str
    sector: str
    industry: str
    summary: str
    currency: str
    pe_trailing: float | None
    pe_forward: float | None
    peg_ratio: float | None
    price_to_book: float | None
    price_to_sales: float | None
    profit_margin: float | None
    operating_margin: float | None
    return_on_equity: float | None
    debt_to_equity: float | None
    current_ratio: float | None
    revenue: float | None
    free_cash_flow: float | None
    dividend_yield: float | None
    beta: float | None
    fifty_two_week_high: float | None
    fifty_two_week_low: float | None
    retrieved_at_utc: str
    source: str = "Yahoo Finance (yfinance)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "company_name": self.company_name,
            "sector": self.sector,
            "industry": self.industry,
            "summary": self.summary,
            "currency": self.currency,
            "pe_trailing": self.pe_trailing,
            "pe_forward": self.pe_forward,
            "peg_ratio": self.peg_ratio,
            "price_to_book": self.price_to_book,
            "price_to_sales": self.price_to_sales,
            "profit_margin": self.profit_margin,
            "operating_margin": self.operating_margin,
            "return_on_equity": self.return_on_equity,
            "debt_to_equity": self.debt_to_equity,
            "current_ratio": self.current_ratio,
            "revenue": self.revenue,
            "free_cash_flow": self.free_cash_flow,
            "dividend_yield": self.dividend_yield,
            "beta": self.beta,
            "fifty_two_week_high": self.fifty_two_week_high,
            "fifty_two_week_low": self.fifty_two_week_low,
            "retrieved_at_utc": self.retrieved_at_utc,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class HistoricalAnalysis:
    """Deterministic return, volatility, and drawdown metrics over a period."""

    symbol: str
    period: str
    start_date: str
    end_date: str
    start_price: float
    end_price: float
    total_return_pct: float
    cagr_pct: float | None
    annualized_volatility_pct: float | None
    max_drawdown_pct: float
    period_high: float
    period_low: float
    data_points: int
    retrieved_at_utc: str
    source: str = "Yahoo Finance (yfinance)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "period": self.period,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "start_price": self.start_price,
            "end_price": self.end_price,
            "total_return_pct": self.total_return_pct,
            "cagr_pct": self.cagr_pct,
            "annualized_volatility_pct": self.annualized_volatility_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "period_high": self.period_high,
            "period_low": self.period_low,
            "data_points": self.data_points,
            "retrieved_at_utc": self.retrieved_at_utc,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class NewsItem:
    """Published financial news headline with timestamp and source."""

    title: str
    publisher: str
    published_at_utc: str
    link: str
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "publisher": self.publisher,
            "published_at_utc": self.published_at_utc,
            "link": self.link,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class ChartResult:
    """Generated PNG price chart bytes and metadata."""

    png_bytes: bytes
    symbol: str
    period: str
    retrieved_at_utc: str
