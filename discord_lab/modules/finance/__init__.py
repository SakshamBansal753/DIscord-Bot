"""Stock and financial research module (Phase 6)."""

from discord_lab.modules.finance.calculator import FinanceInputError, calculate_stock_metric
from discord_lab.modules.finance.client import FinanceDataClient, validate_symbol
from discord_lab.modules.finance.models import (
    ChartResult,
    CompanyFundamentals,
    HistoricalAnalysis,
    NewsItem,
    StockQuote,
)
from discord_lab.modules.finance.tools import register_finance_tools
from discord_lab.modules.finance.watchlist import WatchlistStore

__all__ = [
    "ChartResult",
    "CompanyFundamentals",
    "FinanceDataClient",
    "FinanceInputError",
    "HistoricalAnalysis",
    "NewsItem",
    "StockQuote",
    "WatchlistStore",
    "calculate_stock_metric",
    "register_finance_tools",
    "validate_symbol",
]
