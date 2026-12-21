"""Deterministic stock and investment calculations (zero LLM math)."""

from __future__ import annotations

import math
from typing import Any


class FinanceInputError(ValueError):
    """Raised when stock calculation or ticker inputs are invalid."""


def calculate_stock_metric(
    operation: str,
    *,
    buy_price: float | None = None,
    sell_price: float | None = None,
    shares: float | None = None,
    years: float | None = None,
    annual_dividend: float | None = None,
    eps: float | None = None,
    account_size: float | None = None,
    risk_percent: float | None = None,
    stop_loss_price: float | None = None,
) -> dict[str, Any]:
    """Compute deterministic financial metrics without language-model guesswork."""
    op = operation.strip().lower()

    if op == "return":
        if buy_price is None or sell_price is None or buy_price <= 0:
            raise FinanceInputError("Operation 'return' requires buy_price > 0 and sell_price.")
        qty = shares if (shares is not None and shares > 0) else 1.0
        profit_per_share = sell_price - buy_price
        pct = (profit_per_share / buy_price) * 100.0
        return {
            "operation": "return",
            "buy_price": buy_price,
            "sell_price": sell_price,
            "shares": qty,
            "return_pct": round(pct, 4),
            "profit_loss": round(profit_per_share * qty, 4),
            "initial_cost": round(buy_price * qty, 4),
            "final_value": round(sell_price * qty, 4),
        }

    if op == "cagr":
        if buy_price is None or sell_price is None or years is None:
            raise FinanceInputError("Operation 'cagr' requires buy_price, sell_price, and years.")
        if buy_price <= 0 or sell_price <= 0 or years <= 0:
            raise FinanceInputError("buy_price, sell_price, and years must all be > 0.")
        cagr = ((sell_price / buy_price) ** (1.0 / years) - 1.0) * 100.0
        return {
            "operation": "cagr",
            "start_value": buy_price,
            "end_value": sell_price,
            "years": years,
            "cagr_pct": round(cagr, 4),
            "total_return_pct": round(((sell_price / buy_price) - 1.0) * 100.0, 4),
        }

    if op == "dividend_yield":
        if buy_price is None or annual_dividend is None or buy_price <= 0 or annual_dividend < 0:
            raise FinanceInputError(
                "Operation 'dividend_yield' requires share price (buy_price > 0) and annual_dividend >= 0."
            )
        qty = shares if (shares is not None and shares > 0) else 1.0
        yield_pct = (annual_dividend / buy_price) * 100.0
        return {
            "operation": "dividend_yield",
            "share_price": buy_price,
            "annual_dividend_per_share": annual_dividend,
            "dividend_yield_pct": round(yield_pct, 4),
            "shares": qty,
            "estimated_annual_income": round(annual_dividend * qty, 4),
        }

    if op == "pe_ratio":
        if buy_price is None or eps is None or buy_price <= 0 or eps == 0:
            raise FinanceInputError("Operation 'pe_ratio' requires share price > 0 and non-zero eps.")
        pe = buy_price / eps
        earnings_yield = (eps / buy_price) * 100.0
        return {
            "operation": "pe_ratio",
            "share_price": buy_price,
            "eps": eps,
            "pe_ratio": round(pe, 4),
            "earnings_yield_pct": round(earnings_yield, 4),
        }

    if op == "position_size":
        if (
            account_size is None
            or risk_percent is None
            or buy_price is None
            or stop_loss_price is None
        ):
            raise FinanceInputError(
                "Operation 'position_size' requires account_size, risk_percent, buy_price (entry), and stop_loss_price."
            )
        if account_size <= 0 or not (0 < risk_percent <= 100) or buy_price <= 0 or stop_loss_price < 0:
            raise FinanceInputError("Invalid account_size, risk_percent (0..100], or price.")
        risk_per_share = abs(buy_price - stop_loss_price)
        if risk_per_share == 0:
            raise FinanceInputError("Entry price and stop_loss_price cannot be equal.")
        max_risk_dollars = account_size * (risk_percent / 100.0)
        max_shares = math.floor(max_risk_dollars / risk_per_share)
        return {
            "operation": "position_size",
            "account_size": account_size,
            "risk_percent": risk_percent,
            "max_risk_amount": round(max_risk_dollars, 2),
            "entry_price": buy_price,
            "stop_loss_price": stop_loss_price,
            "risk_per_share": round(risk_per_share, 4),
            "recommended_max_shares": max_shares,
            "position_cost": round(max_shares * buy_price, 2),
        }

    raise FinanceInputError(
        f"Unknown calculation '{operation}'. Choose return, cagr, dividend_yield, pe_ratio, or position_size."
    )
