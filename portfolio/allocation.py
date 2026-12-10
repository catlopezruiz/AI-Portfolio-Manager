"""Create an equal-dollar, whole-share goal portfolio."""

from __future__ import annotations

import math

import pandas as pd

REQUIRED_COLUMNS = {
    "Ticker",
    "Latest_Price",
    "Predicted_Return",
    "Sentiment_Score",
    "Sentiment_Reason",
    "Final_Score",
}


def allocate_equal_weight(
    ranked: pd.DataFrame,
    cash: float,
    fee_per_trade: float,
    top_n: int,
) -> dict:
    """Allocate equal dollar budgets to the top N stocks.

    One purchase fee is reserved for each selected stock. Share counts are
    floored to whole shares, as required by the walkthrough. Leftover cash is
    intentionally retained instead of making the allocation unequal.
    """
    missing = sorted(REQUIRED_COLUMNS.difference(ranked.columns))
    if missing:
        raise ValueError(f"Ranked stocks are missing columns: {missing}")

    try:
        cash = float(cash)
        fee_per_trade = float(fee_per_trade)
    except (TypeError, ValueError) as error:
        raise ValueError("Cash and fee must be numbers.") from error

    if not math.isfinite(cash) or cash <= 0:
        raise ValueError("Available cash must be greater than zero.")
    if not math.isfinite(fee_per_trade) or fee_per_trade < 0:
        raise ValueError("Trading fee cannot be negative.")
    if isinstance(top_n, bool) or int(top_n) != top_n or int(top_n) < 1:
        raise ValueError("Number of stocks must be a positive integer.")
    top_n = int(top_n)
    if top_n > len(ranked):
        raise ValueError(f"Cannot allocate {top_n} stocks from {len(ranked)} rows.")

    selected = ranked.head(top_n).copy()
    prices = pd.to_numeric(selected["Latest_Price"], errors="raise").astype(float)
    if (~prices.map(math.isfinite)).any() or (prices <= 0).any():
        raise ValueError("Every selected stock must have a positive finite price.")

    fees_reserved = round(fee_per_trade * top_n, 2)
    investable_cash = round(cash - fees_reserved, 2)
    if investable_cash <= 0:
        raise ValueError("Cash does not cover one trading fee for each selected stock.")

    target_budget = investable_cash / top_n
    selected["Target_Budget"] = target_budget
    selected["Shares"] = [
        math.floor((target_budget + 1e-9) / price) for price in prices
    ]

    zero_share = selected[selected["Shares"] < 1]
    if not zero_share.empty:
        tickers = ", ".join(zero_share["Ticker"].astype(str))
        needed = float(prices.max()) * top_n + fees_reserved
        raise ValueError(
            "Cash is too low for an equal-dollar purchase of every top pick. "
            f"No whole share fits the budget for: {tickers}. "
            f"Use fewer stocks or at least about ${needed:,.2f}."
        )

    selected["Price"] = prices.values
    selected["Position_Cost"] = (
        selected["Shares"] * selected["Price"]
    ).round(2)
    selected["Fee"] = fee_per_trade
    selected["Total_Cost"] = (
        selected["Position_Cost"] + selected["Fee"]
    ).round(2)
    selected["Allocation_Percent"] = (
        selected["Position_Cost"] / cash * 100.0
    )

    total_position_cost = round(float(selected["Position_Cost"].sum()), 2)
    total_fee = round(float(selected["Fee"].sum()), 2)
    total_spent = round(total_position_cost + total_fee, 2)
    cash_left = round(cash - total_spent, 2)

    if cash_left < -0.005:
        raise RuntimeError("Allocation exceeded the available cash.")
    cash_left = max(0.0, cash_left)

    output_columns = [
        "Ticker",
        "Rank_With_Sentiment",
        "Predicted_Return",
        "Sentiment_Score",
        "Sentiment_Reason",
        "Return_Score",
        "Final_Score",
        "Price",
        "Target_Budget",
        "Shares",
        "Position_Cost",
        "Fee",
        "Total_Cost",
        "Allocation_Percent",
    ]
    output_columns = [column for column in output_columns if column in selected.columns]
    portfolio = selected[output_columns].reset_index(drop=True)

    return {
        "portfolio": portfolio,
        "cash": round(cash, 2),
        "investable_cash": investable_cash,
        "target_budget_per_stock": target_budget,
        "total_position_cost": total_position_cost,
        "total_fee": total_fee,
        "total_spent": total_spent,
        "cash_left": cash_left,
    }
