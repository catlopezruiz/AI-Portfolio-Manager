"""Uniform-cost planner for moving between whole-share portfolios.

The project uses a fixed fee per transaction and no partial trades. One
aggregated transaction per ticker is therefore fee-optimal. Uniform-cost
search chooses a legal ordering while enforcing that cash never becomes
negative. Sales are considered before purchases when costs tie so the
reported plan is easy to follow and maximizes available cash early.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

CENT = Decimal("0.01")


def _cents(value: float, name: str) -> int:
    try:
        number = Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)
    except Exception as error:
        raise ValueError(f"{name} must be a number.") from error
    if not number.is_finite():
        raise ValueError(f"{name} must be finite.")
    return int(number * 100)


def _money(cents: int) -> float:
    return float(Decimal(cents) / 100)


def _holdings(value: Mapping[str, int] | None, name: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for ticker, shares in (value or {}).items():
        symbol = str(ticker).strip().upper()
        if not symbol:
            raise ValueError(f"{name} contains a blank ticker.")
        if isinstance(shares, bool) or int(shares) != shares or int(shares) < 0:
            raise ValueError(f"{name} shares for {symbol} must be a nonnegative integer.")
        if int(shares):
            result[symbol] = int(shares)
    return result


@dataclass(frozen=True)
class _Action:
    action: str
    ticker: str
    shares: int
    price_cents: int
    fee_cents: int

    @property
    def gross_cents(self) -> int:
        return self.shares * self.price_cents

    @property
    def cash_change_cents(self) -> int:
        if self.action == "SELL":
            return self.gross_cents - self.fee_cents
        return -(self.gross_cents + self.fee_cents)

    @property
    def sort_key(self) -> tuple:
        return (0 if self.action == "SELL" else 1, self.ticker)


def plan_trades(
    current_holdings: Mapping[str, int] | None,
    target_holdings: Mapping[str, int],
    prices: Mapping[str, float],
    starting_cash: float,
    fee_per_trade: float,
) -> dict:
    """Find a minimum-fee legal sequence from current to target holdings."""
    current = _holdings(current_holdings, "Current holdings")
    target = _holdings(target_holdings, "Target holdings")
    cash_cents = _cents(starting_cash, "Starting cash")
    fee_cents = _cents(fee_per_trade, "Trading fee")

    if cash_cents < 0:
        raise ValueError("Starting cash cannot be negative.")
    if fee_cents < 0:
        raise ValueError("Trading fee cannot be negative.")

    actions: list[_Action] = []
    for ticker in sorted(set(current) | set(target)):
        delta = target.get(ticker, 0) - current.get(ticker, 0)
        if delta == 0:
            continue
        if ticker not in prices:
            raise ValueError(f"No price is available for {ticker}.")
        price = float(prices[ticker])
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Price for {ticker} must be positive and finite.")
        actions.append(
            _Action(
                action="BUY" if delta > 0 else "SELL",
                ticker=ticker,
                shares=abs(delta),
                price_cents=_cents(price, f"Price for {ticker}"),
                fee_cents=fee_cents,
            )
        )

    actions.sort(key=lambda action: action.sort_key)
    if not actions:
        return {
            "trades": pd.DataFrame(
                columns=[
                    "Step", "Action", "Ticker", "Shares", "Price",
                    "Gross", "Fee", "Cash_Before", "Cash_After",
                ]
            ),
            "total_fee": 0.0,
            "cash_left": _money(cash_cents),
            "expanded_states": 0,
            "strategy": "uniform-cost search",
        }

    goal_mask = (1 << len(actions)) - 1
    counter = itertools.count()
    # cost, action count, deterministic tie-breaker, mask, cash, path
    frontier: list[tuple[int, int, int, int, int, tuple[int, ...]]] = [
        (0, 0, next(counter), 0, cash_cents, ())
    ]
    best_cost: dict[int, int] = {0: 0}
    expanded = 0

    while frontier:
        cost, steps, _, mask, state_cash, path = heapq.heappop(frontier)
        if cost != best_cost.get(mask):
            continue
        expanded += 1

        if mask == goal_mask:
            rows = []
            running_cash = cash_cents
            for step, action_index in enumerate(path, start=1):
                action = actions[action_index]
                before = running_cash
                running_cash += action.cash_change_cents
                rows.append(
                    {
                        "Step": step,
                        "Action": action.action,
                        "Ticker": action.ticker,
                        "Shares": action.shares,
                        "Price": _money(action.price_cents),
                        "Gross": _money(action.gross_cents),
                        "Fee": _money(action.fee_cents),
                        "Cash_Before": _money(before),
                        "Cash_After": _money(running_cash),
                    }
                )

            return {
                "trades": pd.DataFrame(rows),
                "total_fee": _money(cost),
                "cash_left": _money(running_cash),
                "expanded_states": expanded,
                "strategy": "uniform-cost search",
            }

        for index, action in enumerate(actions):
            bit = 1 << index
            if mask & bit:
                continue

            new_cash = state_cash + action.cash_change_cents
            if new_cash < 0:
                continue

            new_mask = mask | bit
            new_cost = cost + action.fee_cents
            if new_cost >= best_cost.get(new_mask, 10**30):
                continue

            best_cost[new_mask] = new_cost
            heapq.heappush(
                frontier,
                (
                    new_cost,
                    steps + 1,
                    next(counter),
                    new_mask,
                    new_cash,
                    path + (index,),
                ),
            )

    required = sum(
        action.gross_cents + action.fee_cents
        for action in actions
        if action.action == "BUY"
    )
    sale_proceeds = sum(
        action.gross_cents - action.fee_cents
        for action in actions
        if action.action == "SELL"
    )
    shortfall = max(0, required - (cash_cents + sale_proceeds))
    raise ValueError(
        "No legal trade sequence can reach the target without negative cash. "
        f"The plan is short by approximately ${_money(shortfall):,.2f}."
    )
