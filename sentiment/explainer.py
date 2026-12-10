"""
Write the finished plan up in plain English.

Every number in the explanation is computed and formatted by our
code before the LLM sees it. The LLM only turns those facts into a
readable paragraph. The raw prompt is returned too, so the GUI can
show it next to the paragraph, and check_numbers() lists any number
in the paragraph that was not in the prompt (an invented number).

Expected input (from Part 3), as a dict:

    plan = {
        "decision_date": "2026-10-30",
        "cash": 10000.0,          # cash available before trading
        "fee": 5.0,               # fee per trade
        "holdings": [             # goal portfolio (list or DataFrame)
            {"Ticker": "NVDA", "Shares": 12, "Price": 180.5,
             "Predicted_Return": 0.031, "Sentiment_Score": 0.4,
             "Sentiment_Reason": "...", "Final_Score": 0.05},
            ...
        ],
        "trades": [               # planner output, in order
            {"Action": "BUY", "Ticker": "NVDA", "Shares": 12,
             "Price": 180.5, "Fee": 5.0, "Cash_After": 7829.0},
            ...
        ],
        "total_fee": 15.0,
        "cash_left": 120.0        # optional
    }

Only Ticker is required in holdings and Action/Ticker/Shares in
trades; missing values are simply left out of the text.
"""

import re

import pandas as pd

from sentiment.llm_client import LLMUnavailable, call_llm

SYSTEM_PROMPT = (
    "You explain stock trade plans to a non-expert in plain "
    "English. You use ONLY the facts you are given. Copy every "
    "number exactly as written. Never calculate, round, estimate "
    "or add any number, price, date or percentage of your own."
)


def _records(value):
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    return list(value)


def _has(row, key):
    value = row.get(key)
    if value is None:
        return False
    try:
        return not pd.isna(value)
    except (TypeError, ValueError):
        return True


def _money(value):
    return f"${float(value):,.2f}"


def _percent(value):
    # Returns are decimals: 0.031 -> +3.10%
    return f"{float(value) * 100:+.2f}%"


def _score(value):
    return f"{float(value):+.2f}"


def build_facts(plan):
    # Turn the plan into short fact lines. All formatting of numbers
    # happens here, in code.
    holdings = _records(plan.get("holdings"))
    trades = _records(plan.get("trades"))

    facts = []

    if plan.get("decision_date"):
        date_text = pd.Timestamp(plan["decision_date"]).strftime(
            "%Y-%m-%d"
        )
        facts.append(f"Decision date: {date_text}")

    if _has(plan, "cash"):
        facts.append(f"Cash available: {_money(plan['cash'])}")

    if _has(plan, "fee"):
        facts.append(f"Fee per trade: {_money(plan['fee'])}")

    facts.append(f"Stocks picked: {len(holdings)}")

    for row in holdings:
        parts = [f"Pick {row['Ticker']}:"]

        if _has(row, "Shares"):
            parts.append(f"{int(row['Shares'])} shares")
        if _has(row, "Price"):
            parts.append(f"at {_money(row['Price'])}")
        if _has(row, "Predicted_Return"):
            parts.append(
                f"| predicted 20-day return "
                f"{_percent(row['Predicted_Return'])}"
            )
        if _has(row, "Sentiment_Score"):
            parts.append(
                f"| news sentiment {_score(row['Sentiment_Score'])}"
            )
        if _has(row, "Final_Score"):
            parts.append(f"| combined score {_score(row['Final_Score'])}")
        if _has(row, "Sentiment_Reason"):
            parts.append(f'("{row["Sentiment_Reason"]}")')

        facts.append(" ".join(parts))

    facts.append(f"Number of trades: {len(trades)}")

    for number, row in enumerate(trades, start=1):
        parts = [
            f"Trade {number}: {str(row['Action']).upper()}",
            f"{int(row['Shares'])} {row['Ticker']}"
        ]

        if _has(row, "Price"):
            parts.append(f"at {_money(row['Price'])}")
        if _has(row, "Fee"):
            parts.append(f"| fee {_money(row['Fee'])}")
        if _has(row, "Cash_Before"):
            parts.append(f"| cash before {_money(row['Cash_Before'])}")
        if _has(row, "Cash_After"):
            parts.append(f"| cash after {_money(row['Cash_After'])}")

        facts.append(" ".join(parts))

    if _has(plan, "total_fee"):
        facts.append(f"Total fees: {_money(plan['total_fee'])}")

    if _has(plan, "cash_left"):
        facts.append(
            f"Cash left after all trades: {_money(plan['cash_left'])}"
        )

    return facts


def build_explanation_prompt(plan):
    facts = build_facts(plan)

    lines = [
        (
            "Explain this stock plan in one paragraph of 4 to 6 "
            "sentences for a beginner."
        ),
        (
            "Say which stocks were picked and why (predicted return "
            "and news sentiment), what trades will be made, and what "
            "the fees are."
        ),
        (
            "Say clearly that the returns are predictions, not "
            "guarantees."
        ),
        "Use only these facts and copy numbers exactly:",
        "",
    ]
    lines.extend(f"- {fact}" for fact in facts)

    return "\n".join(lines)


def offline_explanation(plan):
    # Template used when the LLM is off or unavailable. It uses the
    # same formatted facts, so it never contains a made-up number.
    holdings = _records(plan.get("holdings"))
    trades = _records(plan.get("trades"))

    if not holdings:
        return ("No stocks were picked, so no trades are planned.")

    sentences = []

    names = ", ".join(str(row["Ticker"]) for row in holdings)
    opening = f"The plan picks {len(holdings)} stocks: {names}."
    if _has(plan, "cash"):
        opening = (
            f"Starting with {_money(plan['cash'])} in cash, "
            f"the plan picks {len(holdings)} stocks: {names}."
        )
    sentences.append(opening)

    reasons = []
    for row in holdings:
        detail = []
        if _has(row, "Predicted_Return"):
            detail.append(
                f"a predicted return of "
                f"{_percent(row['Predicted_Return'])}"
            )
        if _has(row, "Sentiment_Score"):
            label = "neutral"
            if float(row["Sentiment_Score"]) >= 0.15:
                label = "positive"
            elif float(row["Sentiment_Score"]) <= -0.15:
                label = "negative"
            detail.append(
                f"{label} news sentiment "
                f"({_score(row['Sentiment_Score'])})"
            )
        if detail:
            reasons.append(f"{row['Ticker']} has {' and '.join(detail)}")

    if reasons:
        sentences.append("; ".join(reasons) + ".")

    if trades:
        steps = [
            f"{str(row['Action']).lower()} {int(row['Shares'])} "
            f"{row['Ticker']}"
            for row in trades
        ]
        trade_text = (
            f"To get there it makes {len(trades)} trades in this "
            f"order: {', '.join(steps)}"
        )
        if _has(plan, "total_fee"):
            trade_text += (
                f", paying {_money(plan['total_fee'])} in fees"
            )
        sentences.append(trade_text + ".")

    if _has(plan, "cash_left"):
        sentences.append(
            f"About {_money(plan['cash_left'])} stays in cash."
        )

    sentences.append(
        "These returns are model predictions, not guarantees."
    )

    return " ".join(sentences)


def _numbers_in(text):
    # Every number in the text, as a float, ignoring $ , % and +.
    found = set()
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        try:
            found.add(round(float(token.replace(",", "")), 4))
        except ValueError:
            pass
    return found


def check_numbers(explanation, prompt):
    # Numbers that appear in the explanation but not in the prompt.
    # Small counting words like "one paragraph" are not numbers here,
    # but a digit the model wrote on its own (e.g. "3 trades" when
    # the prompt said 2) is caught.
    allowed = _numbers_in(prompt)
    invented = sorted(_numbers_in(explanation) - allowed)
    return invented


def explain_plan(plan, use_llm=True):
    prompt = build_explanation_prompt(plan)

    result = {
        "text": "",
        "prompt": prompt,
        "system_prompt": SYSTEM_PROMPT,
        "mode": "offline",
        "invented_numbers": [],
        "note": ""
    }

    if use_llm:
        try:
            result["text"] = call_llm(
                SYSTEM_PROMPT, prompt, temperature=0.2, max_tokens=400
            )
            result["mode"] = "llm"
        except LLMUnavailable as error:
            result["note"] = str(error)[:200]
    else:
        result["note"] = "LLM turned off"

    if result["mode"] == "offline":
        result["text"] = offline_explanation(plan)

    result["invented_numbers"] = check_numbers(result["text"], prompt)

    return result
