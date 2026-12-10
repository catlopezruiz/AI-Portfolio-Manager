"""Combine expected-return predictions and news sentiment for ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd

PREDICTION_COLUMNS = {
    "Ticker",
    "Date",
    "Latest_Price",
    "Predicted_Return",
}

SENTIMENT_COLUMNS = {
    "Ticker",
    "Sentiment_Score",
    "Sentiment_Reason",
}


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _return_score(values: pd.Series) -> pd.Series:
    """Scale the candidate return range to [-1, 1] without changing order."""
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    low = float(numeric.min())
    high = float(numeric.max())

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Predicted returns must be finite numbers.")
    if np.isclose(high, low):
        return pd.Series(np.zeros(len(numeric)), index=numeric.index)

    return (2.0 * (numeric - low) / (high - low)) - 1.0


def rank_stocks(
    predictions: pd.DataFrame,
    sentiment: pd.DataFrame,
    sentiment_weight: float = 0.20,
    top_n: int = 4,
) -> pd.DataFrame:
    """Return one ranked row per stock.

    Expected returns are scaled across the candidate set to [-1, 1], matching
    the LLM sentiment range. The final score is a transparent weighted blend::

        (1 - sentiment_weight) * Return_Score
        + sentiment_weight * Sentiment_Score

    ``Rank_Without_Sentiment`` and ``Rank_Change`` provide the walkthrough's
    required sentiment-zero ablation. A positive rank change means sentiment
    moved a stock closer to rank 1.
    """
    _require_columns(predictions, PREDICTION_COLUMNS, "Predictions")
    _require_columns(sentiment, SENTIMENT_COLUMNS, "Sentiment results")

    try:
        weight = float(sentiment_weight)
    except (TypeError, ValueError) as error:
        raise ValueError("Sentiment weight must be a number from 0 to 1.") from error

    if not 0.0 <= weight <= 1.0:
        raise ValueError("Sentiment weight must be between 0 and 1.")
    if isinstance(top_n, bool) or int(top_n) != top_n or int(top_n) < 1:
        raise ValueError("Number of stocks must be a positive integer.")
    top_n = int(top_n)

    if predictions.empty:
        raise ValueError("No stock predictions are available to rank.")
    if predictions["Ticker"].duplicated().any():
        raise ValueError("Predictions must contain one row per ticker.")
    if sentiment["Ticker"].duplicated().any():
        raise ValueError("Sentiment results must contain one row per ticker.")
    if top_n > len(predictions):
        raise ValueError(
            f"Cannot pick {top_n} stocks from {len(predictions)} candidates."
        )

    ranked = predictions.copy()
    sentiment_columns = [
        column
        for column in [
            "Ticker",
            "Sentiment_Score",
            "Sentiment_Label",
            "Sentiment_Reason",
            "Headline_Count",
            "Sentiment_Mode",
            "Note",
            "Headlines",
            "Prompt",
            "Raw_Response",
        ]
        if column in sentiment.columns
    ]
    ranked = ranked.merge(
        sentiment[sentiment_columns],
        on="Ticker",
        how="left",
        validate="one_to_one",
    )

    ranked["Sentiment_Score"] = pd.to_numeric(
        ranked["Sentiment_Score"], errors="coerce"
    ).fillna(0.0).clip(-1.0, 1.0)
    ranked["Sentiment_Reason"] = ranked["Sentiment_Reason"].fillna(
        "no sentiment result"
    )
    if "Sentiment_Label" in ranked:
        ranked["Sentiment_Label"] = ranked["Sentiment_Label"].fillna("neutral")
    if "Sentiment_Mode" in ranked:
        ranked["Sentiment_Mode"] = ranked["Sentiment_Mode"].fillna("offline")
    if "Headline_Count" in ranked:
        ranked["Headline_Count"] = ranked["Headline_Count"].fillna(0).astype(int)

    ranked["Return_Score"] = _return_score(ranked["Predicted_Return"])
    ranked["Final_Score_Without_Sentiment"] = ranked["Return_Score"]
    ranked["Final_Score"] = (
        (1.0 - weight) * ranked["Return_Score"]
        + weight * ranked["Sentiment_Score"]
    )

    no_sentiment_order = ranked.sort_values(
        ["Final_Score_Without_Sentiment", "Predicted_Return", "Ticker"],
        ascending=[False, False, True],
        kind="stable",
    )
    ticker_ranks = {
        ticker: rank
        for rank, ticker in enumerate(no_sentiment_order["Ticker"], start=1)
    }

    ranked = ranked.sort_values(
        ["Final_Score", "Predicted_Return", "Ticker"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranked["Rank_With_Sentiment"] = np.arange(1, len(ranked) + 1)
    ranked["Rank_Without_Sentiment"] = ranked["Ticker"].map(ticker_ranks).astype(int)
    ranked["Rank_Change"] = (
        ranked["Rank_Without_Sentiment"] - ranked["Rank_With_Sentiment"]
    )
    ranked["Selected"] = ranked["Rank_With_Sentiment"] <= top_n
    ranked["Sentiment_Weight"] = weight

    return ranked
