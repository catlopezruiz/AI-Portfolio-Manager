"""Integrated prediction, sentiment, portfolio, planning, and explanation flow."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from planning.trade_planner import plan_trades
from portfolio.allocation import allocate_equal_weight
from portfolio.ranking import rank_stocks
from prediction.pipeline import run_prediction_pipeline
from prediction.stock_features import PROJECT_DIR
from sentiment.explainer import explain_plan
from sentiment.pipeline import run_sentiment_pipeline

StageCallback = Callable[[str, str, float], None]


def parse_hidden_layers(value) -> tuple[int, ...]:
    if isinstance(value, (tuple, list)):
        parts = value
    else:
        parts = [part.strip() for part in str(value).split(",") if part.strip()]
    try:
        layers = tuple(int(part) for part in parts)
    except (TypeError, ValueError) as error:
        raise ValueError("Hidden layers must look like 32,16.") from error
    if not layers or any(layer < 1 for layer in layers):
        raise ValueError("Hidden layers must be positive whole numbers.")
    return layers


def _stage(callback, name, message, progress):
    if callback is not None:
        callback(name, message, progress)


def _ablation_summary(ranked: pd.DataFrame, top_n: int) -> pd.DataFrame:
    with_sentiment = ranked.nsmallest(top_n, "Rank_With_Sentiment")
    without_sentiment = ranked.nsmallest(top_n, "Rank_Without_Sentiment")
    return pd.DataFrame(
        [
            {
                "Run": "Sentiment enabled",
                "Selected_Tickers": ", ".join(with_sentiment["Ticker"]),
                "Average_Predicted_Return": with_sentiment["Predicted_Return"].mean(),
                "Average_Sentiment": with_sentiment["Sentiment_Score"].mean(),
            },
            {
                "Run": "Sentiment zeroed out",
                "Selected_Tickers": ", ".join(without_sentiment["Ticker"]),
                "Average_Predicted_Return": without_sentiment["Predicted_Return"].mean(),
                "Average_Sentiment": 0.0,
            },
        ]
    )


def run_full_pipeline(
    price_path=None,
    news_path=None,
    validation_start="2025-01-01",
    test_start="2026-01-01",
    hidden_layers=(32, 16),
    learning_rate=0.001,
    epochs=100,
    patience=15,
    sentiment_weight=0.20,
    top_n=4,
    cash=25000.0,
    fee=5.0,
    use_llm=False,
    training_callback=None,
    sentiment_callback=None,
    stage_callback: StageCallback | None = None,
    verbose=True,
):
    """Run every required stage and return all display-ready results."""
    hidden_layers = parse_hidden_layers(hidden_layers)
    top_n = int(top_n)

    _stage(stage_callback, "prediction", "Loading prices and training models", 0.05)
    prediction = run_prediction_pipeline(
        file_path=price_path,
        validation_start=validation_start,
        test_start=test_start,
        hidden_layers=hidden_layers,
        learning_rate=learning_rate,
        epochs=epochs,
        patience=patience,
        progress_callback=training_callback,
        verbose=verbose,
    )

    predictions = prediction["predictions"]
    decision_date = pd.Timestamp(predictions["Date"].max())

    _stage(stage_callback, "sentiment", "Reading and scoring recent headlines", 0.48)
    sentiment_result = run_sentiment_pipeline(
        tickers=predictions["Ticker"].tolist(),
        news_path=news_path,
        decision_date=decision_date,
        use_llm=use_llm,
        progress_callback=sentiment_callback,
        verbose=verbose,
    )

    _stage(stage_callback, "ranking", "Combining returns and sentiment", 0.68)
    ranked = rank_stocks(
        predictions,
        sentiment_result["sentiment"],
        sentiment_weight=sentiment_weight,
        top_n=top_n,
    )
    ablation = _ablation_summary(ranked, top_n)

    _stage(stage_callback, "portfolio", "Allocating equal-dollar whole shares", 0.77)
    allocation = allocate_equal_weight(
        ranked,
        cash=cash,
        fee_per_trade=fee,
        top_n=top_n,
    )
    portfolio = allocation["portfolio"]

    _stage(stage_callback, "planning", "Finding the cheapest legal trade order", 0.85)
    prices = dict(zip(predictions["Ticker"], predictions["Latest_Price"]))
    target_holdings = dict(zip(portfolio["Ticker"], portfolio["Shares"]))
    trade_plan = plan_trades(
        current_holdings={},
        target_holdings=target_holdings,
        prices=prices,
        starting_cash=cash,
        fee_per_trade=fee,
    )

    _stage(stage_callback, "explanation", "Writing the plan explanation", 0.94)
    explanation_input = {
        "decision_date": decision_date,
        "cash": float(cash),
        "fee": float(fee),
        "holdings": portfolio,
        "trades": trade_plan["trades"],
        "total_fee": trade_plan["total_fee"],
        "cash_left": trade_plan["cash_left"],
    }
    explanation = explain_plan(explanation_input, use_llm=use_llm)

    if abs(trade_plan["cash_left"] - allocation["cash_left"]) > 0.011:
        raise RuntimeError("Allocation and planner cash balances disagree.")

    _stage(stage_callback, "complete", "Pipeline completed", 1.0)
    return {
        "settings": {
            "price_path": str(price_path or PROJECT_DIR / "data" / "stock_history.csv"),
            "news_path": str(news_path or PROJECT_DIR / "data" / "news_headlines.csv"),
            "validation_start": str(validation_start),
            "test_start": str(test_start),
            "hidden_layers": hidden_layers,
            "learning_rate": float(learning_rate),
            "epochs": int(epochs),
            "patience": int(patience),
            "sentiment_weight": float(sentiment_weight),
            "top_n": top_n,
            "cash": float(cash),
            "fee": float(fee),
            "use_llm": bool(use_llm),
        },
        "decision_date": decision_date,
        "prediction": prediction,
        "sentiment": sentiment_result,
        "ranked_stocks": ranked,
        "sentiment_ablation": ablation,
        "allocation": allocation,
        "portfolio": portfolio,
        "trade_plan": trade_plan,
        "explanation": explanation,
    }


def export_results(results: dict, output_dir) -> Path:
    """Write the display tables and explanation to a reviewable folder."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    prediction = results["prediction"]
    prediction["model_comparison"].to_csv(output / "model_comparison.csv", index=False)
    prediction["prepared_data"]["split_summary"].to_csv(
        output / "date_splits.csv", index=False
    )
    prediction["prepared_data"]["normalization_summary"].to_csv(
        output / "normalization.csv", index=False
    )
    results["ranked_stocks"].drop(
        columns=["Headlines", "Prompt", "Raw_Response"], errors="ignore"
    ).to_csv(output / "predictions_and_sentiment.csv", index=False)
    results["sentiment_ablation"].to_csv(
        output / "sentiment_ablation.csv", index=False
    )
    results["portfolio"].to_csv(output / "goal_portfolio.csv", index=False)
    results["trade_plan"]["trades"].to_csv(output / "trade_plan.csv", index=False)

    explanation = results["explanation"]
    (output / "explanation.txt").write_text(explanation["text"], encoding="utf-8")
    (output / "explanation_prompt.txt").write_text(
        explanation["prompt"], encoding="utf-8"
    )

    summary = {
        "decision_date": str(pd.Timestamp(results["decision_date"]).date()),
        "settings": results["settings"],
        "best_epoch": prediction["best_epoch"],
        "stopped_epoch": prediction["stopped_epoch"],
        "total_fee": results["trade_plan"]["total_fee"],
        "cash_left": results["trade_plan"]["cash_left"],
        "explanation_mode": explanation["mode"],
        "invented_numbers": explanation["invented_numbers"],
    }
    (output / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description="Run the complete stock-trader pipeline.")
    parser.add_argument("--prices", default=None)
    parser.add_argument("--news", default=None)
    parser.add_argument("--validation-start", default="2025-01-01")
    parser.add_argument("--test-start", default="2026-01-01")
    parser.add_argument("--hidden-layers", default="32,16")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--sentiment-weight", type=float, default=0.20)
    parser.add_argument("--top-n", type=int, default=4)
    parser.add_argument("--cash", type=float, default=25000.0)
    parser.add_argument("--fee", type=float, default=5.0)
    parser.add_argument("--llm", action="store_true", help="Use the configured LLM.")
    parser.add_argument("--output", default="output/latest_run")
    args = parser.parse_args()

    results = run_full_pipeline(
        price_path=args.prices,
        news_path=args.news,
        validation_start=args.validation_start,
        test_start=args.test_start,
        hidden_layers=args.hidden_layers,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        sentiment_weight=args.sentiment_weight,
        top_n=args.top_n,
        cash=args.cash,
        fee=args.fee,
        use_llm=args.llm,
    )
    output = export_results(results, args.output)

    print("\n===== MODEL COMPARISON =====")
    print(results["prediction"]["model_comparison"].to_string(index=False, na_rep="N/A"))
    print("\n===== PREDICTIONS AND SENTIMENT =====")
    columns = [
        "Ticker", "Predicted_Return", "Sentiment_Score", "Final_Score",
        "Rank_With_Sentiment", "Rank_Without_Sentiment", "Sentiment_Reason",
    ]
    print(results["ranked_stocks"][columns].to_string(index=False))
    print("\n===== GOAL PORTFOLIO =====")
    print(results["portfolio"].to_string(index=False))
    print("\n===== TRADE PLAN =====")
    print(results["trade_plan"]["trades"].to_string(index=False))
    print("\n===== EXPLANATION =====")
    print(results["explanation"]["text"])
    print("\nExported to:", output.resolve())


if __name__ == "__main__":
    main()
