import pandas as pd

from sentiment.config import NEWS_PATH, STOCK_HISTORY_PATH
from sentiment.llm_client import last_model_used, llm_available
from sentiment.news_loader import load_headlines, news_summary
from sentiment.sentiment_scorer import score_all_stocks


def default_decision_date():
    # The decision is made on the last day of price history, the
    # same date Part 1 makes its predictions for.
    history = pd.read_csv(STOCK_HISTORY_PATH, usecols=["Date"])
    return pd.Timestamp(history["Date"].max())


def default_tickers():
    history = pd.read_csv(STOCK_HISTORY_PATH, usecols=["Ticker"])
    return sorted(history["Ticker"].unique())


def run_sentiment_pipeline(
    tickers=None,
    news_path=None,
    decision_date=None,
    use_llm=True,
    progress_callback=None,
    verbose=True,
):
    if news_path is None:
        news_path = NEWS_PATH
    if tickers is None:
        tickers = default_tickers()
    if decision_date is None:
        decision_date = default_decision_date()

    decision_date = pd.Timestamp(decision_date)

    # Stage 1: Load the news source.
    if verbose:
        print("\nLoading news headlines...")
    news = load_headlines(news_path)

    # Stage 2: Decide whether the LLM can be used.
    online = use_llm and llm_available()
    if verbose and use_llm and not online:
        print("No LLM API key found - running in offline mode.")

    # Stage 3: Score each stock's recent headlines.
    if verbose:
        print("Scoring sentiment...")
    sentiment = score_all_stocks(
        list(tickers),
        news,
        decision_date,
        use_llm=online,
        progress_callback=progress_callback
    )

    return {
        "news": news,
        "news_summary": news_summary(news),
        "decision_date": decision_date,
        "llm_used": online,
        "model": last_model_used() if online else None,
        "sentiment": sentiment
    }


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true",
                        help="Turn the LLM off.")
    args = parser.parse_args()

    results = run_sentiment_pipeline(use_llm=not args.offline)
    summary = results["news_summary"]

    print("\n===== NEWS SOURCE =====")
    print("Total headlines:", summary["total_headlines"])
    print("Stocks:", summary["stocks"])
    print("Start:", summary["start"])
    print("End:", summary["end"])
    print(summary["per_stock"].to_string(index=False))

    print("\nDecision date:", results["decision_date"].date())
    print("LLM used:", results["llm_used"],
          f"({results['model']})" if results["model"] else "")

    print("\n===== SENTIMENT SCORES =====")
    print(
        results["sentiment"][
            ["Ticker", "Sentiment_Score", "Sentiment_Label",
             "Headline_Count", "Sentiment_Mode", "Sentiment_Reason"]
        ].to_string(index=False)
    )

    first = results["sentiment"]
    first = first[first["Prompt"] != ""]
    if len(first):
        print("\n===== EXAMPLE PROMPT =====")
        print(first.iloc[0]["Prompt"])

    print("\nSentiment pipeline completed!")
