import pandas as pd

from sentiment.config import (
    NEWS_PATH,
    LOOKBACK_DAYS,
    MAX_HEADLINES
)

NEWS_COLUMNS = ["Ticker", "Published", "Headline", "Source"]


def load_headlines(file_path=None):
    # Load the news file: one row per headline.
    # Columns: Ticker, Published (UTC timestamp), Headline, Source.
    if file_path is None:
        file_path = NEWS_PATH

    news = pd.read_csv(file_path)

    missing = [c for c in ["Ticker", "Published", "Headline"]
               if c not in news.columns]
    if missing:
        raise ValueError(
            f"News file is missing columns: {missing}"
        )

    if "Source" not in news.columns:
        news["Source"] = ""

    news["Published"] = pd.to_datetime(
        news["Published"], utc=True
    ).dt.tz_localize(None)

    news["Headline"] = news["Headline"].astype(str).str.strip()
    news = news[news["Headline"] != ""]

    news = news.drop_duplicates(subset=["Ticker", "Headline"])

    return news[NEWS_COLUMNS].sort_values(
        ["Ticker", "Published"]
    ).reset_index(drop=True)


def headlines_before(news, ticker, decision_date,
                     lookback_days=LOOKBACK_DAYS,
                     max_headlines=MAX_HEADLINES):
    # Return the most recent headlines for one stock that were
    # published STRICTLY BEFORE the decision date. A headline from
    # the decision day itself is already the future.
    decision_date = pd.Timestamp(decision_date).normalize()
    window_start = decision_date - pd.Timedelta(days=lookback_days)

    rows = news[
        (news["Ticker"] == ticker)
        & (news["Published"] < decision_date)
        & (news["Published"] >= window_start)
    ]

    rows = rows.sort_values("Published", ascending=False)
    rows = rows.head(max_headlines)

    # Guard against news from the future leaking into the prompt.
    assert (rows["Published"] < decision_date).all(), \
        "A headline from on or after the decision date was selected."

    return rows.reset_index(drop=True)


def news_summary(news):
    # Basic info about the news source, for display in the GUI.
    per_stock = (
        news.groupby("Ticker")
        .agg(
            Headlines=("Headline", "count"),
            First=("Published", "min"),
            Last=("Published", "max")
        )
        .reset_index()
    )

    return {
        "total_headlines": len(news),
        "stocks": news["Ticker"].nunique(),
        "start": news["Published"].min(),
        "end": news["Published"].max(),
        "per_stock": per_stock
    }
