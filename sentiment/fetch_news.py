"""
Download real, dated headlines from Finnhub and save them to
data/news_headlines.csv.

This only needs to be run once by a team member who has a free
Finnhub key (https://finnhub.io). The app itself only reads the
saved CSV, so graders do not need a Finnhub key.

Usage:
    py -m sentiment.fetch_news
    py -m sentiment.fetch_news --days 30

Finnhub returns at most about 250 headlines per request, so news is
downloaded one day at a time to cover the whole period.
"""

import argparse
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from sentiment.config import (
    NEWS_PATH,
    STOCK_HISTORY_PATH,
    get_setting
)

FINNHUB_URL = "https://finnhub.io/api/v1/company-news"


def fetch_company_news(ticker, start, end, api_key):
    response = requests.get(
        FINNHUB_URL,
        params={
            "symbol": ticker,
            "from": start.strftime("%Y-%m-%d"),
            "to": end.strftime("%Y-%m-%d"),
            "token": api_key
        },
        timeout=30
    )
    response.raise_for_status()

    rows = []
    for item in response.json():
        headline = (item.get("headline") or "").strip()
        timestamp = item.get("datetime")

        if not headline or not timestamp:
            continue

        published = datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        )

        rows.append({
            "Ticker": ticker,
            "Published": published.strftime("%Y-%m-%d %H:%M:%S"),
            "Headline": headline,
            "Source": item.get("source", "")
        })

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--days", type=int, default=14,
        help="How many days of news before the last price date."
    )
    parser.add_argument(
        "--end", default=None,
        help="Last date to download (default: last price date)."
    )
    args = parser.parse_args()

    api_key = get_setting("FINNHUB_API_KEY")
    if not api_key:
        raise SystemExit(
            "FINNHUB_API_KEY is not set. Add it to the .env file "
            "in the project folder (see README)."
        )

    history = pd.read_csv(STOCK_HISTORY_PATH)
    tickers = sorted(history["Ticker"].unique())

    end = pd.Timestamp(args.end or history["Date"].max())
    start = end - pd.Timedelta(days=args.days)

    print(f"Downloading news from {start.date()} to {end.date()}")

    days = pd.date_range(start, end, freq="D")

    all_rows = []
    for ticker in tickers:
        count = 0
        for day in days:
            rows = fetch_company_news(ticker, day, day, api_key)
            all_rows.extend(rows)
            count += len(rows)

            # Free plan allows 60 calls a minute.
            time.sleep(1.1)

        print(f"  {ticker}: {count} headlines")

    news = pd.DataFrame(
        all_rows,
        columns=["Ticker", "Published", "Headline", "Source"]
    )
    news = news.drop_duplicates(subset=["Ticker", "Headline"])
    news = news.sort_values(["Ticker", "Published"])

    news.to_csv(NEWS_PATH, index=False)

    print("\nTotal headlines:", len(news))
    print("Saved to:", NEWS_PATH)


if __name__ == "__main__":
    main()
