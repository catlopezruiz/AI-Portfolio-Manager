"""Price-history validation and leakage-safe feature engineering."""

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "Return_5",
    "Return_20",
    "Price_MA50",
    "MA20_MA50",
    "Volume_Ratio",
    "Volatility_20",
]

FORWARD_DAYS = 20
REQUIRED_PRICE_COLUMNS = ["Date", "Ticker", "Close", "Volume"]
PROJECT_DIR = Path(__file__).resolve().parent.parent


def load_price_history(file_path):
    """Load and validate the four-column price-history input."""
    data = pd.read_csv(file_path)
    missing = [column for column in REQUIRED_PRICE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Price history is missing columns: {missing}")

    data = data[REQUIRED_PRICE_COLUMNS].copy()
    try:
        data["Date"] = pd.to_datetime(data["Date"], errors="raise")
        data["Close"] = pd.to_numeric(data["Close"], errors="raise")
        data["Volume"] = pd.to_numeric(data["Volume"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Price history contains an invalid date or number: {error}") from error

    data["Ticker"] = data["Ticker"].astype(str).str.strip().str.upper()
    if data.empty:
        raise ValueError("Price history is empty.")
    if (data["Ticker"] == "").any():
        raise ValueError("Price history contains a blank ticker.")
    if data[REQUIRED_PRICE_COLUMNS].isna().any().any():
        raise ValueError("Price history contains missing values.")
    if (data["Close"] <= 0).any():
        raise ValueError("Every closing price must be greater than zero.")
    if (data["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
    if data.duplicated(["Ticker", "Date"]).any():
        duplicates = int(data.duplicated(["Ticker", "Date"]).sum())
        raise ValueError(
            f"Price history contains {duplicates} duplicate ticker/date rows."
        )

    counts = data.groupby("Ticker").size()
    too_short = counts[counts < 71]
    if not too_short.empty:
        names = ", ".join(too_short.index.astype(str))
        raise ValueError(
            "Each stock needs at least 71 rows for 50-day features and a "
            f"20-day label. Too little history for: {names}."
        )

    return data.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def price_summary(data):
    dates = pd.to_datetime(data["Date"])
    per_stock = (
        data.assign(Date=dates)
        .groupby("Ticker")
        .agg(Rows=("Date", "size"), First=("Date", "min"), Last=("Date", "max"))
        .reset_index()
    )
    return {
        "rows": len(data),
        "stocks": data["Ticker"].nunique(),
        "start": dates.min(),
        "end": dates.max(),
        "per_stock": per_stock,
    }


def build_features(data):
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Ticker", "Date"])

    all_stocks = []

    for ticker, stock in data.groupby("Ticker"):
        stock = stock.copy()

        # Every input window ends one trading day before the decision date.
        past_close = stock["Close"].shift(1)
        past_volume = stock["Volume"].shift(1)

        ma20 = past_close.rolling(20).mean()
        ma50 = past_close.rolling(50).mean()

        stock["Return_5"] = past_close.pct_change(5, fill_method=None)
        stock["Return_20"] = past_close.pct_change(20, fill_method=None)
        stock["Price_MA50"] = past_close / ma50
        stock["MA20_MA50"] = ma20 / ma50
        stock["Volume_Ratio"] = past_volume / past_volume.rolling(20).mean()
        stock["Volatility_20"] = (
            past_close.pct_change(fill_method=None).rolling(20).std()
        )

        future_close = stock["Close"].shift(-FORWARD_DAYS)
        stock["Forward_Return"] = (future_close / stock["Close"]) - 1
        stock["Target"] = np.where(
            future_close.notna(),
            (future_close > stock["Close"]).astype(int),
            np.nan,
        )
        stock["Label_End_Date"] = stock["Date"].shift(-FORWARD_DAYS)
        all_stocks.append(stock)

    result = pd.concat(all_stocks, ignore_index=True)
    result = result.replace([np.inf, -np.inf], np.nan)

    # Keep the recent unlabeled rows because they are used for live predictions.
    result = result.dropna(subset=FEATURE_COLUMNS)
    return result.reset_index(drop=True)


if __name__ == "__main__":
    input_path = PROJECT_DIR / "data" / "stock_history.csv"
    output_path = PROJECT_DIR / "data" / "stock_features.csv"

    history = load_price_history(input_path)
    features = build_features(history)
    features.to_csv(output_path, index=False)

    print("Feature calculation complete!")
    print("Total rows:", len(features))
    print("Stocks:", features["Ticker"].nunique())
    print("Start:", features["Date"].min())
    print("End:", features["Date"].max())
    print("Rows with labels:", features["Forward_Return"].notna().sum())
    print("Saved as:", output_path)
