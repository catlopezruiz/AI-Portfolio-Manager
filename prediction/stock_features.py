
import pandas as pd
import numpy as np
from pathlib import Path

FEATURE_COLUMNS = [
    "Return_5",
    "Return_20",
    "Price_MA50",
    "MA20_MA50",
    "Volume_Ratio",
    "Volatility_20"
]

FORWARD_DAYS = 20

PROJECT_DIR = Path(__file__).resolve().parent.parent


def build_features(data):
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Ticker", "Date"])

    all_stocks = []

    for ticker, stock in data.groupby("Ticker"):
        stock = stock.copy()

        # Use past data only to prevent data leakage.
        past_close = stock["Close"].shift(1)
        past_volume = stock["Volume"].shift(1)

        ma20 = past_close.rolling(20).mean()
        ma50 = past_close.rolling(50).mean()

        stock["Return_5"] = past_close.pct_change(5)
        stock["Return_20"] = past_close.pct_change(20)

        stock["Price_MA50"] = past_close / ma50
        stock["MA20_MA50"] = ma20 / ma50

        stock["Volume_Ratio"] = (
            past_volume / past_volume.rolling(20).mean()
        )

        stock["Volatility_20"] = (
            past_close.pct_change().rolling(20).std()
        )

        # Price 20 trading days into the future.
        future_close = stock["Close"].shift(-FORWARD_DAYS)

        # Continuous target for the neural network.
        stock["Forward_Return"] = (
            future_close / stock["Close"]
        ) - 1

        # Original classification target for Random Forest.
        stock["Target"] = np.where(
            future_close.notna(),
            (future_close > stock["Close"]).astype(int),
            np.nan
        )

        # Record when each forward-return label ends.
        # Used later to prevent leakage between datasets.
        stock["Label_End_Date"] = (
            stock["Date"].shift(-FORWARD_DAYS)
        )

        all_stocks.append(stock)

    result = pd.concat(all_stocks, ignore_index=True)

    result = result.replace(
        [np.inf, -np.inf], np.nan
    )

    # Preserve recent rows without labels for prediction.
    result = result.dropna(subset=FEATURE_COLUMNS)

    return result.reset_index(drop=True)


if __name__ == "__main__":
    input_path = PROJECT_DIR / "data" / "stock_history.csv"
    output_path = PROJECT_DIR / "data" / "stock_features.csv"

    data = pd.read_csv(input_path)
    features = build_features(data)

    features.to_csv(output_path, index=False)

    print("Feature calculation complete!")
    print("Total rows:", len(features))
    print("Stocks:", features["Ticker"].nunique())

    print("\nDate range:")
    print("Start:", features["Date"].min())
    print("End:", features["Date"].max())

    print("\nRows with forward-return labels:")
    print(features["Forward_Return"].notna().sum())

    print("\nSample data:")
    print(
        features[
            ["Date", "Ticker", "Close",
             "Forward_Return", "Target"]
        ].head(10).to_string(index=False)
    )

    print("\nSaved as:", output_path)
