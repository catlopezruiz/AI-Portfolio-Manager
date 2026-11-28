import pandas as pd

from prediction.stock_features import (
    FEATURE_COLUMNS,
    PROJECT_DIR
)

from prediction.data_preparation import prepare_data
from prediction.neural_network import train_neural_network


def predict_stocks(features, model, scaler):

    # Get the most recent available row for each stock.
    latest = (
        features.sort_values(["Ticker", "Date"])
        .groupby("Ticker")
        .tail(1)
        .copy()
    )

    # Normalize using the original training statistics.
    X_latest = scaler.transform(
        latest[FEATURE_COLUMNS]
    )

    # Predict returns over the next 20 trading days.
    latest["Predicted_Return"] = model.predict(
        X_latest
    )

    # Convert decimal returns into percentages.
    latest["Predicted_Return_Percent"] = (
        latest["Predicted_Return"] * 100
    )

    predictions = latest[
        [
            "Ticker",
            "Date",
            "Close",
            "Predicted_Return",
            "Predicted_Return_Percent"
        ]
    ].copy()

    predictions = predictions.rename(
        columns={"Close": "Latest_Price"}
    )

    predictions = predictions.sort_values(
        "Predicted_Return",
        ascending=False
    ).reset_index(drop=True)

    return predictions


if __name__ == "__main__":

    path = (
        PROJECT_DIR / "data" / "stock_features.csv"
    )

    features = pd.read_csv(path)
    features["Date"] = pd.to_datetime(features["Date"])

    prepared = prepare_data(features)

    model, training_loss, validation_loss = (
        train_neural_network(prepared)
    )

    predictions = predict_stocks(
        features,
        model,
        prepared["scaler"]
    )

    print("\n===== STOCK RETURN PREDICTIONS =====\n")

    display = predictions.copy()

    display["Predicted_Return_Percent"] = (
        display["Predicted_Return_Percent"]
        .map(lambda value: f"{value:+.2f}%")
    )

    print(display.to_string(index=False))

    output_path = (
        PROJECT_DIR / "data" / "stock_predictions.csv"
    )

    predictions.to_csv(output_path, index=False)

    print("\nPredictions saved to:", output_path)
