"""Generate one expected-return estimate per candidate stock."""


from prediction.stock_features import FEATURE_COLUMNS


def predict_stocks(features, model, scaler):
    latest = (
        features.sort_values(["Ticker", "Date"])
        .groupby("Ticker", as_index=False, group_keys=False)
        .tail(1)
        .copy()
    )
    if latest.empty:
        raise ValueError("No feature rows are available for prediction.")

    X_latest = scaler.transform(latest[FEATURE_COLUMNS])
    latest["Predicted_Return"] = model.predict(X_latest)
    latest["Predicted_Return_Percent"] = latest["Predicted_Return"] * 100.0

    predictions = latest[
        [
            "Ticker",
            "Date",
            "Close",
            "Predicted_Return",
            "Predicted_Return_Percent",
        ]
    ].rename(columns={"Close": "Latest_Price"})

    return predictions.sort_values(
        ["Predicted_Return", "Ticker"], ascending=[False, True]
    ).reset_index(drop=True)
