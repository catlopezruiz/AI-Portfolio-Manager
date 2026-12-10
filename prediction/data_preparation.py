"""Chronological splitting, embargoes, and training-only normalization."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from prediction.stock_features import FEATURE_COLUMNS, PROJECT_DIR


def prepare_data(
    features,
    validation_start="2025-01-01",
    test_start="2026-01-01",
):
    data = features.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data["Label_End_Date"] = pd.to_datetime(data["Label_End_Date"])

    try:
        validation_start = pd.Timestamp(validation_start)
        test_start = pd.Timestamp(test_start)
    except (TypeError, ValueError) as error:
        raise ValueError("Split dates must be valid calendar dates.") from error

    if validation_start >= test_start:
        raise ValueError("Validation must start before testing.")

    labeled = data.dropna(subset=["Forward_Return", "Label_End_Date"])

    # A row is retained only when its complete 20-trading-day label remains
    # on the same side of the next boundary. This creates the embargo gap.
    train = labeled[
        (labeled["Date"] < validation_start)
        & (labeled["Label_End_Date"] < validation_start)
    ].copy()
    validation = labeled[
        (labeled["Date"] >= validation_start)
        & (labeled["Date"] < test_start)
        & (labeled["Label_End_Date"] < test_start)
    ].copy()
    test = labeled[labeled["Date"] >= test_start].copy()

    empty = [
        name
        for name, frame in [
            ("training", train),
            ("validation", validation),
            ("test", test),
        ]
        if frame.empty
    ]
    if empty:
        raise ValueError(
            "The selected dates leave these datasets empty: " + ", ".join(empty)
        )

    X_train_raw = train[FEATURE_COLUMNS].copy()
    X_val_raw = validation[FEATURE_COLUMNS].copy()
    X_test_raw = test[FEATURE_COLUMNS].copy()

    y_train = train["Forward_Return"].to_numpy(dtype=float)
    y_val = validation["Forward_Return"].to_numpy(dtype=float)
    y_test = test["Forward_Return"].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    normalization = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Training_Mean_Raw": scaler.mean_,
            "Training_Std_Raw": scaler.scale_,
            "Training_Mean_Scaled": np.mean(X_train, axis=0),
            "Training_Std_Scaled": np.std(X_train, axis=0),
        }
    )

    split_rows = []
    for name, frame in [
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        split_rows.append(
            {
                "Dataset": name,
                "Rows": len(frame),
                "Feature_Start": frame["Date"].min(),
                "Feature_End": frame["Date"].max(),
                "First_Label_End": frame["Label_End_Date"].min(),
                "Last_Label_End": frame["Label_End_Date"].max(),
            }
        )

    return {
        "train": train,
        "validation": validation,
        "test": test,
        "X_train_raw": X_train_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
        "normalization_summary": normalization,
        "split_summary": pd.DataFrame(split_rows),
        "validation_start": validation_start,
        "test_start": test_start,
    }


if __name__ == "__main__":
    path = PROJECT_DIR / "data" / "stock_features.csv"
    prepared = prepare_data(pd.read_csv(path))
    print("\nDATE SPLITS AND EMBARGO")
    print(prepared["split_summary"].to_string(index=False))
    print("\nTRAINING-ONLY NORMALIZATION")
    print(prepared["normalization_summary"].to_string(index=False))
