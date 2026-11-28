
import pandas as pd
from sklearn.preprocessing import StandardScaler

from prediction.stock_features import (
    FEATURE_COLUMNS,
    PROJECT_DIR
)


def prepare_data(
    features,
    validation_start="2025-01-01",
    test_start="2026-01-01"
):
    data = features.copy()

    data["Date"] = pd.to_datetime(data["Date"])
    data["Label_End_Date"] = pd.to_datetime(
        data["Label_End_Date"]
    )

    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)

    if validation_start >= test_start:
        raise ValueError(
            "Validation must start before testing."
        )

    # Only labeled rows can be used for training
    # and model evaluation.
    labeled = data.dropna(
        subset=["Forward_Return", "Label_End_Date"]
    )

    # Training set with boundary embargo.
    train = labeled[
        (labeled["Date"] < validation_start) &
        (labeled["Label_End_Date"] < validation_start)
    ].copy()

    # Validation set with boundary embargo.
    validation = labeled[
        (labeled["Date"] >= validation_start) &
        (labeled["Date"] < test_start) &
        (labeled["Label_End_Date"] < test_start)
    ].copy()

    # Testing set.
    test = labeled[
        labeled["Date"] >= test_start
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "One or more datasets are empty."
        )

    # Separate features and labels.
    X_train = train[FEATURE_COLUMNS]
    X_val = validation[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]

    y_train = train["Forward_Return"].to_numpy()
    y_val = validation["Forward_Return"].to_numpy()
    y_test = test["Forward_Return"].to_numpy()

    # Learn normalization statistics from
    # training data only.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return {
        "train": train,
        "validation": validation,
        "test": test,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler
    }


if __name__ == "__main__":
    path = PROJECT_DIR / "data" / "stock_features.csv"

    features = pd.read_csv(path)

    prepared = prepare_data(features)

    print("Data preparation complete!")

    for name in ["train", "validation", "test"]:
        dataset = prepared[name]

        print(f"\n{name.upper()} SET")
        print("Rows:", len(dataset))
        print("Start:", dataset["Date"].min())
        print("End:", dataset["Date"].max())
        print(
            "Last label date:",
            dataset["Label_End_Date"].max()
        )

    print("\nNORMALIZATION RESULTS")

    print(
        "Training feature means:",
        prepared["X_train"].mean(axis=0).round(6)
    )

    print(
        "Training feature standard deviations:",
        prepared["X_train"].std(axis=0).round(6)
    )

    print("\nData is ready for neural network training!")
