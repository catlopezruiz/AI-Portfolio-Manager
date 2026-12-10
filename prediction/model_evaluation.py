"""Honest held-out comparison of baselines, the A2 forest, and the ANN."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from prediction.data_preparation import prepare_data
from prediction.neural_network import train_neural_network
from prediction.random_forest_model import train_baseline, train_random_forest
from prediction.stock_features import FEATURE_COLUMNS, PROJECT_DIR


def evaluate_models(prepared, neural_model):
    test = prepared["test"]
    X_test_raw = test[FEATURE_COLUMNS]
    X_test_scaled = prepared["X_test"]
    y_test = prepared["y_test"]
    y_direction = test["Target"].astype(int)

    forest = train_random_forest(prepared)
    baseline = train_baseline(prepared)

    forest_predictions = forest.predict(X_test_raw)
    baseline_predictions = baseline.predict(X_test_raw)
    neural_predictions = neural_model.predict(X_test_scaled)
    neural_direction = (neural_predictions > 0).astype(int)

    mean_return = float(np.mean(prepared["y_train"]))
    numerical_baseline = np.full(len(y_test), mean_return)
    numerical_direction = (numerical_baseline > 0).astype(int)

    def regression_row(name, predictions, direction, notes):
        mse = mean_squared_error(y_test, predictions)
        return {
            "Model": name,
            "Task": "continuous return",
            "Directional Accuracy": accuracy_score(y_direction, direction),
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(y_test, predictions),
            "Notes": notes,
        }

    results = [
        {
            "Model": "Majority Class Baseline",
            "Task": "direction",
            "Directional Accuracy": accuracy_score(y_direction, baseline_predictions),
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "Notes": "Assignment 2 classification baseline",
        },
        regression_row(
            "Mean Return Baseline",
            numerical_baseline,
            numerical_direction,
            "Predicts the training-set mean return",
        ),
        {
            "Model": "Assignment 2 Random Forest",
            "Task": "direction",
            "Directional Accuracy": accuracy_score(y_direction, forest_predictions),
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "Notes": "Original classifier; regression metrics do not apply",
        },
        regression_row(
            "Feed-forward ANN",
            neural_predictions,
            neural_direction,
            "Six leakage-safe price/volume features",
        ),
    ]

    return pd.DataFrame(results)


if __name__ == "__main__":
    features = pd.read_csv(PROJECT_DIR / "data" / "stock_features.csv")
    prepared = prepare_data(features)
    neural_model, _, _ = train_neural_network(prepared)
    print(evaluate_models(prepared, neural_model).to_string(index=False, na_rep="N/A"))
