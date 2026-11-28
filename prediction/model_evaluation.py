import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error
)

from prediction.stock_features import (
    FEATURE_COLUMNS,
    PROJECT_DIR
)

from prediction.data_preparation import prepare_data

from prediction.neural_network import train_neural_network

from prediction.random_forest_model import (
    train_random_forest,
    train_baseline
)


def evaluate_models(prepared, neural_model):

    test = prepared["test"]

    X_test_raw = test[FEATURE_COLUMNS]
    X_test_scaled = prepared["X_test"]

    y_test = prepared["y_test"]
    y_direction = test["Target"].astype(int)

    # Train the original Random Forest.
    forest = train_random_forest(prepared)

    # Train the classification baseline.
    baseline = train_baseline(prepared)

    # Generate predictions.
    forest_predictions = forest.predict(X_test_raw)

    baseline_predictions = baseline.predict(
        X_test_raw
    )

    neural_predictions = neural_model.predict(
        X_test_scaled
    )

    # Convert numerical returns into directions.
    neural_direction = (
        neural_predictions > 0
    ).astype(int)

    # Numerical baseline: mean training return.
    mean_return = prepared["y_train"].mean()

    numerical_baseline = np.full(
        len(y_test),
        mean_return
    )

    numerical_direction = (
        numerical_baseline > 0
    ).astype(int)

    # Build model comparison table.
    results = pd.DataFrame([
        {
            "Model": "Majority Class Baseline",
            "Directional Accuracy": accuracy_score(
                y_direction, baseline_predictions
            ),
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan
        },
        {
            "Model": "Mean Return Baseline",
            "Directional Accuracy": accuracy_score(
                y_direction, numerical_direction
            ),
            "MAE": mean_absolute_error(
                y_test, numerical_baseline
            ),
            "MSE": mean_squared_error(
                y_test, numerical_baseline
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, numerical_baseline
                )
            )
        },
        {
            "Model": "Random Forest",
            "Directional Accuracy": accuracy_score(
                y_direction, forest_predictions
            ),
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan
        },
        {
            "Model": "Neural Network",
            "Directional Accuracy": accuracy_score(
                y_direction, neural_direction
            ),
            "MAE": mean_absolute_error(
                y_test, neural_predictions
            ),
            "MSE": mean_squared_error(
                y_test, neural_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_test, neural_predictions
                )
            )
        }
    ])

    return results


if __name__ == "__main__":

    path = PROJECT_DIR / "data" / "stock_features.csv"

    features = pd.read_csv(path)

    prepared = prepare_data(features)

    neural_model, training_loss, validation_loss = (
        train_neural_network(prepared)
    )

    results = evaluate_models(
        prepared,
        neural_model
    )

    print("\n===== MODEL COMPARISON =====\n")

    display = results.copy()

    display["Directional Accuracy"] = (
        display["Directional Accuracy"]
        .map(lambda value: f"{value:.2%}")
    )

    print(
        display.to_string(
            index=False,
            na_rep="N/A",
            float_format=lambda value: f"{value:.6f}"
        )
    )

    output_path = (
        PROJECT_DIR / "data" / "model_comparison.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nResults saved to:", output_path)
