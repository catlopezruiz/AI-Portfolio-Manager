
import pandas as pd

from prediction.stock_features import (
    build_features,
    PROJECT_DIR
)

from prediction.data_preparation import prepare_data
from prediction.neural_network import train_neural_network
from prediction.model_evaluation import evaluate_models
from prediction.stock_predictions import predict_stocks


def run_prediction_pipeline(
    file_path=None,
    validation_start="2025-01-01",
    test_start="2026-01-01",
    hidden_layers=(32, 16),
    learning_rate=0.001,
    epochs=100,
    progress_callback=None
):

    if file_path is None:
        file_path = (
            PROJECT_DIR / "data" / "stock_history.csv"
        )

    # Stage 1: Load historical stock data.
    print("\nLoading stock history...")
    data = pd.read_csv(file_path)

    # Stage 2: Build features and labels.
    print("Building stock features...")
    features = build_features(data)

    # Stage 3: Split and normalize data.
    print("Preparing datasets...")
    prepared = prepare_data(
        features,
        validation_start=validation_start,
        test_start=test_start
    )

    # Stage 4: Train the neural network.
    model, training_loss, validation_loss = (
        train_neural_network(
            prepared,
            hidden_layers=hidden_layers,
            learning_rate=learning_rate,
            epochs=epochs,
            progress_callback=progress_callback
        )
    )

    # Stage 5: Compare model performance.
    print("\nEvaluating models...")
    comparison = evaluate_models(
        prepared,
        model
    )

    # Stage 6: Predict stock returns.
    print("\nGenerating stock predictions...")
    predictions = predict_stocks(
        features,
        model,
        prepared["scaler"]
    )

    return {
        "raw_data": data,
        "features": features,
        "prepared_data": prepared,
        "model": model,
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "best_epoch": validation_loss.index(
            min(validation_loss)
        ) + 1,
        "model_comparison": comparison,
        "predictions": predictions
    }


if __name__ == "__main__":

    results = run_prediction_pipeline()

    print("\n===== DATASET INFORMATION =====")

    print("Total stocks:",
          results["features"]["Ticker"].nunique())

    print("Total feature rows:",
          len(results["features"]))

    for name in ["train", "validation", "test"]:
        dataset = results["prepared_data"][name]

        print(f"\n{name.upper()} SET")
        print("Rows:", len(dataset))
        print("Start:", dataset["Date"].min())
        print("End:", dataset["Date"].max())

    print("\n===== MODEL COMPARISON =====")

    print(
        results["model_comparison"].to_string(
            index=False,
            na_rep="N/A"
        )
    )

    print("\n===== STOCK PREDICTIONS =====")

    print(
        results["predictions"].to_string(
            index=False
        )
    )

    print("\nBest epoch:", results["best_epoch"])

    print("\nPrediction pipeline completed!")
