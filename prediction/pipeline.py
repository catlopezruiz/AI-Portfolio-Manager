"""End-to-end numeric prediction pipeline."""

from prediction.data_preparation import prepare_data
from prediction.model_evaluation import evaluate_models
from prediction.neural_network import train_neural_network
from prediction.stock_features import (
    PROJECT_DIR,
    build_features,
    load_price_history,
    price_summary,
)
from prediction.stock_predictions import predict_stocks


def run_prediction_pipeline(
    file_path=None,
    validation_start="2025-01-01",
    test_start="2026-01-01",
    hidden_layers=(32, 16),
    learning_rate=0.001,
    epochs=100,
    patience=15,
    progress_callback=None,
    verbose=True,
):
    if file_path is None:
        file_path = PROJECT_DIR / "data" / "stock_history.csv"

    if verbose:
        print("\nLoading stock history...")
    data = load_price_history(file_path)

    if verbose:
        print("Building stock features...")
    features = build_features(data)

    if verbose:
        print("Preparing datasets...")
    prepared = prepare_data(
        features,
        validation_start=validation_start,
        test_start=test_start,
    )

    model, training_loss, validation_loss = train_neural_network(
        prepared,
        hidden_layers=hidden_layers,
        learning_rate=learning_rate,
        epochs=epochs,
        patience=patience,
        progress_callback=progress_callback,
        verbose=verbose,
    )

    if verbose:
        print("\nEvaluating models...")
    comparison = evaluate_models(prepared, model)

    if verbose:
        print("\nGenerating stock predictions...")
    predictions = predict_stocks(features, model, prepared["scaler"])

    return {
        "raw_data": data,
        "price_summary": price_summary(data),
        "features": features,
        "prepared_data": prepared,
        "model": model,
        "training_loss": training_loss,
        "validation_loss": validation_loss,
        "best_epoch": model.best_epoch_,
        "stopped_epoch": model.stopped_epoch_,
        "early_stopped": model.early_stopped_,
        "model_comparison": comparison,
        "predictions": predictions,
    }


if __name__ == "__main__":
    results = run_prediction_pipeline()
    print("\n===== PRICE SOURCE =====")
    summary = results["price_summary"]
    print("Rows:", summary["rows"])
    print("Stocks:", summary["stocks"])
    print("Date range:", summary["start"], "to", summary["end"])
    print("\n===== DATE SPLITS =====")
    print(results["prepared_data"]["split_summary"].to_string(index=False))
    print("\n===== NORMALIZATION =====")
    print(results["prepared_data"]["normalization_summary"].to_string(index=False))
    print("\n===== MODEL COMPARISON =====")
    print(results["model_comparison"].to_string(index=False, na_rep="N/A"))
    print("\n===== STOCK PREDICTIONS =====")
    print(results["predictions"].to_string(index=False))
