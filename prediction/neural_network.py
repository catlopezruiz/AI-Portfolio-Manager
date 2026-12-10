"""Feed-forward regression network with validation-based early stopping."""

import math
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor

from prediction.data_preparation import prepare_data
from prediction.stock_features import PROJECT_DIR


def train_neural_network(
    prepared,
    hidden_layers=(32, 16),
    learning_rate=0.001,
    epochs=100,
    patience=15,
    min_delta=1e-6,
    progress_callback=None,
    verbose=True,
):
    """Train one epoch at a time and restore the best validation model."""
    try:
        hidden_layers = tuple(int(size) for size in hidden_layers)
    except (TypeError, ValueError) as error:
        raise ValueError("Hidden layers must be positive whole numbers.") from error
    if not hidden_layers or any(size < 1 for size in hidden_layers):
        raise ValueError("At least one positive hidden-layer size is required.")

    try:
        learning_rate = float(learning_rate)
        epochs = int(epochs)
        patience = int(patience)
        min_delta = float(min_delta)
    except (TypeError, ValueError) as error:
        raise ValueError("Network settings contain an invalid number.") from error
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be greater than zero.")
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")
    if patience < 1:
        raise ValueError("Early-stopping patience must be at least 1.")
    if min_delta < 0:
        raise ValueError("Minimum improvement cannot be negative.")

    X_train = prepared["X_train"]
    y_train = prepared["y_train"]
    X_val = prepared["X_val"]
    y_val = prepared["y_val"]

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=learning_rate,
        random_state=42,
        shuffle=True,
    )

    training_loss: list[float] = []
    validation_loss: list[float] = []
    best_model = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    if verbose:
        print("Training neural network...")
        print("Hidden layers:", hidden_layers)
        print("Learning rate:", learning_rate)
        print("Maximum epochs:", epochs)
        print("Early-stopping patience:", patience)

    for epoch in range(1, epochs + 1):
        model.partial_fit(X_train, y_train)

        train_mse = float(mean_squared_error(y_train, model.predict(X_train)))
        val_mse = float(mean_squared_error(y_val, model.predict(X_val)))
        training_loss.append(train_mse)
        validation_loss.append(val_mse)

        if val_mse < best_val_loss - min_delta:
            best_val_loss = val_mse
            best_model = deepcopy(model)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose:
            print(
                f"Epoch {epoch}/{epochs} | Training Loss: {train_mse:.6f} | "
                f"Validation Loss: {val_mse:.6f}"
            )
        if progress_callback is not None:
            progress_callback(epoch, train_mse, val_mse)

        if epochs_without_improvement >= patience and epoch < epochs:
            if verbose:
                print(f"Early stopping after epoch {epoch}.")
            break

    if best_model is None:
        best_model = deepcopy(model)
        best_epoch = int(np.argmin(validation_loss)) + 1
        best_val_loss = validation_loss[best_epoch - 1]

    best_model.best_epoch_ = best_epoch
    best_model.best_validation_loss_ = best_val_loss
    best_model.stopped_epoch_ = len(training_loss)
    best_model.requested_epochs_ = epochs
    best_model.early_stopped_ = len(training_loss) < epochs

    if verbose:
        print("Best epoch:", best_epoch)
        print("Best validation loss:", round(best_val_loss, 6))

    return best_model, training_loss, validation_loss


def plot_loss(training_loss, validation_loss, show=True):
    epochs = range(1, len(training_loss) + 1)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(epochs, training_loss, label="Training Loss")
    axis.plot(epochs, validation_loss, label="Validation Loss")
    axis.set_title("Neural Network Training and Validation Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean Squared Error")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    if show:
        plt.show()
    return figure


if __name__ == "__main__":
    import pandas as pd

    features = pd.read_csv(PROJECT_DIR / "data" / "stock_features.csv")
    prepared = prepare_data(features)
    _, training_loss, validation_loss = train_neural_network(prepared)
    plot_loss(training_loss, validation_loss)
