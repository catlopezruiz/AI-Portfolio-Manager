
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from copy import deepcopy
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error

from prediction.stock_features import PROJECT_DIR
from prediction.data_preparation import prepare_data


def train_neural_network(
    prepared,
    hidden_layers=(32, 16),
    learning_rate=0.001,
    epochs=100,
    progress_callback=None
):
    X_train = prepared["X_train"]
    y_train = prepared["y_train"]

    X_val = prepared["X_val"]
    y_val = prepared["y_val"]

    # Create the artificial neural network.
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=learning_rate,
        random_state=42
    )

    training_loss = []
    validation_loss = []
    best_model = None
    best_val_loss = float("inf")
    best_epoch = 0

    print("Training neural network...")
    print("Hidden layers:", hidden_layers)
    print("Learning rate:", learning_rate)
    print("Epochs:", epochs)

    # Train one epoch at a time.
    for epoch in range(epochs):

        model.partial_fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_mse = mean_squared_error(
            y_train, train_predictions
        )

        val_mse = mean_squared_error(
            y_val, val_predictions
        )

        training_loss.append(train_mse)
        validation_loss.append(val_mse)

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            best_model = deepcopy(model)
            best_epoch = epoch + 1

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Training Loss: {train_mse:.6f} | "
            f"Validation Loss: {val_mse:.6f}"
        )

        # Allows the future GUI to receive live results.
        if progress_callback is not None:
            progress_callback(
                epoch + 1,
                train_mse,
                val_mse
            )

    print("\nBest epoch:", best_epoch)
    print("Best validation loss:", round(best_val_loss, 6))

    return best_model, training_loss, validation_loss


def plot_loss(training_loss, validation_loss):

    epochs = range(1, len(training_loss) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        training_loss,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        validation_loss,
        label="Validation Loss"
    )

    plt.title("Neural Network Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    path = PROJECT_DIR / "data" / "stock_features.csv"

    features = pd.read_csv(path)

    prepared = prepare_data(features)

    model, training_loss, validation_loss = (
        train_neural_network(prepared)
    )

    print("\nTraining complete!")

    print(
        "Final training loss:",
        round(training_loss[-1], 6)
    )

    print(
        "Final validation loss:",
        round(validation_loss[-1], 6)
    )

    plot_loss(training_loss, validation_loss)
