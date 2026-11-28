# AI Portfolio Manager

An AI-powered stock portfolio application that combines artificial neural networks, LLM-based news sentiment analysis, and optimized trade planning.

## Project Components

- Part 1: Neural Network & Stock Prediction
- Part 2: LLM & News Sentiment Analysis
- Part 3: Portfolio Management, Trade Planning & GUI

## Installation

Install the required Python libraries:

```bash
py -m pip install -r requirements.txt
```

## Part 1: Neural Network & Stock Prediction

This module analyzes historical stock data and predicts expected returns over the next 20 trading days.

### Features

- Historical stock data loading
- Feature engineering
- Continuous forward-return labels
- Chronological training, validation, and testing splits
- Boundary embargo to prevent data leakage
- Feature normalization
- Configurable neural network
- Training and validation loss tracking
- Best model selection
- Random Forest and baseline comparison
- Individual stock return predictions

### Running the Prediction Pipeline

```bash
py -m prediction.pipeline
```

### Integration

Other project modules can access the prediction pipeline using:

```python
from prediction.pipeline import run_prediction_pipeline

results = run_prediction_pipeline()

predictions = results["predictions"]
comparison = results["model_comparison"]
```

### Default Neural Network Settings

- Hidden layers: 32, 16
- Learning rate: 0.001
- Epochs: 100
- Validation start: January 1, 2025
- Testing start: January 1, 2026

### Prediction Output

The prediction module returns a Pandas DataFrame containing:

- Ticker
- Date
- Latest_Price
- Predicted_Return
- Predicted_Return_Percent

Predicted_Return is represented as a decimal. For example, 0.03 represents a predicted return of 3%.

## Project Status

- Part 1: Completed and ready for integration
- Part 2: Pending
- Part 3: Pending

API key configuration and offline mode instructions will be added during Part 2 development.