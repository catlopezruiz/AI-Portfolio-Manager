# Project Summary

## System

The application runs one pipeline from raw data to a readable trade plan. It validates price and headline CSV files, creates six leakage-safe price/volume features, predicts continuous 20-trading-day returns with a feed-forward neural network, scores recent headlines with an LLM or offline fallback, ranks stocks, builds an equal-dollar whole-share portfolio, plans legal minimum-fee trades, and explains the result. The Tkinter GUI exposes all required settings and displays every intermediate result.

The LLM receives words only during sentiment scoring. During explanation it receives a list of facts whose numbers were already calculated and formatted by Python. A checker reports any number in the explanation that was not present in the prompt.

## Leakage controls

- Every feature window ends before its decision row.
- Data is split chronologically rather than randomly.
- A 20-trading-day embargo removes training and validation labels that cross the next boundary.
- The scaler is fit only on training rows and reused unchanged.
- Headlines must be published strictly before the decision date.
- Test data is not used for early stopping or model selection.

## Held-out results

The completed bundled-data run produced these test results:

| Model | Direction accuracy | MAE | RMSE |
|---|---:|---:|---:|
| Majority-class baseline | 53.02% | N/A | N/A |
| Mean-return baseline | 53.02% | 0.07039 | 0.09006 |
| Assignment 2 random forest | 53.12% | N/A | N/A |
| Feed-forward ANN | 51.53% | 0.07255 | 0.09347 |

The ANN did not beat the forest or mean-return baseline. This is an honest result for a small tabular dataset and agrees with the walkthrough's warning that a neural network is not automatically better.

## Sentiment experiment

The supplied headlines cover the final decision window rather than the historical labeled period. The application therefore combines sentiment at the candidate-ranking stage instead of leaking final-window news into ANN training. Predicted returns are scaled to `[-1, 1]`, then blended with sentiment using the user-selected weight. The GUI reports both the sentiment-enabled rank and the rank with sentiment zeroed out.

The submitted screenshots use offline mode. All sentiment scores are zero, so both rankings select `AMZN, MSFT, NVDA, KO`. This confirms that disabling the LLM leaves the numeric pipeline functional. With an API key, the same table shows how actual sentiment changes each rank.

## Portfolio and planning result

Using $25,000 cash, four picks, and a $5 fixed fee, the completed run created four whole-share purchases. Uniform-cost search found a legal four-trade plan with $20 total fees and $881.76 left in cash. The displayed running balance never goes negative.

## Limitations

The model uses ten stocks and six technical features, so its estimates are noisy and should not be treated as investment advice. Sentiment quality depends on headline relevance and LLM consistency. The cross-sectional score normalization is appropriate for ranking the current candidates, but it is not a calibrated return forecast. Online LLM output can still phrase facts poorly; displaying the prompt, providing an offline template, and checking invented numbers make that behavior visible rather than trusting it silently.
