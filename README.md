# Predicting Daily Stock Direction with Machine Learning

A machine-learning study that predicts the next-day direction (up or down) of Apple stock and
compares several models. The emphasis is methodological: engineering sensible features,
validating without look-ahead bias, and comparing tree-based models against a simple
probabilistic baseline.

## Data and features

Daily Apple prices are retrieved through `yfinance` over 2020–2025. The target is binary: one
if the next close is higher than the current close, zero otherwise. From the raw OHLCV series,
the project derives daily returns, five-day rolling volatility, short- and long-term moving
averages (5 and 20 days) and the 14-day RSI.

## Methodology

Because the data is a time series, the train/test split preserves chronological order (no
shuffling), and cross-validation uses `TimeSeriesSplit` so that the model is never validated on
data preceding its training window. This avoids the look-ahead bias that would otherwise
inflate results.

Three models are compared. A decision tree and a random forest are each tuned with grid search
over their main hyperparameters, optimizing the F1 score. A second-order Markov model is then
built as a baseline: it estimates the probability of an up-move conditional on the previous two
daily outcomes, with a smoothed variant that averages the probabilities over a short window.
Evaluation relies on F1, AUC, confusion matrices and, for the forest, feature importance.

## Results

On the held-out test period:

| Model | F1 | AUC |
|---|---|---|
| Decision tree | 0.57 | 0.47 |
| Random forest | 0.59 | 0.52 |
| Markov (order 2) | 0.70 | 0.46 |

The honest reading is that next-day direction is close to unpredictable here: the AUCs sit
around 0.5, i.e. little better than chance. The high F1 of the Markov model is misleading, as
it stems mainly from class imbalance (the model leans toward predicting "up") rather than from
genuine discriminative power, which the AUC near 0.5 confirms. The value of the project is in
the workflow itself — leakage-free validation, feature engineering and model comparison — more
than in any tradable signal.

## Running the project

The analysis is a single Jupyter notebook. Dependencies:

```
pip install pandas numpy scikit-learn yfinance ta matplotlib seaborn
```

Data is downloaded at runtime, so no dataset file is required.

## Possible improvements

- Turn the predictions into a proper backtest (signal multiplied by the next-day return) to
  measure an equity curve rather than only classification metrics.
- Use walk-forward evaluation with periodic re-fitting.
- Address the class imbalance explicitly and report metrics per class.
