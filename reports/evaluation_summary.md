# Evaluation Summary — Airfare Predictor

**Model**: XGBRegressor
**Date**: 2026-06-09

## Main Metrics

| Metric | Value |
|--------|-------|
| MAE | 147.13 |
| RMSE | 232.96 |
| R² | 0.3520 |
| MAPE | 50.20% |

## Interpretation of Errors

- **MAE** of $147.13 means the average absolute prediction error is
  approximately $147. For a typical ticket this represents a
  50.2% deviation.
- **RMSE** ($232.96) is higher than MAE, indicating the presence of
  outliers with larger errors in the test set.
- **R²** of 0.3520 means the model explains 35.2% of the variance
  in ticket prices. The remaining 64.8% is driven by factors not
  captured by the available features (fuel costs, seasonality, demand surges,
  carrier-specific pricing strategies, etc.).

## Impact of PurWinGrp (Purchase Window)

The purchase window is one of the most informative features. The chart
`average_price_by_purchase_window.png` shows that tickets purchased further
in advance (higher PurWinGrp values) tend to be cheaper on average.

The `error_by_purchase_window.png` chart reveals whether prediction accuracy
varies across windows. Windows with very low or very high values may show
larger errors due to sparse training data in those extremes.

## Dataset Limitations

- **Temporal coverage**: The dataset covers only 2025 fares. Seasonal or
  year-over-year trends may not generalize beyond this period.
- **Feature scope**: No external economic variables (fuel prices, exchange
  rates, inflation) or real-time demand signals are included.
- **Sampling**: BTS/DB1B is a 10% ticket sample. Some routes or carriers may
  be underrepresented.
- **Price fluctuations**: The model predicts based on historical patterns and
  cannot account for flash sales, strikes, natural disasters, or other
  real-time events that temporarily distort prices.
- **Categorical cardinality**: Rare airport/carrier combinations are grouped
  as "infrequent" by the preprocessor, which may reduce accuracy on
  low-frequency routes.
