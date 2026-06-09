import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATASET_FILE, FIGURES_DIR, MODELS_DIR, PURCHASE_WINDOW, REPORTS_DIR, PURCHASE_WINDOW_LABELS
from src.data import load_dataset
from src.features import build_features


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def main() -> None:
    import joblib
    import matplotlib
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    matplotlib.use("Agg")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading dataset...")
    df = load_dataset(DATASET_FILE)

    print("[2/5] Building features and recreating test split...")
    X, y = build_features(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"       Test set: {len(X_test)} samples")

    print("[3/5] Loading trained pipeline...")
    model_path = MODELS_DIR / "model.joblib"
    pipeline = joblib.load(model_path)
    print(f"       Loaded: {model_path}")

    print("[4/5] Generating predictions...")
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mape_val = mape(y_test.values, y_pred)

    print(
        f"       MAE: {mae:.4f}  "
        f"RMSE: {rmse:.4f}  "
        f"R²: {r2:.4f}  "
        f"MAPE: {mape_val:.2f}%"
    )

    print("[5/5] Saving charts and report...")

    residuals = y_test.values - y_pred
    model_label = pipeline.named_steps["regressor"].__class__.__name__

    # predicted vs actual
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.3, s=8)
    lims = [
        min(y_test.min(), y_pred.min()),
        max(y_test.max(), y_pred.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual price (USD)")
    ax.set_ylabel("Predicted price (USD)")
    ax.set_title(f"Predicted vs Actual — {model_label}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    # residuals distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, bins=60, kde=True, ax=ax)
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Residual (actual − predicted)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Residuals Distribution — {model_label}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals_distribution.png", dpi=150)
    plt.close(fig)

    # error by purchase window
    fig, ax = plt.subplots(figsize=(10, 5))
    df_errors = pd.DataFrame(
        {
            "PurWinGrp": X_test[PURCHASE_WINDOW],
            "AbsError": np.abs(residuals),
        }
    )
    order = sorted(df_errors["PurWinGrp"].unique())
    labels = [f"{v}\n({PURCHASE_WINDOW_LABELS.get(v, '?')})" for v in order]
    sns.boxplot(data=df_errors, x="PurWinGrp", y="AbsError", order=order, ax=ax)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("Purchase window group")
    ax.set_ylabel("Absolute error (USD)")
    ax.set_title(f"Absolute Error by Purchase Window — {model_label}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "error_by_purchase_window.png", dpi=150)
    plt.close(fig)

    # average price by purchase window
    fig, ax = plt.subplots(figsize=(10, 5))
    df_price = pd.DataFrame(
        {
            "PurWinGrp": X_test[PURCHASE_WINDOW],
            "Actual": y_test,
        }
    )
    means = df_price.groupby("PurWinGrp")["Actual"].mean()
    ax.bar(means.index, means.values)
    ax.set_xticks(list(means.index))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("Purchase window group")
    ax.set_ylabel("Average actual price (USD)")
    ax.set_title("Average Ticket Price by Purchase Window")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "average_price_by_purchase_window.png", dpi=150)
    plt.close(fig)

    print(f"       Charts saved to {FIGURES_DIR}")

    summary = f"""# Evaluation Summary — Airfare Predictor

**Model**: {model_label}
**Date**: 2026-06-09

## Main Metrics

| Metric | Value |
|--------|-------|
| MAE | {mae:.2f} |
| RMSE | {rmse:.2f} |
| R² | {r2:.4f} |
| MAPE | {mape_val:.2f}% |

## Interpretation of Errors

- **MAE** of ${mae:.2f} means the average absolute prediction error is
  approximately ${mae:.0f}. For a typical ticket this represents a
  {mape_val:.1f}% deviation.
- **RMSE** (${rmse:.2f}) is higher than MAE, indicating the presence of
  outliers with larger errors in the test set.
- **R²** of {r2:.4f} means the model explains {r2*100:.1f}% of the variance
  in ticket prices. The remaining {100-r2*100:.1f}% is driven by factors not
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
"""
    summary_path = REPORTS_DIR / "evaluation_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"       Report saved to {summary_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
