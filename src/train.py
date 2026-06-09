import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import DATASET_FILE, MODELS_DIR, REPORTS_DIR
from src.data import load_dataset
from src.features import build_features, build_preprocessor


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error with safe division by zero."""
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return a dict with MAE, RMSE, R², MAPE."""
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAPE": round(mape(y_true, y_pred), 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading dataset...")
    df = load_dataset(DATASET_FILE)
    print(f"       {len(df)} records loaded.")

    print("[2/6] Building features...")
    X, y = build_features(df)
    print(f"       X shape: {X.shape}, y shape: {y.shape}")

    print("[3/6] Splitting train/test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"       Train: {len(X_train)}  |  Test: {len(X_test)}")

    print("[4/6] Building preprocessor...")
    preprocessor = build_preprocessor()

    models = {
        "LinearRegression": Pipeline(
            [("preprocessor", preprocessor), ("regressor", LinearRegression())]
        ),
        "RandomForest": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=100, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    XGBRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,
                        random_state=42,
                        objective="reg:squarederror",
                        verbosity=0,
                    ),
                ),
            ]
        ),
    }

    print("[5/6] Training and evaluating models...")
    results = []
    best_mae = float("inf")
    best_pipeline = None
    best_name = None

    for name, pipeline in models.items():
        print(f"       Training {name}...")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        metrics = compute_metrics(y_test.values, y_pred)
        metrics["model"] = name
        results.append(metrics)

        print(
            f"         MAE: {metrics['MAE']:.4f}  "
            f"RMSE: {metrics['RMSE']:.4f}  "
            f"R²: {metrics['R2']:.4f}  "
            f"MAPE: {metrics['MAPE']:.2f}%"
        )

        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            best_pipeline = pipeline
            best_name = name

    print(f"\n       Best model: {best_name} (MAE={best_mae:.4f})")

    print("[6/6] Saving artifacts...")

    metrics_report = {
        "best_model": best_name,
        "best_mae": best_mae,
        "models": results,
    }
    metrics_path = REPORTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)
    print(f"       Metrics saved to {metrics_path}")

    df_leaderboard = pd.DataFrame(results)
    df_leaderboard = df_leaderboard[["model", "MAE", "RMSE", "R2", "MAPE"]]
    leaderboard_path = REPORTS_DIR / "leaderboard.csv"
    df_leaderboard.to_csv(leaderboard_path, index=False)
    print(f"       Leaderboard saved to {leaderboard_path}")

    model_path = MODELS_DIR / "model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"       Best pipeline saved to {model_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
