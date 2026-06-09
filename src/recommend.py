import numpy as np
import pandas as pd

from src.config import (
    DATASET_FILE,
    FEATURES,
    MODELS_DIR,
    PURCHASE_WINDOW,
    PURCHASE_WINDOW_LABELS,
)

MODEL_PATH = MODELS_DIR / "model.joblib"

_pipeline = None
_airport_to_market = None
_residual_std = None


def _load_pipeline():
    import joblib

    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def _build_airport_market_map():
    global _airport_to_market
    if _airport_to_market is not None:
        return _airport_to_market

    df = pd.read_parquet(DATASET_FILE)
    apt1 = (
        df.groupby("Apt_1")["CityMktID_1"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else 0)
        .to_dict()
    )
    apt2 = (
        df.groupby("Apt_2")["CityMktID_2"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else 0)
        .to_dict()
    )
    _airport_to_market = (apt1, apt2)
    return _airport_to_market


def _compute_residual_std(sample_size: int = 10_000) -> float:
    global _residual_std
    if _residual_std is not None:
        return _residual_std

    pipeline = _load_pipeline()
    df = pd.read_parquet(DATASET_FILE).dropna(subset=FEATURES + ["TotalAmt"])

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    X_sample = df[FEATURES]
    y_sample = df["TotalAmt"].values
    y_pred = pipeline.predict(X_sample)
    residuals = y_sample - y_pred
    _residual_std = float(np.std(residuals))
    return _residual_std


def _build_feature_row(
    origin: str,
    destination: str,
    flight_month: int,
    airline: str,
    segments: int,
    purchase_window: str,
) -> pd.DataFrame:
    city_map_1, city_map_2 = _build_airport_market_map()

    row = {
        "RpMonth": flight_month,
        "SchFlMo_1": flight_month,
        "Apt_1": origin,
        "Apt_2": destination,
        "CityMktID_1": city_map_1.get(origin, 0),
        "CityMktID_2": city_map_2.get(destination, 0),
        "CouponSeg": segments,
        "MktCarrier_1": airline,
        PURCHASE_WINDOW: purchase_window,
    }
    return pd.DataFrame([row])[FEATURES]


def predict_price(input_data: dict) -> dict:
    """Predict ticket price for a given itinerary.

    Parameters
    ----------
    input_data : dict
        Keys: origin, destination, flight_month, airline, segments,
        purchase_window.

    Returns
    -------
    dict
        estimated_price, confidence_range, model.
    """
    pipeline = _load_pipeline()
    model_name = pipeline.named_steps["regressor"].__class__.__name__

    X = _build_feature_row(
        origin=input_data["origin"],
        destination=input_data["destination"],
        flight_month=input_data["flight_month"],
        airline=input_data["airline"],
        segments=input_data["segments"],
        purchase_window=str(input_data["purchase_window"]),
    )

    price = float(pipeline.predict(X)[0])
    std = _compute_residual_std()
    margin = 1.96 * std

    return {
        "estimated_price": round(price, 2),
        "confidence_range": [round(price - margin, 2), round(price + margin, 2)],
        "model": model_name,
    }


def recommend_purchase_window(base_input: dict) -> dict:
    """Recommend the best purchase window by comparing all windows.

    Parameters
    ----------
    base_input : dict
        Keys: origin, destination, flight_month, airline, segments.
        Optional: current_window (int, 1-10).

    Returns
    -------
    dict
        current_window, current_estimated_price, best_window,
        best_estimated_price, estimated_savings, recommendation,
        confidence_note.
    """
    pipeline = _load_pipeline()
    _compute_residual_std()

    current_window = base_input.get("current_window")
    scenarios = []

    for pw in sorted(PURCHASE_WINDOW_LABELS):
        X = _build_feature_row(
            origin=base_input["origin"],
            destination=base_input["destination"],
            flight_month=base_input["flight_month"],
            airline=base_input["airline"],
            segments=base_input["segments"],
            purchase_window=pw,
        )
        price = float(pipeline.predict(X)[0])
        scenarios.append({"window": pw, "price": price})

    best = min(scenarios, key=lambda s: s["price"])

    if current_window is not None:
        current = next(s for s in scenarios if s["window"] == current_window)
        ref_price = current["price"]
        ref_window = current_window
    else:
        ref_price = sum(s["price"] for s in scenarios) / len(scenarios)
        ref_window = None

    savings = ref_price - best["price"]
    savings_pct = (savings / ref_price * 100) if ref_price > 0 else 0.0

    if savings_pct < 5:
        recommendation = (
            "Os preços são similares em todas as janelas de compra para esta rota. "
            "Qualquer janela é razoável."
        )
    elif savings_pct < 15:
        label = PURCHASE_WINDOW_LABELS.get(best["window"], f"janela {best['window']}")
        recommendation = (
            f"Compre com {label} de antecedência para economizar "
            f"cerca de {savings_pct:.1f}% em comparação com a janela atual."
        )
    else:
        label = PURCHASE_WINDOW_LABELS.get(best["window"], f"janela {best['window']}")
        recommendation = (
            f"A melhor estratégia é comprar com {label} de antecedência. "
            f"Isso representa uma economia estimada de {savings_pct:.1f}% "
            f"em relação à janela atual."
        )

    confidence_note = (
        "Esta recomendação é baseada em dados históricos e não reflete "
        "flutuações de preço em tempo real. O preço real pode variar."
    )

    return {
        "current_window": ref_window,
        "current_estimated_price": round(ref_price, 2),
        "best_window": best["window"],
        "best_estimated_price": round(best["price"], 2),
        "estimated_savings": round(savings, 2),
        "recommendation": recommendation,
        "confidence_note": confidence_note,
    }
