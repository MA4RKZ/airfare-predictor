from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import FEATURES, MODELS_DIR, PURCHASE_WINDOW_LABELS

MODEL_PATH = MODELS_DIR / "model.joblib"

_pipeline = None


def _validate_purchase_window(value: str) -> str:
    if value not in PURCHASE_WINDOW_LABELS:
        raise ValueError(
            f"Invalid purchase window: '{value}'. "
            f"Expected one of: {list(PURCHASE_WINDOW_LABELS.keys())}"
        )
    return value


class PredictRequest(BaseModel):
    RpMonth: int = Field(..., ge=1, le=12)
    SchFlMo_1: int = Field(..., ge=1, le=12)
    Apt_1: str = Field(..., min_length=3, max_length=5)
    Apt_2: str = Field(..., min_length=3, max_length=5)
    CityMktID_1: int
    CityMktID_2: int
    CouponSeg: int = Field(..., ge=1)
    MktCarrier_1: str = Field(..., min_length=2, max_length=5)
    PurWinGrp: str = "21AP"


class PredictResponse(BaseModel):
    estimated_price: float
    currency: str = "USD"
    note: str = "Historical estimate based on BTS/DB1C data."


class RecommendResponse(BaseModel):
    current_window: str | None
    current_estimated_price: float
    best_window: str
    best_estimated_price: float
    estimated_savings: float
    recommendation: str
    confidence_note: str


def _build_dataframe(req: PredictRequest) -> pd.DataFrame:
    data = {col: getattr(req, col) for col in FEATURES}
    data["PurWinGrp"] = _validate_purchase_window(data["PurWinGrp"])
    return pd.DataFrame([data])[FEATURES]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    if not MODEL_PATH.exists():
        print(f"WARNING: Model not found at {MODEL_PATH}")
        _pipeline = None
    else:
        _pipeline = joblib.load(MODEL_PATH)
        model_name = _pipeline.named_steps["regressor"].__class__.__name__
        print(f"Model loaded: {model_name}")
    yield


app = FastAPI(title="Airfare Predictor / FairFly", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://app:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": _pipeline is not None,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Train the model first.",
        )
    df = _build_dataframe(req)
    price = float(_pipeline.predict(df)[0])
    return PredictResponse(estimated_price=round(price, 2))


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(req: PredictRequest):
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Train the model first.",
        )
    base = req.model_dump()
    scenarios = []
    for pw in PURCHASE_WINDOW_LABELS:
        row = {**base, "PurWinGrp": pw}
        df = pd.DataFrame([{col: row[col] for col in FEATURES}])[FEATURES]
        price = float(_pipeline.predict(df)[0])
        scenarios.append({"window": pw, "price": price})

    best = min(scenarios, key=lambda s: s["price"])
    current_pw = _validate_purchase_window(base["PurWinGrp"])
    current = next(s for s in scenarios if s["window"] == current_pw)
    savings = current["price"] - best["price"]
    savings_pct = (savings / current["price"] * 100) if current["price"] > 0 else 0.0
    best_label = PURCHASE_WINDOW_LABELS[best["window"]]
    current_label = PURCHASE_WINDOW_LABELS[current_pw]

    if savings_pct < 5:
        recommendation = (
            "Os preços são similares em todas as janelas de compra para esta rota. "
            "Qualquer janela é razoável."
        )
    elif savings_pct < 15:
        recommendation = (
            f"Compre com {best_label} de antecedência para economizar "
            f"cerca de {savings_pct:.1f}% em comparação com {current_label}."
        )
    else:
        recommendation = (
            f"A melhor estratégia é comprar com {best_label} de antecedência. "
            f"Isso representa uma economia estimada de {savings_pct:.1f}% "
            f"em relação a {current_label}."
        )

    return RecommendResponse(
        current_window=current_label,
        current_estimated_price=round(current["price"], 2),
        best_window=best_label,
        best_estimated_price=round(best["price"], 2),
        estimated_savings=round(savings, 2),
        recommendation=recommendation,
        confidence_note=(
            "Esta recomendação é baseada em dados históricos e não reflete "
            "flutuações de preço em tempo real. O preço real pode variar."
        ),
    )
