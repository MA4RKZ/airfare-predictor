# API Contracts: Airfare Prediction System

**Phase**: 1 — Design & Contracts
**Date**: 2026-06-09

## Base URL

- Local: `http://localhost:8000`
- Docker: `http://api:8000`

## Endpoints

### GET /health

Returns service status and model availability.

**Response** `200`:
```json
{
  "status": "ok",
  "model_loaded": true
}
```

---

### POST /predict

Estimate ticket price for a given itinerary.

**Request Body**:
```json
{
  "origin": "JFK",
  "destination": "LAX",
  "flight_month": 12,
  "airline": "AA",
  "segments": 1,
  "purchase_window": 3
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| origin | string | yes | Origin airport IATA code |
| destination | string | yes | Destination airport IATA code |
| flight_month | int | yes | Month of flight (1–12) |
| airline | string | yes | Marketing carrier code |
| segments | int | yes | Number of flight segments (>= 1) |
| purchase_window | int | yes | Purchase window group (1–10) |

**Response** `200`:
```json
{
  "estimated_price": 425.50,
  "confidence_range": [380.20, 470.80],
  "model": "XGBRegressor"
}
```

**Response** `400` (validation error):
```json
{
  "detail": [
    {
      "loc": ["body", "purchase_window"],
      "msg": "Value must be between 1 and 10",
      "type": "value_error"
    }
  ]
}
```

**Response** `503` (model not loaded):
```json
{
  "detail": "Model not available. Train the model first."
}
```

---

### POST /recommend

Recommend the best purchase window for a given itinerary.

**Request Body**:
```json
{
  "origin": "JFK",
  "destination": "LAX",
  "flight_month": 12,
  "airline": "AA",
  "segments": 1,
  "current_window": 3
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| origin | string | yes | Origin airport IATA code |
| destination | string | yes | Destination airport IATA code |
| flight_month | int | yes | Month of flight (1–12) |
| airline | string | yes | Marketing carrier code |
| segments | int | yes | Number of flight segments (>= 1) |
| current_window | int | no | Current purchase window (1–10); if omitted, compares all windows |

**Response** `200`:
```json
{
  "best_window": 7,
  "best_price": 380.15,
  "current_price": 425.50,
  "estimated_savings": 45.35,
  "savings_percent": 10.7,
  "message": "Compre com 91–120 dias de antecedência para economizar cerca de 10,7% em comparação com a janela atual."
}
```

**Response** `200` (no significant difference):
```json
{
  "best_window": null,
  "best_price": null,
  "current_price": 425.50,
  "estimated_savings": 0,
  "savings_percent": 0,
  "message": "Os preços são similares em todas as janelas de compra para esta rota. Qualquer janela é razoável."
}
```

## Error Codes

| HTTP Status | Meaning |
|-------------|---------|
| 200 | Success |
| 400 | Invalid input (validation error) |
| 422 | Unprocessable entity (missing required field) |
| 503 | Model not loaded or internal error |

## CORS

The API allows origin `http://localhost:8501` (Streamlit) and
`http://app:8501` (Docker Streamlit).
