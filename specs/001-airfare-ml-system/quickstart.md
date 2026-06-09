# Quickstart: Airfare Prediction System

**Phase**: 1 — Design & Contracts
**Date**: 2026-06-09

## Prerequisites

- Python 3.11+ or Docker + Docker Compose
- Dataset at `data/df_2025_clean.parquet`

## Validation Scenarios

### Scenario 1: Train and Evaluate (local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models
python -m src.train

# 3. Evaluate
python -m src.evaluate
```

**Expected**: Models saved to `models/`, metrics to `reports/metrics.json`,
figures to `reports/figures/`.

---

### Scenario 2: API Prediction (local)

```bash
# 1. Train (if not done)
python -m src.train

# 2. Start API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 3. Predict (separate terminal)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"origin":"JFK","destination":"LAX","flight_month":12,"airline":"AA","segments":1,"purchase_window":3}'
```

**Expected**: JSON response with `estimated_price`, `confidence_range`, `model`.

---

### Scenario 3: API Recommendation (local)

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"origin":"JFK","destination":"LAX","flight_month":12,"airline":"AA","segments":1,"current_window":1}'
```

**Expected**: JSON response with `best_window`, `estimated_savings`, `message`.

---

### Scenario 4: Docker End-to-End

```bash
# 1. Build and start
docker compose up --build

# 2. Health check
curl http://localhost:8000/health

# 3. Open Streamlit
#    → http://localhost:8501

# 4. Predict via API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"origin":"JFK","destination":"LAX","flight_month":12,"airline":"AA","segments":1,"purchase_window":3}'
```

**Expected**: Both services running; API responds; Streamlit loads.

---

### Scenario 5: Smoke Tests

```bash
# Ensure model is trained first, then:
python -m pytest tests/test_smoke.py -v
```

**Expected**: All smoke tests pass (config loads, data loads, preprocessing
runs, training pipeline executes, metrics are generated, recommendation returns
expected shape).

## API Contract Reference

See [contracts/api.md](contracts/api.md) for full endpoint documentation.

## Quick Reference

| Component | Access | Port |
|-----------|--------|------|
| FastAPI API | http://localhost:8000 | 8000 |
| Streamlit UI | http://localhost:8501 | 8501 |
| API Docs (Swagger) | http://localhost:8000/docs | 8000 |
| API Docs (ReDoc) | http://localhost:8000/redoc | 8000 |
