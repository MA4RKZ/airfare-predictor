# Implementation Plan: Airfare Prediction System

**Branch**: `001-airfare-ml-system` | **Date**: 2026-06-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-airfare-ml-system/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command. See `.specify/templates/plan-template.md` for the execution workflow.

## Summary

Build an intelligent airfare price prediction and purchase window recommendation
system using historic BTS/DB1B data (~451k cleaned records). The system trains
Linear Regression, Random Forest, and XGBoost models on historical fare data,
exposes predictions via a FastAPI, and provides a Streamlit web interface where
users input route details to receive a price estimate, confidence range, and
buy/recommend guidance. All components are containerized with Docker.

## Technical Context

**Language/Version**: Python 3.12 (compatible with 3.11+)

**Primary Dependencies**: pandas, numpy, pyarrow, scikit-learn, xgboost, joblib,
FastAPI, Uvicorn, Streamlit, pytest

**Storage**: filesystem — Parquet (input data), joblib (models), JSON (metrics),
PNG (figures)

**Testing**: pytest (smoke tests for pipeline, API, and integration)

**Target Platform**: Linux (Docker) / local Python environment

**Project Type**: ML web service with companion web UI

**Performance Goals**: Price estimate returned in under 5 seconds (SC-001);
best model R² >= 0.70 on held-out test set (SC-002)

**Constraints**: Relative paths only; no absolute developer paths; no raw data
reprocessing in v1; no data leakage across train/test split; no Django; no user
auth

**Scale/Scope**: ~451k records, single-node demo deployment; up to concurrent
requests from a single user

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Status | Notes |
|-----------|--------|-------|
| I. Reprodutibilidade | ✅ PASS | Relative paths, pinned deps, local + Docker |
| II. Separação | ✅ PASS | Structure matches: src, api, app, models, reports |
| III. ML Pipeline | ✅ PASS | Baseline first; LR/RF/XGB; MAE/RMSE/R²/MAPE; joblib |
| IV. Produto | ✅ PASS | FastAPI + Streamlit; 3 outputs; no Django |
| V. Docker | ✅ PASS | Dockerfile + docker-compose covering API + app |
| Segurança | ✅ PASS | .env.example; .env in .gitignore |
| Governança Dados | ✅ PASS | df_2025_clean.parquet; TotalAmt; PurWinGrp |

**Result**: ALL GATES PASS — no violations to justify.

## Project Structure

### Documentation (this feature)

```text
specs/001-airfare-ml-system/
├── plan.md              # This file
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
├── contracts/           # Phase 1 output
└── tasks.md             # Phase 2 output (/speckit.tasks command)
```

### Source Code (repository root)

```text
airfare-predictor/
├── data/
│   └── df_2025_clean.parquet
├── notebooks/
│   └── 01_EDA.ipynb
├── src/
│   ├── config.py          # Paths and constants
│   ├── data.py            # Dataset loading
│   ├── features.py        # Feature engineering & preprocessor
│   ├── train.py           # Model training (LR, RF, XGB)
│   ├── evaluate.py        # Metrics and charts
│   ├── recommend.py       # Purchase window recommendation
│   └── predict.py         # Prediction wrapper
├── api/
│   └── main.py            # FastAPI application
├── app/
│   └── streamlit_app.py   # Streamlit web interface
├── models/
│   ├── model.joblib       # Trained best model
│   └── preprocessor.joblib # Fitted preprocessor
├── reports/
│   ├── metrics.json       # Evaluation metrics
│   └── figures/           # Evaluation charts
├── tests/
│   └── test_smoke.py      # Smoke tests
├── Dockerfile.api         # API container
├── Dockerfile.app         # Streamlit container
├── docker-compose.yml     # Multi-service orchestration
├── requirements.txt       # Python dependencies
├── .env.example           # Environment template
├── .gitignore             # Git ignore rules
└── README.md              # Project documentation
```

**Structure Decision**: The layout follows the constitution's Separação de
Responsabilidades principle — notebooks for EDA only, src/ for reusable ML
logic, api/ for FastAPI, app/ for Streamlit, models/ for trained artifacts,
reports/ for evaluation output. This is Option 1 (single project) with explicit
directories matching the project's ML-service nature.

## Complexity Tracking

> No constitution violations to justify. This section is intentionally empty.

## Phases

### Phase 1: Foundation

**Goal**: Verify project state, dataset integrity, and dependency availability.

**Tasks**:
- Audit existing files and directories
- Check `data/df_2025_clean.parquet` exists and loads with pyarrow
- Verify Python 3.12 is available
- Create `requirements.txt` with pinned versions
- Create `.env.example` and `.gitignore`

**Key decisions**: Use `requirements.txt` (not pyproject.toml) for simplicity in
v1. Pin exact versions for reproducibility, with comments indicating tested
lower bounds.

### Phase 2: Core Data Layer

**Goal**: Build config, data loading, and feature engineering modules.

**Tasks**:
- `src/config.py` — define `DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR` as
  `pathlib.Path` relative to project root; declare column name constants
  (`TARGET = "TotalAmt"`, `FEATURES = [...]`, `PURCHASE_WINDOW = "PurWinGrp"`)
- `src/data.py` — `load_dataset()` reads the parquet via pandas/pyarrow;
  validates required columns; returns a DataFrame; raises clear errors on
  missing file or columns
- `src/features.py` — `build_features(df)` separates X/y; creates a
  `ColumnTransformer` pipeline: one-hot encode categorical columns (Apt_1,
  Apt_2, CityMktID_1, CityMktID_2, MktCarrier_1), keep numeric columns as-is
  (RpYear, RpMonth, SchFlYr_1, SchFlMo_1, CouponSeg, PurWinGrp). Fit and
  return the preprocessor.

**Key decisions**: PurWinGrp is kept as numeric (ordinal encoding via
OrdinalEncoder or leave as-is since categories have natural order). City market
IDs are categorical (one-hot). No scaling for tree-based models — but for
Linear Regression we add StandardScaler inside a Pipeline.

### Phase 3: Model Training

**Goal**: Train, compare, and persist the best model.

**Tasks**:
- `src/train.py` — 
  - Perform train/test split (80/20, stratified by route or random, no leakage)
  - Train LinearRegression (baseline)
  - Train RandomForestRegressor (n_estimators=100, default params initially)
  - Train XGBRegressor (default params initially)
  - Evaluate each on test set using MAE, RMSE, R², MAPE
  - Select best model by lowest RMSE (or R² if tied)
  - Fit the preprocessor on training data only (prevent leakage)
  - Save best model to `models/model.joblib` and preprocessor to
    `models/preprocessor.joblib`

**Key decisions**: No hyperparameter tuning in v1 — use sklearn defaults to
establish baseline; tuning can be added later. The preprocessor is fit on
training data only to avoid leakage. MAPE is calculated with epsilon to avoid
division by zero.

### Phase 4: Evaluation

**Goal**: Generate metrics report and diagnostic charts.

**Tasks**:
- `src/evaluate.py` —
  - Compute MAE, RMSE, R², MAPE for all three models
  - Save metrics dict to `reports/metrics.json`
  - Generate and save: residuals plot (actual vs predicted), residuals
    distribution histogram, feature importance bar chart (for RF and XGBoost)
  - Save figures to `reports/figures/`

**Key decisions**: Use matplotlib (comes with pandas) for charts — no extra
visualization dependency. Feature importance uses the model's built-in
`feature_importances_` attribute (RF, XGB) or coefficients (LR).

### Phase 5: Recommendation Engine

**Goal**: Implement purchase window recommendation logic.

**Tasks**:
- `src/recommend.py` —
  - `predict_price(origin, dest, month, airline, segments, window)` — construct
    feature vector, run preprocessor + model, return price and confidence
    interval (e.g., prediction ± 1.96 * std of residuals on training set)
  - `recommend_window(origin, dest, month, airline, segments)` — iterate over
    all known PurWinGrp values, predict price for each, identify the cheapest,
    compute savings vs provided window (or vs worst window); if no significant
    difference, return "any window is reasonable" message
  - Return dict with: `estimated_price`, `confidence_range`, `best_window`,
    `estimated_savings`, `message`

**Key decisions**: Confidence interval uses training residual std as a proxy
for prediction uncertainty — simple and interpretable. Recommendation compares
mean predicted price across windows.

### Phase 6: API

**Goal**: Expose prediction and recommendation via FastAPI.

**Tasks**:
- `api/main.py` —
  - Load model and preprocessor at startup (lifespan event)
  - `GET /health` — return `{"status": "ok", "model_loaded": true/false}`
  - `POST /predict` — accept JSON body with route params; validate inputs;
    return price estimate + confidence range
  - `POST /recommend` — accept JSON body with route params (window optional);
    return best window + savings + message
  - Global error handler for model-not-loaded and validation errors
  - Use Pydantic models for request/response schemas

**Key decisions**: Single-file API for v1 simplicity. Use `lifespan` context
manager for model loading. CORS enabled for Streamlit origin.

### Phase 7: Web Interface

**Goal**: Build Streamlit UI for end users.

**Tasks**:
- `app/streamlit_app.py` —
  - Sidebar/form with inputs: origin, destination, month, airline, segments,
    purchase window
  - "Estimate Price" button → calls `/predict`
  - "Get Recommendation" button → calls `/recommend`
  - Display results clearly: price, confidence bar, best window, savings
  - Error handling with user-friendly messages

**Key decisions**: Streamlit calls the API via `requests` (localhost). Streamlit
runs on port 8501, API on port 8000. Configure via environment variables.

### Phase 8: Docker

**Goal**: Containerize API and Streamlit app.

**Tasks**:
- `Dockerfile.api` — Python 3.12-slim; install requirements; copy src, api,
  models; expose 8000; CMD uvicorn
- `Dockerfile.app` — Python 3.12-slim; install requirements; copy app; expose
  8501; CMD streamlit
- `docker-compose.yml` — two services (api, app); api maps 8000:8000; app maps
  8501:8501; app depends on api; volumes for models/ and data/ (read-only) to
  avoid rebuild on data/model changes

**Key decisions**: Two Dockerfiles for separation of concerns. Docker Compose
handles networking between services. Models and data mounted as volumes so the
Docker image doesn't need to embed them.

### Phase 9: README, Tests, and Validation

**Goal**: Documentation, smoke tests, and final end-to-end verification.

**Tasks**:
- `README.md` — project overview, setup instructions (local + Docker), API
  examples, architecture diagram (ASCII)
- `tests/test_smoke.py` — test that config loads, data loads, preprocessor
  fits, models train, metrics generate, recommendation returns expected shape
- Validate: `python -m pytest tests/` passes; `docker compose up --build`
  starts both services; `curl localhost:8000/health` returns 200

**Key decisions**: Smoke tests only in v1 — they validate end-to-end flow
without heavy test infrastructure. No CI/CD in v1.

## Technical Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Dataset too large for single-machine training | High — fails to train | Sample or use memory-efficient Parquet; XGBoost handles ~451k easily |
| Categorical cardinality (airports, carriers) | High — one-hot explosion | Use sklearn `OneHotEncoder(handle_unknown="infrequent_if_exist")` |
| R² < 0.70 | Medium — missed SC-002 | Add hyperparameter tuning or feature engineering if baseline fails |
| Price distribution highly skewed | Medium — poor MAPE/low R² | Log-transform target (TotalAmt) and evaluate on both scales |
| Docker build time with full data copy | Low — slow iteration | Use volumes instead of COPY for data/ and models/ |

## Alternatives Considered

| Alternative | Reason Rejected |
|-------------|-----------------|
| pyproject.toml vs requirements.txt | Simpler for v1 — requirements.txt is more familiar for Docker |
| Optuna/hyperparameter tuning | Deferred to v2; default params provide adequate baseline |
| Prophet as main model | Explicitly out of scope; XGBoost handles tabular regression better |
| Django vs FastAPI | Constitution forbids Django; FastAPI is lighter for ML serving |
| Gradio vs Streamlit | Streamlit is specified by user and more common for academic demos |
| MLflow for tracking | Deferred to v2; JSON metrics file is sufficient for v1 |
| Preprocessing via Pandas only vs Pipeline | Pipeline ensures consistent transform for train and inference |
