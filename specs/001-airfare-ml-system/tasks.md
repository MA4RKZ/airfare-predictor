---

description: "Task list for Airfare Prediction System implementation"

---

# Tasks: Airfare Prediction System

**Input**: Design documents from `specs/001-airfare-ml-system/`

**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/api.md

**Tests**: Not explicitly requested in the spec. Smoke tests appear in Polish phase.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions
- **AC**: Acceptance criteria for each task

## Path Conventions

- **Single project**: `src/`, `api/`, `app/`, `tests/` at repository root
- All paths are relative to project root `airfare-predictor/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization, dependency management, and environment configuration

- [ ] T001 Create project directory structure per plan.md
    - **AC**: All directories exist: `src/`, `api/`, `app/`, `models/`, `reports/figures/`, `tests/`. Existing `src/__init__.py` preserved.

- [ ] T002 Create `requirements.txt` with pinned dependencies
    - **AC**: File contains: pandas>=2.0, numpy, pyarrow, scikit-learn, xgboost, joblib, fastapi, uvicorn, streamlit, pytest, matplotlib, requests. Running `pip install -r requirements.txt` succeeds.

- [ ] T003 Create `.env.example` with environment variable templates
    - **AC**: File documents: `API_HOST`, `API_PORT`, `APP_PORT`, `API_URL`. No real credentials present.

- [ ] T004 Update `.gitignore` to exclude `.env`, `models/*.joblib`, `__pycache__/`, `.venv/`, `data/raw/`, `reports/figures/`
    - **AC**: Running `git check-ignore .env` returns the file path.

**Checkpoint**: Project structure initialized, dependencies defined, security config in place.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core data layer that MUST be complete before ANY model training or prediction can begin

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [ ] T005 [P] Create `src/config.py` with paths and constants
    - **AC**: Defines `PROJECT_ROOT` (pathlib.Path relative to file), `DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR` using relative paths. Declares `TARGET = "TotalAmt"`, `PURCHASE_WINDOW = "PurWinGrp"`, and `FEATURES` list with all 11 candidate columns. Running `python -c "from src.config import *"` succeeds.

- [ ] T006 [P] Create `src/data.py` to load the dataset
    - **AC**: `load_dataset()` reads `data/df_2025_clean.parquet`, validates that all required columns exist, drops rows with null values, returns a DataFrame with ~451k rows. Raises `FileNotFoundError` if dataset missing, `ValueError` if columns missing.

- [ ] T007 [P] Create `src/features.py` for feature engineering and preprocessing
    - **AC**: `build_features(df)` separates X (feature columns) and y (TotalAmt). Creates a `ColumnTransformer` with OneHotEncoder for categorical columns (Apt_1, Apt_2, CityMktID_1, CityMktID_2, MktCarrier_1) and passthrough for numeric columns. `create_preprocessor(X_train)` fits and returns the preprocessor. Running both functions on the loaded dataset produces X (DataFrame), y (Series), and a fitted preprocessor.

**Checkpoint**: Foundation ready — data pipeline loads, validates, and transforms features. User story implementation can begin.

---

## Phase 3: User Story 3 - Developer Validates Model Performance (Priority: P3) 🎯 MVP Foundation

**Goal**: A data scientist can train three regression models, compare their metrics, select the best, and persist it for downstream use.

**Independent Test**: Run `python -m src.train` then `python -m src.evaluate`. Verify `models/model.joblib`, `models/preprocessor.joblib`, `reports/metrics.json` exist.

- [ ] T008 [US3] Create `src/train.py` with model training pipeline
    - **AC**: Loads dataset via `src.data.load_dataset()`. Splits 80/20 train/test. Builds preprocessor on training data only. Trains LinearRegression (baseline), RandomForestRegressor (n_estimators=100), XGBRegressor (default). Computes MAE, RMSE, R², MAPE for all three on test data. Selects best model by lowest RMSE. Saves best model to `models/model.joblib` and fitted preprocessor to `models/preprocessor.joblib`. Running `python -m src.train` completes without error.

- [ ] T009 [P] [US3] Save training residual std for confidence intervals
    - **AC**: Calculates std of residuals (y_test - y_pred) on the test set for the best model. Saves this value alongside the model metadata for use in `predict.py`.

- [ ] T010 [US3] Create `src/evaluate.py` for metrics and charts
    - **AC**: Loads trained models and test data. Computes MAE, RMSE, R², MAPE for all three models. Saves metrics to `reports/metrics.json` as a structured dict. Generates: residuals scatter plot (actual vs predicted), residuals distribution histogram, feature importance bar chart. Saves all figures to `reports/figures/`. Running `python -m src.evaluate` succeeds and produces all outputs.

**Checkpoint**: All three models trained, evaluated, and the best one persisted. Metrics and diagnostic charts available in `reports/`. Running `python -m pytest tests/test_smoke.py -k "train or evaluate"` passes.

---

## Phase 4: User Story 2 - Get Purchase Window Recommendation (Priority: P2)

**Goal**: A traveler can get the best purchase window recommendation with estimated savings for any route.

**Independent Test**: Call `recommend_window("JFK", "LAX", 12, "AA", 1)` and verify response contains `best_window`, `estimated_savings`, and `message`.

- [ ] T011 [US2] Create `src/predict.py` with prediction wrapper
    - **AC**: `predict_price(origin, dest, month, airline, segments, window)` loads model and preprocessor, constructs a feature vector matching the training columns, applies the preprocessor, runs the model, returns estimated price and confidence range (prediction ± 1.96 * residual_std). Raises `ModelNotLoadedError` if model files missing. Handles unknown categories gracefully via OneHotEncoder's infrequent fallback.

- [ ] T012 [US2] Create `src/recommend.py` with window recommendation logic
    - **AC**: `recommend_window(origin, dest, month, airline, segments, current_window=None)` iterates over all PurWinGrp values (1–10), calls `predict_price` for each, identifies the window with lowest price. Returns dict with: `best_window`, `best_price`, `current_price`, `estimated_savings`, `savings_percent`, `message` (in Portuguese). If no window saves >5%, returns "any window is reasonable" message. If `current_window` is provided, savings are relative to that window; otherwise compared to worst window.

**Checkpoint**: Prediction and recommendation functions work independently. Running `python -c "from src.recommend import recommend_window; print(recommend_window('JFK', 'LAX', 12, 'AA', 1))"` returns a complete recommendation.

---

## Phase 5: User Story 1 - Get Price Estimate (Priority: P1) 🎯 MVP

**Goal**: A traveler can submit route details via a web interface or API and receive an estimated price with confidence range and purchase recommendation.

**Independent Test**: Start the API with `uvicorn api.main:app`, send `POST /predict` with valid route JSON, verify response contains `estimated_price`, `confidence_range`. Send `POST /recommend`, verify response contains `best_window` and `message`.

- [ ] T013 [US1] Create `api/main.py` with FastAPI application
    - **AC**: Three endpoints defined:
        - `GET /health` returns `{"status": "ok", "model_loaded": bool}`
        - `POST /predict` accepts JSON with origin, destination, flight_month, airline, segments, purchase_window; validates all fields (types, ranges); returns estimated_price and confidence_range
        - `POST /recommend` accepts same JSON with optional current_window; returns best_window, best_price, estimated_savings, savings_percent, message
    - **AC**: Model and preprocessor loaded on startup via lifespan context manager. CORS enabled for Streamlit origins. Error handler returns 503 if model not loaded, 400 for validation errors. Pydantic models used for request/response schemas.

- [ ] T014 [US1] Create `app/streamlit_app.py` with web interface
    - **AC**: UI has input fields for: origin, destination, flight month (slider 1–12), airline, segments (number input), purchase window (select 1–10). Two buttons: "Estimar Preço" and "Recomendar Janela de Compra". Results displayed as: estimated price (bold + formatted), confidence range (as a bar/message), best window + savings (for recommendation). Error messages shown in red if API call fails. API URL configurable via env var or defaults to `http://localhost:8000`.

**Checkpoint**: Full user-facing functionality works. Running `uvicorn api.main:app` and opening Streamlit at `streamlit run app/streamlit_app.py` allows end-to-end price estimate and recommendation.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Containerization, testing, documentation, and final validation

- [ ] T015 Create `Dockerfile.api` for the FastAPI service
    - **AC**: Uses `python:3.12-slim`. Installs requirements from `requirements.txt`. Copies `src/`, `api/`, `models/`. Exposes port 8000. CMD runs `uvicorn api.main:app --host 0.0.0.0 --port 8000`. Builds without error.

- [ ] T016 Create `Dockerfile.app` for the Streamlit service
    - **AC**: Uses `python:3.12-slim`. Installs requirements from `requirements.txt`. Copies `app/`. Exposes port 8501. CMD runs `streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0`. Builds without error.

- [ ] T017 Create `docker-compose.yml` for multi-service orchestration
    - **AC**: Defines two services: `api` (build from `Dockerfile.api`, port 8000:8000) and `app` (build from `Dockerfile.app`, port 8501:8501, depends_on api). Mounts `./models:/app/models:ro` and `./data:/app/data:ro` as read-only volumes. Sets `API_URL=http://api:8000` env var for the app service. Running `docker compose up --build` starts both services and `curl localhost:8000/health` returns 200.

- [ ] T018 Create `tests/test_smoke.py` with smoke tests
    - **AC**: Contains tests that can be run with `pytest tests/test_smoke.py -v`:
        - `test_config_imports` — config module loads paths correctly
        - `test_data_loads` — dataset loads and has expected columns
        - `test_preprocessor_fits` — preprocessor can be fit and transforms data
        - `test_models_train` — all three models train without error (test on sample)
        - `test_metrics_generate` — metrics dict has all required keys
        - `test_recommendation_shape` — recommendation returns dict with required fields
        - `test_api_health` — (integration) health endpoint returns 200 (skip if API not running)

- [ ] T019 Create `README.md` with project documentation
    - **AC**: Contains: project overview, problem statement, directory structure (ASCII tree), local setup instructions (clone, venv, pip install, train, run), Docker setup instructions (docker compose up --build), API examples (curl commands for predict and recommend), architecture description, technology stack summary.

**Checkpoint**: Full project runs via Docker. All smoke tests pass. Documentation covers local and Docker workflows.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion — BLOCKS all user stories
- **User Story 3 (Phase 3)**: Depends on Foundational completion — trains models needed by US2 and US1
- **User Story 2 (Phase 4)**: Depends on Phase 3 (trained model) — recommendation uses prediction model
- **User Story 1 (Phase 5)**: Depends on Phase 3 (trained model) and Phase 4 (recommendation engine) — API and interface wrap prediction and recommendation
- **Polish (Phase 6)**: Depends on all desired user stories being complete

### User Story Dependencies

- **User Story 3 (P3)**: Can start after Phase 2. No dependencies on other stories. **Must complete first** because US2 and US1 depend on trained models.
- **User Story 2 (P2)**: Can start after US3 produces trained model. No dependency on US1.
- **User Story 1 (P1)**: Can start after US3 (model) and US2 (recommendation engine). Wraps both into API + UI.

### Within Each Phase

- Models before services
- Services before endpoints/API
- Core implementation before integration
- Phase complete before moving to next

### Parallel Opportunities

- All Phase 1 tasks (T001–T004) can run in parallel
- All Phase 2 tasks (T005–T007) can run in parallel
- Within US3: T008 (train) must precede T009–T010 (residual std, evaluate)
- Within US2: T011 (predict) must precede T012 (recommend)
- Within US1: T013 (API) and T014 (Streamlit) can run in parallel since Streamlit calls the API
- All Phase 6 tasks (T015–T019) can run in parallel

---

## Parallel Example: User Story 1

```bash
# Launch API and Streamlit in parallel:
Task: "Create api/main.py with FastAPI application"
Task: "Create app/streamlit_app.py with Streamlit interface"
```

## Parallel Example: Phase 6

```bash
# Launch all polish tasks together:
Task: "Create Dockerfile.api"
Task: "Create Dockerfile.app"
Task: "Create docker-compose.yml"
Task: "Create tests/test_smoke.py"
Task: "Create README.md"
```

---

## Implementation Strategy

### MVP First (Phase 1 → Phase 2 → Phase 3 → Phase 5)

The fastest path to a demonstrable product:

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (config, data, features)
3. Complete Phase 3: US3 (train best model, evaluate)
4. Complete Phase 5: US1 (API with /predict only, no recommendation yet)
5. **STOP and VALIDATE**: `curl localhost:8000/predict` returns a price estimate
6. Demo price estimation to evaluation committee

### Full Scope

1. Complete all phases in order (1 → 2 → 3 → 4 → 5 → 6)
2. Add US2 (recommendation) after US3
3. Add recommendation endpoint to API
4. Polish with Docker + tests + README

---

## Task Summary

| Phase | Tasks | Count | Labels |
|-------|-------|-------|--------|
| 1. Setup | T001–T004 | 4 | — |
| 2. Foundational | T005–T007 | 3 | — |
| 3. US3: Model Training & Eval | T008–T010 | 3 | [US3] |
| 4. US2: Recommendation | T011–T012 | 2 | [US2] |
| 5. US1: API & Interface | T013–T014 | 2 | [US1] |
| 6. Polish | T015–T019 | 5 | — |
| **Total** | T001–T019 | **19** | |
