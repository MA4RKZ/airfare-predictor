# Research: Airfare Prediction System

**Phase**: 0 — Outline & Research
**Date**: 2026-06-09

## Summary

All technical decisions were explicitly provided by the user. No NEEDS
CLARIFICATION markers were present in the spec or plan. This document
consolidates the rationale behind each choice and notes alternatives
considered.

## Decision Log

### Data Loading

- **Decision**: Use pandas.read_parquet with pyarrow engine
- **Rationale**: pyarrow is the native Parquet reader, handles the 451k-record
  dataset efficiently without additional memory overhead
- **Alternatives**: dask (unnecessary for this scale), polars (not in stack)

### Feature Preprocessing

- **Decision**: sklearn ColumnTransformer pipeline — one-hot encode categorical
  columns (Apt_1, Apt_2, CityMktID_1, CityMktID_2, MktCarrier_1); passthrough
  numeric columns (RpYear, RpMonth, SchFlYr_1, SchFlMo_1, CouponSeg, PurWinGrp)
- **Rationale**: Pipeline ensures identical transform for train and inference.
  Tree-based models handle unscaled features natively; Linear Regression gets a
  StandardScaler within its Pipeline branch. OneHotEncoder with
  handle_unknown="infrequent_if_exist" guards against unseen categories.
- **Alternatives**: Ordinal encoding for city/carrier (loses information),
  target encoding (risk of leakage)

### Model Selection

- **Decision**: Linear Regression (baseline), Random Forest, XGBoost
- **Rationale**: Specified by constitution and user. Compare on MAE, RMSE, R²,
  MAPE. Select best by lowest RMSE.
- **Alternatives**: LightGBM, CatBoost (future), Prophet (explicitly excluded)

### Confidence Interval

- **Decision**: prediction ± 1.96 × std(residuals_on_training_set)
- **Rationale**: Simple, interpretable, requires no extra libraries. Assumes
  roughly normal residuals.
- **Alternatives**: Quantile regression (more complex, not in scope),
  conformal prediction (future)

### Recommendation Logic

- **Decision**: Predict price for each PurWinGrp value, pick lowest, compute
  savings vs current/worst window
- **Rationale**: Straightforward enumeration over a low-cardinality column
  (~10-15 distinct values). If all predictions within 5% of each other, return
  "any window is reasonable".
- **Alternatives**: Statistical hypothesis test (over-engineered for v1)

### Docker Strategy

- **Decision**: Two Dockerfiles (api, app) + docker-compose.yml, data/models
  mounted as volumes
- **Rationale**: Separation of concerns per constitution. Volumes avoid
  embedding ~200MB of data in the image.
- **Alternatives**: Single Dockerfile with multi-stage (couples concerns),
  docker-compose with build context tricks

### API Framework

- **Decision**: FastAPI with Uvicorn, Pydantic models, lifespan events
- **Rationale**: FastAPI is constitution-mandated. Lifespan events load model
  once at startup. Pydantic provides automatic validation and OpenAPI docs.
- **Alternatives**: Flask (not in stack), Django (forbidden)

### Testing Strategy

- **Decision**: pytest smoke tests covering critical path
- **Rationale**: V1 does not need unit test coverage on every function. Smoke
  tests verify the pipeline, API, and recommendation work end-to-end.
- **Alternatives**: pytest-cov (deferred), hypothesis (future)
