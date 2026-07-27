<div align="center">

# ✈️ FairFly — Airfare Predictor

**Machine Learning system for airfare price estimation and purchase-window recommendation.**

FairFly uses historical U.S. domestic airfare data from **BTS/DB1B** to estimate ticket prices and recommend the most suitable purchase window through a **FastAPI** backend and a **Streamlit** web interface.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-F37626?style=for-the-badge)
![Academic](https://img.shields.io/badge/Academic-TCC_UVA-0B4F71?style=for-the-badge)

[Overview](#-overview) • [Demo](#-demo) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [API](#-api-reference) • [Results](#-model-results)

</div>

---

## 📌 Overview

**FairFly** is an academic Machine Learning project developed as a Computer Science Final Graduation Project (**TCC**) at **Universidade Veiga de Almeida — UVA**.

The system addresses a common travel decision problem: **when should a user buy an airline ticket?**

Airfare prices fluctuate due to dynamic pricing, seasonality, route demand, airline strategy, purchase timing and other market factors. FairFly does not provide real-time ticket quotes; instead, it uses historical airfare patterns to support decision-making through:

- airfare price estimation;
- comparison of purchase-window scenarios;
- actionable recommendation for the best available purchase window;
- REST API for programmatic access;
- web interface for end-user interaction;
- Docker-based execution for reproducibility.

> ⚠️ FairFly is a decision-support system based on historical data. It does not guarantee future prices.

---

## 🖼️ Demo

### Flight input form

<p align="center">
  <img src="docs/images/fairfly-flight-form.png" alt="FairFly flight form" width="760">
</p>

### Advanced configuration

<p align="center">
  <img src="docs/images/fairfly-advanced-settings.png" alt="FairFly advanced settings" width="760">
</p>

### Price estimation

<p align="center">
  <img src="docs/images/fairfly-price-estimate.png" alt="FairFly price estimate" width="760">
</p>

### Purchase-window recommendation

<p align="center">
  <img src="docs/images/fairfly-recommendation-history.png" alt="FairFly recommendation historical window" width="760">
</p>

<p align="center">
  <img src="docs/images/fairfly-actionable-recommendation.png" alt="FairFly actionable recommendation" width="760">
</p>

---

## ✨ Features

- **Airfare price prediction** using supervised regression models.
- **Purchase-window recommendation** based on historical price behavior.
- **Actionable recommendation logic** that considers only windows still available before the flight date.
- **Historical best-window comparison**, including cases where the historically best window has already passed.
- **FastAPI backend** with `/health`, `/predict` and `/recommend` endpoints.
- **Streamlit interface** for non-technical users.
- **Docker Compose orchestration** for API + web app.
- **Model evaluation reports** with MAE, RMSE, R² and MAPE.

---

## 🧠 How It Works

FairFly receives flight information from the user and transforms it into the feature format expected by the trained Machine Learning pipeline.

The system evaluates three purchase-window groups:

| Code | Purchase window |
|------|-----------------|
| `21AP` | Up to 21 days before the flight |
| `2290` | 22 to 90 days before the flight |
| `91UP` | 91+ days before the flight |

The recommendation engine compares estimated prices across windows and returns:

1. the current purchase window;
2. the estimated price for the current window;
3. the historically best purchase window;
4. whether that historical window is still available;
5. the best actionable recommendation for the user.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit Web App]
    S --> A[FastAPI REST API]
    A --> P[Preprocessing Pipeline]
    P --> M[XGBoost Model]
    M --> R[Price Estimate]
    A --> E[Recommendation Engine]
    E --> S
```

### Main components

| Layer | Responsibility | Main files |
|-------|----------------|------------|
| Data & ML | Data loading, feature engineering, training and evaluation | `src/` |
| API | Model serving and request validation | `api/main.py` |
| UI | User form and recommendation visualization | `app/streamlit_app.py` |
| Artifacts | Trained model, metrics and charts | `models/`, `reports/` |
| Runtime | Containerized execution | `Dockerfile.*`, `docker-compose.yml` |

---

## 🧰 Tech Stack

| Area | Tools |
|------|-------|
| Language | Python 3.12 |
| Data | pandas, numpy, pyarrow |
| Machine Learning | scikit-learn, XGBoost, joblib |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit |
| Visualization | matplotlib, seaborn |
| Testing | pytest |
| Containerization | Docker, Docker Compose |

---

## 📊 Dataset

FairFly uses historical U.S. domestic airfare data from the **Bureau of Transportation Statistics (BTS)**, based on the **DB1B** airfare dataset.

| Item | Description |
|------|-------------|
| Dataset | BTS/DB1B airfare data |
| Scope | U.S. domestic flights |
| Period used | 2025 sample used in the project |
| Size | Approximately 451k records |
| Target | `TotalAmt` — total ticket amount in USD |

### Model features

| Feature | Description | Type |
|---------|-------------|------|
| `RpMonth` | Report/issue month | Numeric |
| `SchFlMo_1` | Flight month | Numeric |
| `Apt_1` | Origin airport IATA code | Categorical |
| `Apt_2` | Destination airport IATA code | Categorical |
| `CityMktID_1` | Origin market ID | Categorical |
| `CityMktID_2` | Destination market ID | Categorical |
| `CouponSeg` | Number of flight segments | Numeric |
| `MktCarrier_1` | Airline carrier IATA code | Categorical |
| `PurWinGrp` | Purchase-window group | Categorical |

---

## 📈 Model Results

Three supervised regression models were trained and compared: **Linear Regression**, **Random Forest** and **XGBoost**.

| Model | MAE ↓ | RMSE ↓ | R² ↑ | MAPE ↓ |
|-------|------:|-------:|-----:|-------:|
| Linear Regression | 159.08 | 244.31 | 0.2873 | 57.58% |
| Random Forest | 152.04 | 243.63 | 0.2913 | 49.39% |
| **XGBoost** | **147.13** | **232.96** | **0.3520** | 50.20% |

**Selected model:** XGBoost, due to the lowest MAE and RMSE among the evaluated models.

> The R² score indicates that the model captures part of the historical price variation, but airfare pricing is affected by several external factors not present in the dataset. For this reason, FairFly should be interpreted as a decision-support tool rather than an exact price oracle.

---

## 📁 Project Structure

```text
airfare-predictor/
├── api/
│   └── main.py
├── app/
│   ├── __init__.py
│   ├── city_mapping.py
│   └── streamlit_app.py
├── data/
│   └── README.md
├── docs/
│   └── images/
├── models/
│   └── .gitkeep
├── notebooks/
│   └── 01_EDA.ipynb
├── reports/
│   ├── evaluation_summary.md
│   ├── leaderboard.csv
│   ├── metrics.json
│   └── figures/
├── scripts/
│   ├── generate_algorithm_comparison_figure.py
│   ├── generate_feature_importance_figure.py
│   └── generate_leaderboard_figure.py
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluate.py
│   ├── features.py
│   ├── recommend.py
│   └── train.py
├── tests/
│   └── test_smoke.py
├── Dockerfile.api
├── Dockerfile.app
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Docker Desktop
- Docker Compose
- Git

Before running the application, make sure the following local artifacts exist:

```text
data/df_2025_clean.parquet
models/model.joblib
```

Large datasets and trained model artifacts are not necessarily versioned in Git. If they are missing, place them in the paths above or train the model locally.

### Run with Docker Compose

```bash
git clone https://github.com/MA4RKZ/airfare-predictor.git
cd airfare-predictor
docker compose up --build
```

After the containers start:

| Service | URL |
|---------|-----|
| Streamlit app | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |
| API health check | http://localhost:8000/health |

To stop the services:

```bash
docker compose down
```

---

## 🧪 Local Development

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python -m src.train
```

The training script:

1. loads `data/df_2025_clean.parquet`;
2. builds the feature matrix and target vector;
3. splits the dataset into training and test sets;
4. applies preprocessing with `ColumnTransformer`;
5. trains Linear Regression, Random Forest and XGBoost;
6. selects the best model by lowest MAE;
7. saves model and report artifacts.

### 4. Evaluate the model

```bash
python -m src.evaluate
```

### 5. Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 6. Run the Streamlit app

In another terminal:

```bash
streamlit run app/streamlit_app.py
```

### 7. Run tests

```bash
python -m pytest tests/test_smoke.py -v
```

---

## 🔌 API Reference

### `GET /health`

Checks if the API is running and whether the model is loaded.

```bash
curl http://localhost:8000/health
```

### `POST /predict`

Returns the estimated ticket price for one itinerary scenario.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "RpMonth": 7,
    "SchFlMo_1": 9,
    "Apt_1": "JFK",
    "Apt_2": "LAX",
    "CityMktID_1": 31703,
    "CityMktID_2": 32575,
    "CouponSeg": 1,
    "MktCarrier_1": "AA",
    "PurWinGrp": "2290"
  }'
```

Example response:

```json
{
  "estimated_price": 436.98,
  "currency": "USD",
  "note": "Historical estimate based on BTS/DB1C data."
}
```

### `POST /recommend`

Compares purchase-window scenarios and returns a recommendation.

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "RpMonth": 7,
    "SchFlMo_1": 9,
    "Apt_1": "JFK",
    "Apt_2": "LAX",
    "CityMktID_1": 31703,
    "CityMktID_2": 32575,
    "CouponSeg": 1,
    "MktCarrier_1": "AA",
    "PurWinGrp": "2290"
  }'
```

---

## ⚠️ Limitations

- The model is based on historical BTS/DB1B data and does not use real-time prices.
- The dataset does not include current demand, seat availability, promotions or competitor pricing.
- The current scope is limited to U.S. domestic flights.
- Rare route or airline combinations may have lower predictive accuracy.
- The predicted value is an estimate, not a guaranteed future ticket price.
- The model is better suited for comparative decision support than exact price forecasting.

---

## 🗺️ Roadmap

- [ ] Add multiple years of airfare data.
- [ ] Include external variables such as holidays, events and fuel prices.
- [ ] Integrate real-time airfare APIs.
- [ ] Improve hyperparameter optimization.
- [ ] Add confidence intervals directly to the web interface.
- [ ] Deploy the application to a cloud provider.
- [ ] Add CI/CD with automated tests and Docker build validation.
- [ ] Add multilingual interface support.

---

## 🎓 Academic Context

This project was developed as a **Computer Science Final Graduation Project** at **Universidade Veiga de Almeida — UVA**.

**Author:** Gabriel Marques Barçante Pires  
**Advisor:** Prof. Me. Denis Gonçalves Cople  
**Year:** 2026

---

## 📄 License

Academic project developed for educational purposes.

