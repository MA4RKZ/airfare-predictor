import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_import_src_config():
    from src.config import (
        CATEGORICAL_FEATURES,
        DATASET_FILE,
        FEATURES,
        MODELS_DIR,
        NUMERIC_FEATURES,
        PURCHASE_WINDOW_LABELS,
        REPORTS_DIR,
        TARGET,
    )
    assert TARGET == "TotalAmt"
    assert len(FEATURES) == 9
    assert "PurWinGrp" in CATEGORICAL_FEATURES
    assert "CouponSeg" in NUMERIC_FEATURES
    assert len(PURCHASE_WINDOW_LABELS) == 3


def test_import_src_data():
    from src.data import load_dataset
    assert callable(load_dataset)


def test_import_src_features():
    from src.features import build_features, build_preprocessor
    assert callable(build_features)
    assert callable(build_preprocessor)


def test_import_src_train():
    import src.train
    assert hasattr(src.train, "main")


def test_import_src_evaluate():
    import src.evaluate
    assert hasattr(src.evaluate, "main")


def test_import_src_recommend():
    from src.recommend import predict_price, recommend_purchase_window
    assert callable(predict_price)
    assert callable(recommend_purchase_window)


def test_import_api_main():
    import api.main
    assert hasattr(api.main, "app")


def test_import_app_streamlit():
    import app.streamlit_app
    assert hasattr(app.streamlit_app, "st")


def test_dataset_file_exists():
    from src.config import DATASET_FILE
    assert DATASET_FILE.exists(), (
        f"Dataset not found at {DATASET_FILE}. Run EDA notebooks first."
    )


def test_model_file_exists():
    from src.config import MODELS_DIR
    model_path = MODELS_DIR / "model.joblib"
    assert model_path.exists(), (
        f"Model not found at {model_path}. Run `python -m src.train` first."
    )


def test_metrics_report_exists():
    from src.config import REPORTS_DIR
    metrics_path = REPORTS_DIR / "metrics.json"
    leaderboard_path = REPORTS_DIR / "leaderboard.csv"
    assert metrics_path.exists(), (
        f"Metrics not found. Run `python -m src.train` first."
    )
    assert leaderboard_path.exists()


def test_evaluation_artifacts_exist():
    from src.config import FIGURES_DIR, REPORTS_DIR
    figures = [
        "predicted_vs_actual.png",
        "residuals_distribution.png",
        "error_by_purchase_window.png",
        "average_price_by_purchase_window.png",
    ]
    for fname in figures:
        assert (FIGURES_DIR / fname).exists(), (
            f"Figure {fname} not found. Run `python -m src.evaluate` first."
        )
    summary_path = REPORTS_DIR / "evaluation_summary.md"
    assert summary_path.exists()


def test_docker_files_exist():
    assert (PROJECT_ROOT / "Dockerfile.api").exists()
    assert (PROJECT_ROOT / "Dockerfile.app").exists()
    assert (PROJECT_ROOT / "docker-compose.yml").exists()
    assert (PROJECT_ROOT / ".dockerignore").exists()


def test_requirements_file():
    assert (PROJECT_ROOT / "requirements.txt").exists()
