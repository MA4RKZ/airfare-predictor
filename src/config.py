from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_FILE = DATA_DIR / "df_2025_clean.parquet"

TARGET = "TotalAmt"
PURCHASE_WINDOW = "PurWinGrp"

FEATURES = [
    "RpMonth",
    "SchFlMo_1",
    "Apt_1",
    "Apt_2",
    "CityMktID_1",
    "CityMktID_2",
    "CouponSeg",
    "MktCarrier_1",
    "PurWinGrp",
]

CATEGORICAL_FEATURES = [
    "Apt_1",
    "Apt_2",
    "CityMktID_1",
    "CityMktID_2",
    "MktCarrier_1",
    "PurWinGrp",
]

NUMERIC_FEATURES = [
    "RpMonth",
    "SchFlMo_1",
    "CouponSeg",
]

PURCHASE_WINDOW_LABELS = {
    "21AP": "21 dias (advance purchase)",
    "2290": "22–90 dias",
    "91UP": "91+ dias",
}
