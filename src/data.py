from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "TotalAmt",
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


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and validate the cleaned airfare dataset.

    Parameters
    ----------
    path : str or Path
        Path to the parquet file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset with required columns validated.

    Raises
    ------
    FileNotFoundError
        If the parquet file does not exist.
    ValueError
        If any required column is missing from the dataset.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_parquet(path)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    return df
