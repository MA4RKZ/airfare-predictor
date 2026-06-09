import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target from the raw dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing feature columns and the target column.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with only the columns listed in config.FEATURES.
    y : pd.Series
        Target vector (TotalAmt).

    Raises
    ------
    ValueError
        If any required feature column or the target column is missing.
    """
    missing_features = [col for col in FEATURES if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build a column transformer for preprocessing features.

    Categorical columns are one-hot encoded (unknown categories grouped
    as infrequent). Numeric columns are standard-scaled. Both branches
    include a SimpleImputer to handle any missing values safely.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessor. Call ``fit(X_train)`` or
        ``fit_transform(X_train)`` before transforming data.
    """
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("num", numeric_pipeline, NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
