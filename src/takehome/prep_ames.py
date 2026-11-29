"""Leakage-safe preprocessing and model builders for the Ames Housing regression task (Q3).

All fitted steps (imputation medians, scaling, one-hot vocabularies) live inside the pipeline.
The quality recoding is a fixed, documented mapping (stateless), so it is safe to apply to any row.
The target is modelled on the log scale (SalePrice is right-skewed); TransformedTargetRegressor
fits on log(price) and returns predictions in US dollars, so every metric is in dollars.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Ordered quality grades used throughout the data documentation. "NA" = feature absent.
QUALITY_COLUMNS = ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC", "Kitchen Qual",
                   "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"]
QUALITY_SCALE = {"NA": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

# Numeric codes that are really categories (dwelling-type code).
CODED_CATEGORICAL = ["MS SubClass"]


def recode_quality(X: pd.DataFrame) -> pd.DataFrame:
    """Map Po..Ex (and NA = absent) to 0..5; a genuinely missing cell stays missing."""
    X = X.copy()
    for col in QUALITY_COLUMNS:
        X[col] = X[col].map(QUALITY_SCALE).astype(float)
    for col in CODED_CATEGORICAL:
        X[col] = X[col].astype(str)
    return X


def ames_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric and categorical column lists after quality recoding."""
    numeric = [c for c in X.columns
               if (pd.api.types.is_numeric_dtype(X[c]) and c not in CODED_CATEGORICAL) or c in QUALITY_COLUMNS]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def make_ames_preprocessor(numeric, categorical, scale=True) -> Pipeline:
    """Median imputation (+ standard scaling) for numerics; one-hot for categoricals, with
    categories seen fewer than 10 times in training pooled into one "infrequent" column and
    unseen categories mapped to all zeros."""
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    columns = ColumnTransformer(
        [
            ("num", make_pipeline(*num_steps), list(numeric)),
            ("cat", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False),
            ), list(categorical)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("quality", FunctionTransformer(recode_quality)), ("columns", columns)])


def make_regressor(model, numeric, categorical, log_target=True, scale=True):
    """Pipeline(preprocessing, model), optionally wrapped to fit on log(price)."""
    pipe = Pipeline([("prep", make_ames_preprocessor(numeric, categorical, scale=scale)), ("reg", model)])
    if not log_target:
        return pipe
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def _rmsle(y_true, y_pred):
    """RMSE on the log scale; predictions below 1 USD are clipped to keep the log defined."""
    return float(np.sqrt(np.mean((np.log(y_true) - np.log(np.clip(y_pred, 1.0, None))) ** 2)))


# Selection metric for Q3: relative (log-scale) error, so one extreme house cannot dominate the
# choice of hyperparameters the way it dominates dollar RMSE.
neg_rmsle = make_scorer(_rmsle, greater_is_better=False)
