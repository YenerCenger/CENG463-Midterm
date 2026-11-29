"""Leakage-safe preprocessing for the Bank Marketing classification task.

Everything that learns a statistic from data (imputation medians, scaling means, one-hot
vocabularies) lives inside a scikit-learn ColumnTransformer, so it is refitted on the training
part of every fold and never sees validation or test rows. The only transformation outside
the pipeline is `recode_pdays`, which is stateless: it applies the same fixed rule to every
row and learns nothing.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# `duration` is the length of the call, known only after the call ends (and therefore after the
# outcome). The dataset documentation says it should be discarded for a realistic model.
POST_OUTCOME = ["duration"]

NUMERIC = ["age", "campaign", "pdays", "previous",
           "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
PDAYS_NEVER = 999  # documented sentinel: client was not contacted in a previous campaign


def recode_pdays(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the 999 sentinel by a binary flag plus a missing value (stateless)."""
    X = X.copy()
    never = X["pdays"] == PDAYS_NEVER
    X["never_contacted"] = never.astype(int)
    X["pdays"] = X["pdays"].where(~never, np.nan)
    return X


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL, scale=True) -> Pipeline:
    """Recode pdays, then impute + (optionally) scale numerics and one-hot encode categoricals.

    "unknown" in categorical columns is kept as its own category rather than treated as missing:
    it is how the bank recorded the field and may itself carry information.
    `handle_unknown="ignore"` maps categories never seen in training to an all-zero vector.
    """
    num_steps = [SimpleImputer(strategy="median")]
    if scale:
        num_steps.append(StandardScaler())
    columns = ColumnTransformer(
        [
            ("num", make_pipeline(*num_steps), list(numeric) + ["never_contacted"]),
            ("cat", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), list(categorical)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("pdays", FunctionTransformer(recode_pdays)), ("columns", columns)])
