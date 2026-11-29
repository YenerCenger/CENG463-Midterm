"""Raw data loaders and fixed-split accessors. Cleaning decisions are documented where they are made."""

import pandas as pd

from .config import AMES_TXT, BANK_CSV, SPLITS

BANK_TARGET = "y"
AMES_TARGET = "SalePrice"


def load_bank() -> pd.DataFrame:
    """UCI Bank Marketing, bank-additional-full.csv (41,188 rows, 20 features + target `y`).

    Values such as "unknown" or pdays == 999 are kept exactly as published.
    """
    return pd.read_csv(BANK_CSV, sep=";")


def load_ames() -> pd.DataFrame:
    """De Cock (2011) Ames Housing, AmesHousing.txt (2,930 rows, 82 columns, tab-separated).

    In this file the text "NA" means "feature absent" (e.g. no pool, no garage) and occurs only
    in categorical columns, while an empty cell is a genuinely missing value. pandas would turn
    both into NaN by default, so only empty cells are parsed as missing here.
    """
    return pd.read_csv(AMES_TXT, sep="\t", keep_default_na=False, na_values=[""])


def split_rows(dataset: str, part: str) -> pd.Index:
    """Original row numbers of a fixed partition written by scripts/make_splits.py."""
    if part == "test":
        raise PermissionError("The test split is opened only in the final-test notebooks (q3e, q5e) via load_test().")
    return pd.Index(pd.read_csv(SPLITS / f"{dataset}_{part}.csv")["row"])


def bank_xy(part: str) -> tuple[pd.DataFrame, pd.Series]:
    """Features and binary target (1 = subscribed) for a Bank partition ("train" or "val")."""
    df = load_bank().loc[split_rows("bank", part)]
    return df.drop(columns=BANK_TARGET), (df[BANK_TARGET] == "yes").astype(int).rename("y")


def ames_xy(part: str) -> tuple[pd.DataFrame, pd.Series]:
    """Features and SalePrice (USD) for an Ames partition ("train" or "val")."""
    df = load_ames().loc[split_rows("ames", part)]
    return df.drop(columns=[AMES_TARGET, "Order", "PID"]), df[AMES_TARGET]


def load_test(dataset: str) -> tuple[pd.DataFrame, pd.Series]:
    """The untouched test split. Call this only once per dataset, in the final evaluations (Q3e for Ames, Q5e for Bank)."""
    rows = pd.Index(pd.read_csv(SPLITS / f"{dataset}_test.csv")["row"])
    if dataset == "bank":
        df = load_bank().loc[rows]
        return df.drop(columns=BANK_TARGET), (df[BANK_TARGET] == "yes").astype(int).rename("y")
    df = load_ames().loc[rows]
    return df.drop(columns=[AMES_TARGET, "Order", "PID"]), df[AMES_TARGET]
