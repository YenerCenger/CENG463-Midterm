"""Create the fixed train/validation/test partitions once, before any transformation is fitted.

Usage: uv run python scripts/make_splits.py

Writes the original row numbers of each partition to splits/<dataset>_<part>.csv and a size
summary to tables/split_sizes.csv. Every notebook reads these files instead of re-splitting.

- Bank Marketing: exact duplicate rows (all 21 columns identical) are removed first, keeping the
  first occurrence, so that a copy cannot end up on both sides of a split. Then a stratified
  60/20/20 split on the target `y`.
- Ames Housing: no duplicate rows. Plain random 60/20/20 split (continuous target, no strata).
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from takehome.config import SEED, SPLITS, TABLES
from takehome.data import load_ames, load_bank


def three_way(index, stratify=None):
    """20% test first, then 25% of the remaining 80% as validation -> 60/20/20."""
    dev, test = train_test_split(index, test_size=0.20, random_state=SEED, stratify=stratify)
    strat_dev = None if stratify is None else stratify.loc[dev]
    train, val = train_test_split(dev, test_size=0.25, random_state=SEED, stratify=strat_dev)
    return {"train": train, "val": val, "test": test}


def check_and_save(name, parts, kept_index):
    sets = {k: set(v) for k, v in parts.items()}
    assert not sets["train"] & sets["val"], "train/val overlap"
    assert not sets["train"] & sets["test"], "train/test overlap"
    assert not sets["val"] & sets["test"], "val/test overlap"
    assert set().union(*sets.values()) == set(kept_index), "partitions do not cover the data"
    for part, idx in parts.items():
        pd.Series(sorted(idx), name="row").to_csv(SPLITS / f"{name}_{part}.csv", index=False)


def main() -> None:
    SPLITS.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    rows = []

    bank = load_bank()
    dup = bank.duplicated(keep="first")
    bank_kept = bank[~dup]
    parts = three_way(bank_kept.index, stratify=bank_kept["y"])
    check_and_save("bank", parts, bank_kept.index)
    for part, idx in parts.items():
        rows.append({"dataset": "bank", "part": part, "n": len(idx),
                     "share": len(idx) / len(bank_kept),
                     "positive_rate": (bank.loc[idx, "y"] == "yes").mean()})
    print(f"bank: {len(bank)} rows, {int(dup.sum())} exact duplicates removed, {len(bank_kept)} kept")

    ames = load_ames()
    assert not ames.drop(columns=["Order", "PID"]).duplicated().any()
    parts = three_way(ames.index)
    check_and_save("ames", parts, ames.index)
    for part, idx in parts.items():
        rows.append({"dataset": "ames", "part": part, "n": len(idx),
                     "share": len(idx) / len(ames),
                     "mean_saleprice": ames.loc[idx, "SalePrice"].mean()})
    print(f"ames: {len(ames)} rows, no duplicates")

    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "split_sizes.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
