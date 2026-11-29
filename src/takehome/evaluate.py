"""Metrics and threshold selection shared by the classification questions."""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

THRESHOLDS = np.round(np.arange(0.01, 0.991, 0.01), 2)


def scores_at(y, p, threshold=0.5) -> dict:
    """Threshold-dependent and threshold-free metrics for binary labels and positive-class scores."""
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "precision_0": prec[0], "recall_0": rec[0], "f1_0": f1[0],
        "precision_1": prec[1], "recall_1": rec[1], "f1_1": f1[1],
        "roc_auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
        "pr_auc": average_precision_score(y, p),
    }


def threshold_curve(y, p) -> pd.DataFrame:
    """Macro-F1, precision and recall of the positive class for each candidate threshold."""
    rows = []
    for t in THRESHOLDS:
        s = scores_at(y, p, t)
        rows.append({"threshold": t, "macro_f1": s["macro_f1"],
                     "precision_1": s["precision_1"], "recall_1": s["recall_1"]})
    return pd.DataFrame(rows)


def best_threshold(y, p) -> float:
    """Threshold that maximises Macro-F1. Call it on out-of-fold training predictions only."""
    curve = threshold_curve(y, p)
    return float(curve.loc[curve["macro_f1"].idxmax(), "threshold"])
