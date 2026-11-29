"""Builds notebooks/q5e_final_test.ipynb: Q5(e), the single evaluation on the test partition.

Run only once, after tables/q5_frozen.json has been frozen (its SHA-256 is recorded below).
Nothing here tunes, selects or changes a model: the candidates, thresholds and the selection rule
are read from the frozen file, and the selected model is the one the rule chose on validation data.
"""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q5 (e) – Final evaluation on the test partition (run once)

Everything that decides the outcome was fixed before this notebook was run and is read from
`tables/q5_frozen.json`: the seven candidates with their
hyperparameters and decision thresholds, the selection criteria, the weights, the assigned
interpretability/simplicity scores and the selection rule. The rule selected its model on
cross-validation and validation evidence; **test results are reported, they do not change the
selection.**

Protocol (decided 2026-11-14): each frozen candidate is refitted on train + validation with its
frozen hyperparameters and threshold, then scored on the test partition once. For comparison the
validation scores of the same candidates (trained on the training partition only) are recomputed
here from the validation partition."""))

cells.append(code("""import json, subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from takehome.config import ROOT, SEED, TABLES
from takehome.data import bank_xy, load_test
from takehome.evaluate import scores_at
from takehome.models import build, make_dummy
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

frozen = json.loads((TABLES / "q5_frozen.json").read_text())
CANDIDATES = frozen["candidates"]
SELECTED = frozen["selected_model"]

# The frozen file must be exactly the version that was frozen before the test (recorded SHA-256).
import hashlib
FROZEN_SHA256 = "c7980cde90fec006343e4372b3da57b0638076b1ea6007fc9cec4c4dce29e02d"
assert hashlib.sha256((TABLES / "q5_frozen.json").read_bytes()).hexdigest() == FROZEN_SHA256, \\
    "tables/q5_frozen.json differs from the frozen version"
print("frozen file SHA-256 verified | frozen on", frozen["frozen_on"], "| selected:", SELECTED)
pd.DataFrame({n: {"params": json.dumps(c["params"]), "threshold": c["threshold"]} for n, c in CANDIDATES.items()}).T"""))

cells.append(md("""## Validation reference (models trained on the training partition)"""))
cells.append(code("""X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")
val_rows = {}
for name, c in CANDIDATES.items():
    m = build(c["builder"], c["params"]).fit(X_tr, y_tr)
    val_rows[name] = scores_at(y_va, m.predict_proba(X_va)[:, 1], c["threshold"])
val = pd.DataFrame(val_rows).T"""))

cells.append(md("""## The single test evaluation

The test partition is loaded here for the first and only time. Every candidate is refitted on
train + validation (32,940 rows) and scored at its frozen threshold. The majority-class dummy is
added as a reference line; it is not a candidate."""))
cells.append(code("""X_fit = pd.concat([X_tr, X_va]); y_fit = pd.concat([y_tr, y_va])
X_te, y_te = load_test("bank")
assert len(set(X_te.index) & set(X_fit.index)) == 0
print(f"refit rows: {len(y_fit):,} | test rows: {len(y_te):,} | test positive rate: {y_te.mean():.4f}")

test_rows, p_test = {}, {}
for name, c in CANDIDATES.items():
    m = build(c["builder"], c["params"]).fit(X_fit, y_fit)
    p_test[name] = m.predict_proba(X_te)[:, 1]
    test_rows[name] = scores_at(y_te, p_test[name], c["threshold"])
dummy = make_dummy().fit(X_fit, y_fit)
test_rows["dummy (reference)"] = scores_at(y_te, dummy.predict_proba(X_te)[:, 1], 0.5)
test = pd.DataFrame(test_rows).T

cols = ["accuracy", "macro_f1", "precision_1", "recall_1", "f1_1", "roc_auc", "pr_auc"]
results = test[cols].copy()
results.insert(0, "threshold", [CANDIDATES[n]["threshold"] if n in CANDIDATES else 0.5 for n in results.index])
results["selected"] = [n == SELECTED for n in results.index]
results = results.rename(columns={"precision_1": "precision_yes", "recall_1": "recall_yes", "f1_1": "f1_yes"})
save_table(results.reset_index().rename(columns={"index": "model"}), "q5e_test_results",
           "Q5(e): single test evaluation of the frozen candidates (refitted on train + validation, frozen thresholds).",
           float_format="%.4f")
results.sort_values("macro_f1", ascending=False)"""))

cells.append(md("""## Validation versus test"""))
cells.append(code("""cmp = pd.DataFrame({
    "val_macro_f1": val["macro_f1"], "test_macro_f1": test.loc[list(CANDIDATES), "macro_f1"],
    "val_roc_auc": val["roc_auc"], "test_roc_auc": test.loc[list(CANDIDATES), "roc_auc"],
    "val_pr_auc": val["pr_auc"], "test_pr_auc": test.loc[list(CANDIDATES), "pr_auc"],
})
cmp["macro_f1_change"] = cmp.test_macro_f1 - cmp.val_macro_f1
cmp["val_rank"] = cmp.val_macro_f1.rank(ascending=False).astype(int)
cmp["test_rank"] = cmp.test_macro_f1.rank(ascending=False).astype(int)
save_table(cmp.reset_index().rename(columns={"index": "model"}), "q5e_val_vs_test",
           "Q5(e): validation (trained on train) versus test (refitted on train + validation) scores of the frozen candidates.",
           float_format="%.4f")
cmp.sort_values("test_macro_f1", ascending=False)"""))

cells.append(md("""## Uncertainty of the test differences

Same paired bootstrap as Q5(c), now on the test partition: sampling unit one test row (one call),
2,000 resamples, 95 % percentile interval of Macro-F1(selected) − Macro-F1(other). This describes
the uncertainty of the reported test numbers; it is not used to re-select."""))
cells.append(code("""def macro_f1_counts(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(1); fp = ((pred == 1) & (y == 0)).sum(1)
    fn = ((pred == 0) & (y == 1)).sum(1); tn = ((pred == 0) & (y == 0)).sum(1)
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2

y_np = y_te.to_numpy()
pred = {n: (p_test[n] >= CANDIDATES[n]["threshold"]).astype(int) for n in CANDIDATES}
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(y_np), size=(2000, len(y_np)))
yb = y_np[idx]
rows = []
for n in CANDIDATES:
    if n == SELECTED:
        continue
    d = macro_f1_counts(yb, pred[SELECTED][idx]) - macro_f1_counts(yb, pred[n][idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"selected": SELECTED, "other": n,
                 "observed_diff": test.loc[SELECTED, "macro_f1"] - test.loc[n, "macro_f1"],
                 "ci95_low": lo, "ci95_high": hi, "share_selected_better": (d > 0).mean(),
                 "interval_excludes_0": bool(lo > 0 or hi < 0)})
test_boot = pd.DataFrame(rows)
save_table(test_boot, "q5e_test_bootstrap",
           f"Q5(e): paired bootstrap 95% intervals on the test partition, Macro-F1({SELECTED}) minus each other candidate (2,000 resamples, unit: test row = one call).",
           float_format="%.4f")
test_boot"""))

cells.append(md("""## Confusion matrix of the selected model on test"""))
cells.append(code("""cm = confusion_matrix(y_te, pred[SELECTED], labels=[0, 1])
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
ax.grid(False)
ax.set_title(f"{SELECTED}, test, threshold {CANDIDATES[SELECTED]['threshold']}", fontsize=8)
fig.tight_layout(); save_figure(fig, "q5e_confusion_selected"); plt.show()
print(cm)"""))

cells.append(md("""Written interpretation is in the report (section 7)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
