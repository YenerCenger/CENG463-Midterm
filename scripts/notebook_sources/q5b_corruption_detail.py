"""Builds notebooks/q5b_corruption_detail.ipynb: a supplement to Q5(b) on the validation partition.

It explains *how* the frozen candidates fail under hidden features (precision, recall, share of
"yes" predictions, mean predicted probability). It is a separate notebook on purpose: re-running
q5_robustness_selection.ipynb would rewrite tables/q5_frozen.json, which must stay as it
was frozen. This notebook reads the frozen candidates and writes no selection file.
"""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q5 (b) supplement – How the candidates degrade under hidden features

Same scenario, severities, masks and seeds as in `q5_robustness_selection.ipynb` (the corruption
function is copied unchanged); candidates and thresholds are read from `tables/q5_frozen.json`.
Validation partition only; the test partition is not used. A consistency check asserts that the
Macro-F1 and recall reproduce `tables/q5_robustness.csv`."""))

cells.append(code("""import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from takehome.config import SEED, TABLES
from takehome.data import bank_xy
from takehome.evaluate import scores_at
from takehome.models import build
from takehome.prep import CATEGORICAL, NUMERIC
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
CANDIDATES = json.loads((TABLES / "q5_frozen.json").read_text())["candidates"]
X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")
SEVERITIES = [0.0, 0.1, 0.2, 0.4, 0.6]
N_MASKS = 5
feat_cols = NUMERIC + CATEGORICAL

def corrupt(X, severity, rep):   # identical to q5_robustness_selection.ipynb
    rng = np.random.default_rng([SEED, int(severity * 1000), rep])
    Xc = X.copy()
    Xc[NUMERIC] = Xc[NUMERIC].astype(float)
    hide = rng.random((len(Xc), len(feat_cols))) < severity
    for j, col in enumerate(feat_cols):
        if col in NUMERIC:
            Xc.loc[hide[:, j], col] = np.nan
        else:
            Xc.loc[hide[:, j], col] = "unknown"
    return Xc"""))

cells.append(code("""fitted = {n: build(c["builder"], c["params"]).fit(X_tr, y_tr) for n, c in CANDIDATES.items()}
rows = []
for s in SEVERITIES:
    for rep in range(1 if s == 0 else N_MASKS):
        Xc = corrupt(X_va, s, rep)
        for name, m in fitted.items():
            t = CANDIDATES[name]["threshold"]
            p = m.predict_proba(Xc)[:, 1]
            sc = scores_at(y_va, p, t)
            rows.append({"model": name, "severity": s, "mask": rep, "macro_f1": sc["macro_f1"],
                         "precision_yes": sc["precision_1"], "recall_yes": sc["recall_1"],
                         "share_predicted_yes": float((p >= t).mean()), "mean_probability": float(p.mean())})
raw = pd.DataFrame(rows)
detail = raw.groupby(["model", "severity"])[["macro_f1", "precision_yes", "recall_yes",
                                              "share_predicted_yes", "mean_probability"]].mean().reset_index()

# Consistency with the Q5(b) table that the frozen selection used
ref = pd.read_csv(TABLES / "q5_robustness.csv")
chk = detail.merge(ref, on=["model", "severity"])
assert np.allclose(chk.macro_f1, chk.macro_f1_mean) and np.allclose(chk.recall_yes, chk.recall_yes_mean), "does not reproduce q5_robustness"
print("reproduces tables/q5_robustness.csv (Macro-F1 and recall):", len(chk), "rows")

save_table(detail, "q5_robustness_detail",
           f"Q5(b) supplement: validation precision and recall of the yes class, share of clients predicted yes and mean predicted probability under hidden features (mean over masks; true yes rate {y_va.mean():.3f}).",
           float_format="%.3f")
detail[detail.severity.isin([0.0, 0.2, 0.6])].pivot(index="model", columns="severity",
                                                     values=["precision_yes", "recall_yes", "share_predicted_yes", "mean_probability"]).round(3)"""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for name in CANDIDATES:
    sub = detail[detail.model == name]
    for ax, col in zip(axes, ["precision_yes", "recall_yes", "share_predicted_yes"]):
        ax.plot(sub.severity, sub[col], marker="o", ms=3, label=name)
axes[2].axhline(y_va.mean(), color="k", ls=":", lw=0.8, label="true yes rate")
for ax, title in zip(axes, ["precision (yes)", "recall (yes)", "share predicted yes"]):
    ax.set_xlabel("share of hidden feature values"); ax.set_title(title)
axes[2].legend(fontsize=6.5)
fig.tight_layout(); save_figure(fig, "q5_robustness_detail"); plt.show()"""))

cells.append(md("""Written interpretation is in the report (section 6, Q5b)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
