"""Builds notebooks/q5_robustness_selection.ipynb: Q5 (a)-(d). The test split is NOT used here;
the single final test evaluation (Q5e) is a separate notebook run only after the models are frozen."""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q5 (a–d) – Robustness, statistical comparison and model selection

Candidates are the finalized classifiers of Q2 and Q4, rebuilt from `tables/q2_finalized.json` and
`tables/q4_finalized.json` with their hyperparameters **and** decision thresholds unchanged. Nothing
in this notebook re-tunes a model. Data: Bank Marketing training partition (cross-validation) and
validation partition (robustness, bootstrap). The test partition is not loaded; it is used once,
in `q5e_final_test.ipynb`, after the selection rule below has been frozen."""))

cells.append(code("""import json, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from takehome.config import SEED, TABLES
from takehome.data import bank_xy
from takehome.evaluate import scores_at
from takehome.models import build
from takehome.prep import CATEGORICAL, NUMERIC
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
SMOKE = os.environ.get("Q5_SMOKE") == "1"   # fewer repetitions, for debugging the notebook only
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")

q2 = json.loads((TABLES / "q2_finalized.json").read_text())
q4 = json.loads((TABLES / "q4_finalized.json").read_text())
CANDIDATES = {
    "logreg":            {"family": "linear",        "builder": "logreg",       **q2["logreg"]},
    "bernoulli_nb":      {"family": "probabilistic", "builder": "bernoulli_nb", **q2["bernoulli_nb"]},
    "knn":               {"family": "instance",      "builder": "knn",          **q2["knn"]},
    "tree":              {"family": "tree",          **q4["tree"]},
    "random_forest":     {"family": "ensemble",      **q4["random_forest"]},
    "adaboost":          {"family": "ensemble",      **q4["adaboost"]},
    "gradient_boosting": {"family": "ensemble",      **q4["gradient_boosting"]},
}
pd.DataFrame({n: {"family": c["family"], "params": json.dumps(c["params"]), "threshold": c["threshold"]}
              for n, c in CANDIDATES.items()}).T"""))

# ---------------- (a)
cells.append(md("""## (a) Cross-validation: mean and variation across folds

Same 5 stratified folds as in Q2 and Q4. Each candidate is refitted on 4 folds and scored on the
fifth; Macro-F1 uses the candidate's frozen threshold. The thresholds were chosen on out-of-fold
predictions over these same folds, so the Macro-F1 values are slightly optimistic, equally for all
candidates; ROC-AUC and PR-AUC do not depend on the threshold."""))
cells.append(code("""fold_rows, oof = [], {}
for name, c in CANDIDATES.items():
    p_oof = np.zeros(len(y_tr))
    for k, (tr, te) in enumerate(CV.split(X_tr, y_tr), start=1):
        m = build(c["builder"], c["params"]).fit(X_tr.iloc[tr], y_tr.iloc[tr])
        p = m.predict_proba(X_tr.iloc[te])[:, 1]
        p_oof[te] = p
        s = scores_at(y_tr.iloc[te], p, c["threshold"])
        fold_rows.append({"model": name, "fold": k, "macro_f1": s["macro_f1"], "roc_auc": s["roc_auc"], "pr_auc": s["pr_auc"],
                          "recall_yes": s["recall_1"], "precision_yes": s["precision_1"]})
    oof[name] = p_oof
folds = pd.DataFrame(fold_rows)
cv_summary = (folds.groupby("model")[["macro_f1", "roc_auc", "pr_auc"]].agg(["mean", "std"]))
cv_summary.columns = [f"{a}_{b}" for a, b in cv_summary.columns]
cv_summary = cv_summary.loc[list(CANDIDATES)].reset_index()
save_table(folds, "q5_cv_folds", "Q5(a): per-fold scores of the frozen candidates (5-fold CV, training partition).", float_format="%.4f")
save_table(cv_summary, "q5_cv_summary", "Q5(a): cross-validation mean and standard deviation across folds.", float_format="%.4f")
cv_summary.sort_values("macro_f1_mean", ascending=False)"""))

cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
order = cv_summary.sort_values("macro_f1_mean").model.tolist()
for ax, metric in zip(axes, ["macro_f1", "pr_auc"]):
    data = [folds.loc[folds.model == n, metric] for n in order]
    ax.boxplot(data, orientation="horizontal", tick_labels=order)
    for i, d in enumerate(data, start=1):
        ax.scatter(d, np.full(len(d), i), s=10, color="k", zorder=3)
    ax.set_xlabel(f"{metric} per fold")
axes[0].set_title("Macro-F1 at frozen threshold"); axes[1].set_title("PR-AUC (threshold-free)")
fig.tight_layout(); save_figure(fig, "q5_cv_folds"); plt.show()

# Fold-wise ranks: does the same model win in every fold?
ranks = folds.pivot(index="fold", columns="model", values="macro_f1").rank(axis=1, ascending=False)
save_table(ranks.reset_index(), "q5_cv_fold_ranks", "Rank of each candidate within each fold (Macro-F1, 1 = best).", float_format="%.0f")
ranks"""))

# ---------------- (b)
cells.append(md("""## (b) Robustness: missing information at prediction time

Scenario: when a call list is scored, some fields are not available for some clients (not yet
collected, failed data entry). At severity *s* every feature of every validation row is hidden
independently with probability *s*. Hidden numeric values become missing (the pipelines' training
medians are imputed); hidden categorical values become `"unknown"`, the code the bank itself uses
for missing categorical information. Severities 0, 0.1, 0.2, 0.4 and 0.6, five random masks per
severity (seeded); **the same masks and the same validation rows are used for every model**.
Models are trained once on the clean training partition."""))
cells.append(code("""fitted = {n: build(c["builder"], c["params"]).fit(X_tr, y_tr) for n, c in CANDIDATES.items()}
SEVERITIES = [0.0, 0.1, 0.2, 0.4, 0.6]
N_MASKS = 2 if SMOKE else 5
feat_cols = NUMERIC + CATEGORICAL

def corrupt(X, severity, rep):
    rng = np.random.default_rng([SEED, int(severity * 1000), rep])
    Xc = X.copy()
    Xc[NUMERIC] = Xc[NUMERIC].astype(float)  # integer columns cannot hold NaN
    hide = rng.random((len(Xc), len(feat_cols))) < severity
    for j, col in enumerate(feat_cols):
        if col in NUMERIC:
            Xc.loc[hide[:, j], col] = np.nan
        else:
            Xc.loc[hide[:, j], col] = "unknown"
    return Xc

rob_rows = []
for s in SEVERITIES:
    for rep in range(1 if s == 0 else N_MASKS):
        Xc = corrupt(X_va, s, rep)
        for name, m in fitted.items():
            sc = scores_at(y_va, m.predict_proba(Xc)[:, 1], CANDIDATES[name]["threshold"])
            rob_rows.append({"model": name, "severity": s, "mask": rep, "macro_f1": sc["macro_f1"],
                             "roc_auc": sc["roc_auc"], "recall_yes": sc["recall_1"], "precision_yes": sc["precision_1"]})
rob = pd.DataFrame(rob_rows)
rob_summary = rob.groupby(["model", "severity"])[["macro_f1", "roc_auc", "recall_yes"]].agg(["mean", "std"]).reset_index()
rob_summary.columns = ["_".join(c).strip("_") for c in rob_summary.columns]
save_table(rob_summary, "q5_robustness", "Q5(b): validation Macro-F1 and ROC-AUC under increasing rates of hidden features (mean and sd over masks).", float_format="%.4f")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for name in CANDIDATES:
    sub = rob_summary[rob_summary.model == name]
    axes[0].errorbar(sub.severity, sub.macro_f1_mean, yerr=sub.macro_f1_std.fillna(0), marker="o", ms=3, capsize=2, label=name)
    axes[1].errorbar(sub.severity, sub.roc_auc_mean, yerr=sub.roc_auc_std.fillna(0), marker="o", ms=3, capsize=2, label=name)
axes[0].set_ylabel("Macro-F1 (frozen threshold)"); axes[1].set_ylabel("ROC-AUC")
for ax in axes:
    ax.set_xlabel("share of hidden feature values"); ax.legend(fontsize=6.5)
axes[0].set_title("Macro-F1 versus corruption severity"); axes[1].set_title("ROC-AUC versus corruption severity")
fig.tight_layout(); save_figure(fig, "q5_robustness"); plt.show()

clean = rob_summary[rob_summary.severity == 0].set_index("model").macro_f1_mean
drop = pd.DataFrame({"clean_macro_f1": clean,
                     **{f"drop_at_{s}": clean - rob_summary[rob_summary.severity == s].set_index("model").macro_f1_mean for s in SEVERITIES[1:]}})
drop["mean_drop"] = drop[[f"drop_at_{s}" for s in SEVERITIES[1:]]].mean(axis=1)
save_table(drop.reset_index().rename(columns={"index": "model"}), "q5_robustness_drop", "Q5(b): loss of validation Macro-F1 relative to clean data.", float_format="%.4f")
drop.sort_values("mean_drop")"""))

# ---------------- (c)
cells.append(md("""## (c) Paired bootstrap confidence intervals for model differences

Sampling unit: one **validation row** (one call). Each resample draws 8,235 rows with replacement;
both models are scored on the *same* resampled rows (paired), using their frozen thresholds, and
the difference in Macro-F1 is recorded. 2,000 resamples, 95 % percentile interval. Two comparisons:
the two candidates with the highest CV Macro-F1, and the highest-CV candidate against logistic
regression (the simplest strong model)."""))
cells.append(code("""B = 200 if SMOKE else 2000
p_val = {n: m.predict_proba(X_va)[:, 1] for n, m in fitted.items()}
pred_val = {n: (p_val[n] >= CANDIDATES[n]["threshold"]).astype(int) for n in CANDIDATES}
y_np = y_va.to_numpy()

def macro_f1_counts(y, pred):
    # vectorised over rows of y / pred (shape: resamples x n)
    tp = ((pred == 1) & (y == 1)).sum(1); fp = ((pred == 1) & (y == 0)).sum(1)
    fn = ((pred == 0) & (y == 1)).sum(1); tn = ((pred == 0) & (y == 0)).sum(1)
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f1_pos + f1_neg) / 2

rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(y_np), size=(B, len(y_np)))
yb = y_np[idx]

ranked = cv_summary.sort_values("macro_f1_mean", ascending=False).model.tolist()
pairs = [(ranked[0], ranked[1])]
if "logreg" not in pairs[0]:
    pairs.append((ranked[0], "logreg"))
boot_rows, diffs = [], {}
for a, b in pairs:
    fa = macro_f1_counts(yb, pred_val[a][idx]); fb = macro_f1_counts(yb, pred_val[b][idx])
    d = fa - fb
    diffs[(a, b)] = d
    obs = macro_f1_counts(y_np[None, :], pred_val[a][None, :])[0] - macro_f1_counts(y_np[None, :], pred_val[b][None, :])[0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    boot_rows.append({"model_A": a, "model_B": b, "observed_diff_A_minus_B": obs, "ci95_low": lo, "ci95_high": hi,
                      "share_resamples_A_better": (d > 0).mean(), "resamples": B, "sampling_unit": "validation row (call)"})
boot = pd.DataFrame(boot_rows)
save_table(boot, "q5_bootstrap", "Q5(c): paired bootstrap 95% intervals for differences in validation Macro-F1.", float_format="%.4f")

fig, axes = plt.subplots(1, len(diffs), figsize=(5 * len(diffs), 3))
axes = np.atleast_1d(axes)
for ax, ((a, b), d) in zip(axes, diffs.items()):
    ax.hist(d, bins=50, color="#4C72B0", alpha=0.8)
    ax.axvline(0, color="k", lw=0.8)
    for q in np.percentile(d, [2.5, 97.5]):
        ax.axvline(q, color="red", ls="--", lw=0.8)
    ax.set_title(f"Macro-F1({a}) - Macro-F1({b})", fontsize=8); ax.set_xlabel("difference")
fig.tight_layout(); save_figure(fig, "q5_bootstrap"); plt.show()
boot"""))

cells.append(md("""For context, the same paired bootstrap for every candidate against the highest-CV candidate:"""))
cells.append(code("""ref = ranked[0]
all_rows = []
for n in CANDIDATES:
    if n == ref:
        continue
    d = macro_f1_counts(yb, pred_val[ref][idx]) - macro_f1_counts(yb, pred_val[n][idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    all_rows.append({"reference": ref, "other": n, "mean_diff": d.mean(), "ci95_low": lo, "ci95_high": hi,
                     "interval_excludes_0": bool(lo > 0 or hi < 0)})
boot_all = pd.DataFrame(all_rows)
save_table(boot_all, "q5_bootstrap_all", f"Q5(c): paired bootstrap differences in validation Macro-F1, {ref} minus each other candidate.", float_format="%.4f")
boot_all"""))

# ---------------- (d)
cells.append(md("""## (d) Multi-criteria selection

Five criteria. Three are **measured** (CV Macro-F1, robustness = mean Macro-F1 loss over the
corruption severities, cost = training time + inference time). Two are **assigned scores** on a
1–5 scale, defined in the dictionaries below with the rule used:

* *Interpretability*: 5 = global, readable parameters (coefficients, per-feature likelihood
  ratios); 3 = a single tree too deep to read whole but with traceable paths; 2 = instance-based
  (explains by neighbours); 1 = ensembles of hundreds of trees (post-hoc explanation only).
* *Implementation complexity* (higher = simpler): 5 = one model on the shared Q1 pipeline with
  ≤ 2 tuned hyperparameters; 4 = needs an extra preprocessing step or ≥ 3 tuned settings;
  3 = ensemble with ≥ 3 interacting settings; 2 = sequential ensemble with long training.

Each criterion is min–max normalised to [0, 1] across candidates (1 = best), then combined with
the weights below. The weights and the assigned scores are the analyst's choices and are reported
as such; the sensitivity analysis checks whether they decide the outcome."""))
cells.append(code("""INTERPRETABILITY = {"logreg": 5, "bernoulli_nb": 5, "knn": 2, "tree": 3, "random_forest": 1, "adaboost": 1, "gradient_boosting": 1}
SIMPLICITY = {"logreg": 5, "bernoulli_nb": 4, "knn": 5, "tree": 4, "random_forest": 3, "adaboost": 2, "gradient_boosting": 3}
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15, "simplicity": 0.10}

def timed(name):
    c = CANDIDATES[name]; fits, preds = [], []
    for _ in range(1 if SMOKE else 3):
        m = build(c["builder"], c["params"])
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); fits.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); m.predict_proba(X_va); preds.append(time.perf_counter() - t0)
    return np.median(fits), 1000 * np.median(preds) / len(X_va)

cost = pd.DataFrame([dict(zip(["train_time_s", "inference_s_per_1000"], timed(n)), model=n) for n in CANDIDATES]).set_index("model")
crit = pd.DataFrame({
    "cv_macro_f1": cv_summary.set_index("model").macro_f1_mean,
    "cv_macro_f1_sd": cv_summary.set_index("model").macro_f1_std,
    "robustness_mean_drop": drop["mean_drop"],
    "train_time_s": cost.train_time_s,
    "inference_s_per_1000": cost.inference_s_per_1000,
    "interpretability_score": pd.Series(INTERPRETABILITY),
    "simplicity_score": pd.Series(SIMPLICITY),
}).loc[list(CANDIDATES)]

def normalise(col, higher_is_better):
    v = col.astype(float)
    span = v.max() - v.min()
    z = (v - v.min()) / span if span > 0 else v * 0 + 1
    return z if higher_is_better else 1 - z

def criterion_scores(crit):
    # cost: log of total time, so a 10x faster model gains the same everywhere on the scale
    total_cost = np.log10(crit.train_time_s + crit.inference_s_per_1000 * len(X_va) / 1000)
    return pd.DataFrame({
        "performance": normalise(crit.cv_macro_f1, True),
        "robustness": normalise(crit.robustness_mean_drop, False),
        "interpretability": normalise(crit.interpretability_score, True),
        "cost": normalise(total_cost, False),
        "simplicity": normalise(crit.simplicity_score, True),
    })

S = criterion_scores(crit)
def total(S, w):
    w = pd.Series(w) / sum(w.values())
    return (S[w.index] * w).sum(axis=1)
crit["weighted_total"] = total(S, WEIGHTS)
crit["rank"] = crit.weighted_total.rank(ascending=False).astype(int)
selection = pd.concat([crit, S.add_prefix("norm_")], axis=1).sort_values("rank")
save_table(selection.reset_index().rename(columns={"index": "model"}), "q5_selection",
           "Q5(d): multi-criteria selection table (measured and assigned criteria, normalised scores, weighted total).", float_format="%.4f")
print("weights:", WEIGHTS)
selection"""))

cells.append(md("""### Sensitivity of the choice to the weights

1. **One at a time**: each weight is multiplied by 0.5 and by 2 (others rescaled to sum to 1).
2. **Named scenarios**: equal weights, performance only, a "deployment" profile and an
   "explainability" profile.
3. **Random weights**: 10,000 weight vectors drawn uniformly from the simplex (Dirichlet(1,…,1));
   the share of draws in which each candidate ranks first."""))
cells.append(code("""base_winner = crit.weighted_total.idxmax()
rows = []
for k in WEIGHTS:
    for f in [0.5, 2.0]:
        w = dict(WEIGHTS); w[k] = w[k] * f
        t = total(S, w)
        rows.append({"change": f"{k} x{f}", "winner": t.idxmax(), "runner_up": t.sort_values().index[-2],
                     "margin": t.max() - t.sort_values().iloc[-2], "winner_changes": t.idxmax() != base_winner})
scenarios = {
    "equal weights": {k: 1 for k in WEIGHTS},
    "performance only": {"performance": 1, "robustness": 0, "interpretability": 0, "cost": 0, "simplicity": 0},
    "deployment (perf 0.3, robust 0.3, cost 0.3, simple 0.1)": {"performance": 0.3, "robustness": 0.3, "interpretability": 0, "cost": 0.3, "simplicity": 0.1},
    "explainability (perf 0.3, interp 0.5, simple 0.2)": {"performance": 0.3, "robustness": 0, "interpretability": 0.5, "cost": 0, "simplicity": 0.2},
}
for label, w in scenarios.items():
    t = total(S, w)
    rows.append({"change": label, "winner": t.idxmax(), "runner_up": t.sort_values().index[-2],
                 "margin": t.max() - t.sort_values().iloc[-2], "winner_changes": t.idxmax() != base_winner})
sens = pd.DataFrame(rows)
save_table(sens, "q5_sensitivity", f"Q5(d): weight sensitivity (baseline winner: {base_winner}).", float_format="%.4f")

rng = np.random.default_rng(SEED)
W = rng.dirichlet(np.ones(len(WEIGHTS)), size=1000 if SMOKE else 10000)
totals = S[list(WEIGHTS)].to_numpy() @ W.T
winners = pd.Series(np.array(S.index)[totals.argmax(0)]).value_counts(normalize=True).rename("share_of_random_weightings_won")
save_table(winners.reset_index().rename(columns={"index": "model"}), "q5_random_weights", "Q5(d): share of 10,000 random weight vectors in which each candidate ranks first.", float_format="%.4f")

fig, ax = plt.subplots(figsize=(6, 3))
winners.reindex(list(CANDIDATES)).fillna(0).plot.barh(ax=ax, color="#4C72B0")
ax.set_xlabel("share of random weightings in which the model wins"); ax.set_title("Weight sensitivity (Dirichlet)")
fig.tight_layout(); save_figure(fig, "q5_weight_sensitivity"); plt.show()
print("baseline winner:", base_winner)
display(winners.round(4))
sens"""))

cells.append(md("""## Frozen selection rule (for Q5e)

Written to `tables/q5_frozen.json` before any test data is read: the candidates with their
hyperparameters and thresholds, the criteria, the weights, and the rule *"the selected model is
the candidate with the highest weighted total in the table above"*. Q5e evaluates every frozen
candidate on the test partition once (after refitting it on train + validation with the frozen
hyperparameters and threshold) and reports the result for the model this rule selects; test
results do not change the selection."""))
cells.append(code("""frozen = {
    "frozen_on": time.strftime("%Y-%m-%d %H:%M"),
    "candidates": {n: {"builder": c["builder"], "params": c["params"], "threshold": c["threshold"]} for n, c in CANDIDATES.items()},
    "weights": WEIGHTS, "interpretability_scores": INTERPRETABILITY, "simplicity_scores": SIMPLICITY,
    "selection_rule": "highest weighted total of normalised criteria (q5_selection)",
    "refit_before_test": "after freezing, every candidate is refitted on train + validation with its frozen hyperparameters and threshold, then evaluated once on test (decided 2026-11-14)",
    "selected_model": base_winner,
}
if not SMOKE:
    (TABLES / "q5_frozen.json").write_text(json.dumps(frozen, indent=2, default=str))
print(json.dumps({k: frozen[k] for k in ["selected_model", "weights", "selection_rule"]}, indent=2))"""))

cells.append(md("""Written interpretation for (a)–(d) is in the report."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
