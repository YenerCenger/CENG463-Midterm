"""Builds notebooks/q2_classification.ipynb (run inside the project with uv)."""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q2 – Classification algorithms and error analysis

Same data and partitions as Q1 (Bank Marketing, `duration` excluded). Protocol for every candidate:
hyperparameters are chosen by 5-fold stratified cross-validation on the **training** partition
(seed 463) using **PR-AUC (average precision)**, a threshold-free score of how well the positive
class is ranked; the chosen configuration is refitted on the whole
training partition, and only then evaluated on the **validation** partition. The test partition is
not loaded."""))

cells.append(code("""import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from takehome.config import SEED, TABLES
from takehome.data import bank_xy
from takehome.evaluate import best_threshold, scores_at, threshold_curve
from takehome.models import (make_bernoulli_nb, make_dummy, make_gaussian_nb, make_knn, make_lr,
                             oversample)
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SELECT = "average_precision"  # hyperparameter selection metric (threshold-free)

X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")
print("train", X_tr.shape, "positive rate", round(y_tr.mean(), 4), "| val", X_va.shape, "positive rate", round(y_va.mean(), 4))"""))

# ---------------- (a)(b)
cells.append(md("""## (a, b) Models and hyperparameter search

| Model | Representation | Hyperparameters searched |
|---|---|---|
| Majority dummy | none (ignores features) | none |
| Logistic regression | scaled numerics + one-hot (Q1 pipeline) | `C`, `class_weight` |
| k-NN | scaled numerics + one-hot (Q1 pipeline) | `n_neighbors`, `weights` |
| Bernoulli NB | all-binary: quantile-binned numerics + one-hot | `alpha` (smoothing), `n_bins` (representation) |
| Gaussian NB | scaled numerics + one-hot (representation comparison) | `var_smoothing` |

Bernoulli NB is the variant matched to an all-binary representation; Gaussian NB on the same
one-hot matrix as LR is included as a controlled representation comparison."""))

cells.append(code("""SEARCHES = {
    "logreg": (make_lr(), {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "clf__class_weight": [None, "balanced"]}),
    "knn": (make_knn(), {"clf__n_neighbors": [1, 5, 15, 35, 75, 151, 301, 501], "clf__weights": ["uniform", "distance"]}),
    "bernoulli_nb": (make_bernoulli_nb(), {"prep__columns__num__kbinsdiscretizer__n_bins": [3, 5, 10, 20],
                                            "clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]}),
    "gaussian_nb": (make_gaussian_nb(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1]}),
}

searches, grid_rows = {}, []
for name, (model, grid) in SEARCHES.items():
    t0 = time.perf_counter()
    gs = GridSearchCV(model, grid, cv=CV, scoring=SELECT, n_jobs=-1, refit=True, return_train_score=True)
    gs.fit(X_tr, y_tr)
    searches[name] = gs
    res = pd.DataFrame(gs.cv_results_)
    keep = ["params", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time", "rank_test_score"]
    res = res[keep].assign(model=name)
    res["params"] = res["params"].apply(lambda d: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items()))
    grid_rows.append(res)
    print(f"{name:13s} {len(res):2d} configs, {time.perf_counter() - t0:5.1f} s, best CV PR-AUC {gs.best_score_:.4f} with {gs.best_params_}")

grid_all = pd.concat(grid_rows)[["model", "params", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time", "rank_test_score"]]
grid_all.columns = ["model", "configuration", "train_pr_auc", "cv_pr_auc", "cv_sd", "fit_time_s", "rank"]
save_table(grid_all, "q2_grid", "Q2 hyperparameter search: 5-fold CV PR-AUC (average precision) on the training partition.", float_format="%.4f")
grid_all.sort_values(["model", "rank"])"""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(10, 3))
lr_res = pd.DataFrame(searches["logreg"].cv_results_)
cw_label = lr_res.param_clf__class_weight.apply(lambda v: "balanced" if v == "balanced" else "None")
for cw, style in [("None", "o-"), ("balanced", "s--")]:
    sub = lr_res[cw_label == cw]
    axes[0].errorbar(sub.param_clf__C.astype(float), sub.mean_test_score, yerr=sub.std_test_score, fmt=style, label=f"class_weight={cw}", capsize=2)
axes[0].set_xscale("log"); axes[0].set_xlabel("C"); axes[0].set_title("Logistic regression")
knn_res = pd.DataFrame(searches["knn"].cv_results_)
for w, style in [("uniform", "o-"), ("distance", "s--")]:
    sub = knn_res[knn_res.param_clf__weights == w]
    axes[1].plot(sub.param_clf__n_neighbors.astype(int), sub.mean_test_score, style, label=f"weights={w}")
    axes[1].plot(sub.param_clf__n_neighbors.astype(int), sub.mean_train_score, style, alpha=0.35, label=f"train, {w}")
axes[1].set_xscale("log"); axes[1].set_xlabel("n_neighbors"); axes[1].set_title("k-NN")
nb_res = pd.DataFrame(searches["bernoulli_nb"].cv_results_)
for b in [3, 5, 10, 20]:
    sub = nb_res[nb_res["param_prep__columns__num__kbinsdiscretizer__n_bins"] == b]
    axes[2].plot(sub.param_clf__alpha.astype(float), sub.mean_test_score, "o-", label=f"n_bins={b}")
axes[2].set_xscale("log"); axes[2].set_xlabel("alpha"); axes[2].set_title("Bernoulli NB")
for ax in axes:
    ax.set_ylabel("PR-AUC (CV; faded: train)"); ax.legend(fontsize=6.5)
fig.tight_layout()
save_figure(fig, "q2_tuning_curves")
plt.show()"""))

# ---------------- thresholds
cells.append(md("""### Decision threshold

The search ranks configurations by PR-AUC, which does not depend on a threshold. Hard predictions
still need one, and with an 11 % positive class the default 0.5 is arbitrary. For each tuned model the threshold that
maximises Macro-F1 is chosen on **out-of-fold training predictions** (5-fold, same folds) and then
applied unchanged to the validation partition."""))
cells.append(code("""finalized = {"dummy": make_dummy().fit(X_tr, y_tr)}
for name, gs in searches.items():
    finalized[name] = gs.best_estimator_

thresholds, oof, curves = {"dummy": 0.5}, {}, []
for name in ["logreg", "knn", "bernoulli_nb", "gaussian_nb"]:
    p_oof = cross_val_predict(clone(searches[name].best_estimator_), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    oof[name] = p_oof
    thresholds[name] = best_threshold(y_tr, p_oof)
    curves.append(threshold_curve(y_tr, p_oof).assign(model=name))
curves = pd.concat(curves)

fig, ax = plt.subplots(figsize=(6, 3.2))
for name, sub in curves.groupby("model"):
    ax.plot(sub.threshold, sub.macro_f1, label=f"{name} (best {thresholds[name]:.2f})")
ax.axvline(0.5, color="grey", ls=":", lw=0.8)
ax.set_xlabel("threshold"); ax.set_ylabel("out-of-fold Macro-F1"); ax.legend(fontsize=7)
ax.set_title("Threshold choice on out-of-fold training predictions")
save_figure(fig, "q2_threshold_curves")
plt.show()

lr_curve = curves.query("model == 'logreg' and threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]")[["threshold", "macro_f1", "precision_1", "recall_1"]]
save_table(lr_curve, "q2_threshold_logreg", "Logistic regression: out-of-fold precision/recall of the positive class at selected thresholds.")
print(thresholds)
lr_curve"""))

# ---------------- (c)
cells.append(md("## (c) Validation results"))
cells.append(code("""p_val = {name: m.predict_proba(X_va)[:, 1] for name, m in finalized.items()}
rows = []
for name, m in finalized.items():
    for label, t in [("0.5", 0.5), ("tuned", thresholds[name])]:
        if name == "dummy" and label == "tuned":
            continue
        rows.append({"model": name, "threshold": t, "threshold_rule": label} | scores_at(y_va, p_val[name], t))
val_table = pd.DataFrame(rows)
cv_best = {name: gs.best_score_ for name, gs in searches.items()} | {"dummy": np.nan}
val_table.insert(1, "cv_pr_auc", val_table.model.map(cv_best))
save_table(val_table, "q2_validation", "Q2 validation results for each finalized configuration, at threshold 0.5 and at the out-of-fold tuned threshold.", float_format="%.3f")
val_table"""))

cells.append(code("""best_params = {name: {k.split("__")[-1]: v for k, v in gs.best_params_.items()} for name, gs in searches.items()}
best_params["dummy"] = {}
# Selection rule for the finalized candidate = configuration + threshold, so it is ranked by the
# out-of-fold Macro-F1 *at its tuned threshold* (training data only), so the comparison uses the same Macro-F1 the report focuses on.
oof_tuned = {n: scores_at(y_tr, oof[n], thresholds[n])["macro_f1"] for n in oof}
oof_tuned["dummy"] = scores_at(y_tr, np.zeros(len(y_tr)), 0.5)["macro_f1"]
summary = pd.DataFrame([{"model": n, "best_params": json.dumps(best_params[n]), "threshold": thresholds[n],
                         "cv_pr_auc": cv_best[n], "oof_macro_f1_at_threshold": oof_tuned[n]} for n in finalized])
save_table(summary, "q2_finalized", "Finalized Q2 candidates: configuration chosen by CV PR-AUC, threshold and ranking by out-of-fold Macro-F1 (training data only).", float_format="%.4f")
(TABLES / "q2_finalized.json").write_text(json.dumps(
    {n: {"params": best_params[n], "threshold": thresholds[n], "oof_macro_f1_at_threshold": oof_tuned[n]}
     for n in finalized}, indent=2, default=str))
best_non_dummy = max(oof, key=lambda n: oof_tuned[n])
print("strongest non-tree classifier by out-of-fold Macro-F1 at its threshold (reference for Q4):", best_non_dummy)
summary.sort_values("oof_macro_f1_at_threshold", ascending=False)"""))

cells.append(code("""order = ["dummy", "logreg", "bernoulli_nb", "gaussian_nb", "knn"]
fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
for ax, name in zip(axes, order):
    pred = (p_val[name] >= thresholds[name]).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y_va, pred, labels=[0, 1]), display_labels=["no", "yes"]).plot(ax=ax, colorbar=False, values_format="d")
    ax.grid(False)
    ax.set_title(f"{name}\\nthreshold {thresholds[name]:.2f}", fontsize=8)
fig.tight_layout()
save_figure(fig, "q2_confusion_matrices")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for name in order[1:]:
    RocCurveDisplay.from_predictions(y_va, p_val[name], name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y_va, p_val[name], name=name, ax=axes[1])
axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
axes[1].axhline(y_va.mean(), color="k", ls=":", lw=0.8, label=f"prevalence {y_va.mean():.3f}")
axes[0].set_title("ROC (validation)"); axes[1].set_title("Precision-recall (validation)")
for ax in axes:
    ax.legend(fontsize=6.5)
fig.tight_layout()
save_figure(fig, "q2_roc_pr")
plt.show()"""))

# ---------------- (d)
cells.append(md("""## (d) Class imbalance: controlled interventions

Each comparison changes one thing only and keeps the threshold at 0.5, so the effect of the
intervention is not mixed with threshold tuning. Oversampling duplicates positive rows of the
**training rows only** (inside each CV fold for the CV column; the whole training partition for
the validation columns); validation rows are never resampled."""))
cells.append(code("""def cv_macro_f1_oversampled(model):
    scores = []
    for tr, te in CV.split(X_tr, y_tr):
        Xo, yo = oversample(X_tr.iloc[tr], y_tr.iloc[tr])
        m = clone(model).fit(Xo, yo)
        scores.append(scores_at(y_tr.iloc[te], m.predict_proba(X_tr.iloc[te])[:, 1])["macro_f1"])
    return np.mean(scores)

def cv_macro_f1_plain(model):
    p = cross_val_predict(clone(model), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    return np.mean([scores_at(y_tr.iloc[te], p[te])["macro_f1"] for _, te in CV.split(X_tr, y_tr)])

lr_C = best_params["logreg"]["C"]
knn_p = best_params["knn"]
nb_p = {"n_bins": best_params["bernoulli_nb"]["n_bins"], "alpha": best_params["bernoulli_nb"]["alpha"]}
variants = [
    ("logreg", "none", make_lr(C=lr_C), False),
    ("logreg", "class_weight=balanced", make_lr(C=lr_C, class_weight="balanced"), False),
    ("logreg", "oversampling (train only)", make_lr(C=lr_C), True),
    ("knn", "none", make_knn(**knn_p), False),
    ("knn", "oversampling (train only)", make_knn(**knn_p), True),
    ("bernoulli_nb", "none", make_bernoulli_nb(**nb_p), False),
    ("bernoulli_nb", "uniform class prior", make_bernoulli_nb(**nb_p, fit_prior=False), False),
]
rows = []
for model_name, intervention, model, resample in variants:
    Xf, yf = oversample(X_tr, y_tr) if resample else (X_tr, y_tr)
    m = clone(model).fit(Xf, yf)
    s = scores_at(y_va, m.predict_proba(X_va)[:, 1], 0.5)
    cvs = cv_macro_f1_oversampled(model) if resample else cv_macro_f1_plain(model)
    rows.append({"model": model_name, "intervention": intervention, "cv_macro_f1": cvs,
                 "val_accuracy": s["accuracy"], "val_macro_f1": s["macro_f1"],
                 "val_recall_no": s["recall_0"], "val_recall_yes": s["recall_1"], "val_precision_yes": s["precision_1"],
                 "val_missed_yes": int(round((1 - s["recall_1"]) * y_va.sum())), "val_false_alarms": int(round((1 - s["recall_0"]) * (1 - y_va).sum()))})
imbalance = pd.DataFrame(rows)
save_table(imbalance, "q2_imbalance", "Class-imbalance interventions at threshold 0.5 (CV on training folds; validation partition).", float_format="%.3f")
imbalance"""))

cells.append(code("""dummy_s = scores_at(y_va, p_val["dummy"], 0.5)
print(f"Majority dummy on validation: accuracy {dummy_s['accuracy']:.3f}, Macro-F1 {dummy_s['macro_f1']:.3f}, recall(yes) {dummy_s['recall_1']:.3f}")
lr_none = imbalance.query("model == 'logreg' and intervention == 'none'").iloc[0]
print(f"Logistic regression, no intervention: accuracy {lr_none.val_accuracy:.3f}, recall(yes) {lr_none.val_recall_yes:.3f}")"""))

# ---------------- (e)
cells.append(md("""## (e) Error analysis on validation

Candidate: the strongest finalized model (best out-of-fold Macro-F1 at its own threshold). Errors are listed
from validation rows only; the test partition is not used. The tables below give (1) the 10 most
confident false negatives and 10 most confident false positives, and (2) error rates by segment,
to connect errors to input characteristics."""))
cells.append(code("""cand = best_non_dummy
t = thresholds[cand]
va = X_va.copy()
va["y"] = y_va
va["p_yes"] = p_val[cand]
va["pred"] = (va.p_yes >= t).astype(int)
va["error"] = np.select([(va.y == 1) & (va.pred == 0), (va.y == 0) & (va.pred == 1)], ["FN", "FP"], "correct")
va["file_position"] = va.index  # original row number = chronological order of the calls
print(cand, "threshold", t, "| errors:", va.error.value_counts().to_dict())

show = ["error", "p_yes", "file_position", "age", "job", "contact", "month", "day_of_week", "campaign",
        "pdays", "previous", "poutcome", "euribor3m", "nr.employed"]
fn = va[va.error == "FN"].nsmallest(10, "p_yes")
fp = va[va.error == "FP"].nlargest(10, "p_yes")
examples = pd.concat([fn, fp])[show].reset_index().rename(columns={"index": "row"})
save_table(examples, "q2_error_examples", f"Q2 error analysis: 10 most confident false negatives and false positives of {cand} on validation.", float_format="%.3f")
examples"""))

cells.append(code("""MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
def segment_rates(col, bins=None):
    # numeric bands stay ordered intervals (low to high); month in calendar order
    if bins:
        key = pd.qcut(va[col], bins, duplicates="drop")
    elif col == "month":
        key = pd.Categorical(va[col], categories=[m for m in MONTHS if m in set(va[col])], ordered=True)
    else:
        key = va[col].astype(str)
    g = va.groupby(key, observed=True)
    return pd.DataFrame({
        "feature": col, "segment": g.size().index.astype(str),
        "n": g.size().values,
        "positive_rate": g["y"].mean().values,
        "fn_rate_among_yes": g.apply(lambda d: (d.error == "FN").sum() / max((d.y == 1).sum(), 1)).values,
        "fp_rate_among_no": g.apply(lambda d: (d.error == "FP").sum() / max((d.y == 0).sum(), 1)).values,
    })

segments = pd.concat([
    segment_rates("poutcome"), segment_rates("contact"), segment_rates("month"),
    segment_rates("euribor3m", bins=4), segment_rates("file_position", bins=5), segment_rates("campaign", bins=4),
])
save_table(segments, "q2_error_segments", f"Q2 error rates of {cand} by input segment (validation).", float_format="%.3f")
segments"""))

cells.append(md("""Written interpretation for (a)–(e), including which metric is most useful for this dataset,
the error categories and the proposed improvements, is in the report."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
