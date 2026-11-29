"""Builds notebooks/q4_trees_ensembles.ipynb (run inside the project with uv)."""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q4 – Decision trees, bagging and boosting

Same task, partitions and protocol as Q2: hyperparameters by 5-fold stratified CV on the training
partition (seed 463, selected by PR-AUC), decision threshold maximising Macro-F1 from out-of-fold training predictions, then a
single evaluation on the validation partition. Trees use the Q1 pipeline without scaling (imputation
+ one-hot). The reference is the strongest non-tree model of Q2 (logistic regression), rebuilt from
`tables/q2_finalized.json`. The test partition is not loaded."""))

cells.append(code("""import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import export_text, plot_tree

from takehome.config import SEED, TABLES
from takehome.data import bank_xy
from takehome.evaluate import best_threshold, scores_at
from takehome.models import build, make_ada, make_gb, make_rf, make_tree, tree_preprocessor
from takehome.prep import CATEGORICAL, NUMERIC
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SELECT = "average_precision"  # same selection metric as Q2
import os
SMOKE = os.environ.get("Q4_SMOKE") == "1"  # tiny grids, for debugging the notebook only
X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")
q2 = json.loads((TABLES / "q2_finalized.json").read_text())
print("reference from Q2:", q2["logreg"])"""))

# ---------------- (a) searches
cells.append(md("""## (a–d) Hyperparameter searches

| Model | Hyperparameters searched |
|---|---|
| Decision tree | `criterion` (Gini vs entropy), `max_depth`, `min_samples_leaf`, `ccp_alpha` (cost-complexity pruning), `class_weight` |
| Random forest | `n_estimators`, `max_depth`, `max_features` |
| AdaBoost | `n_estimators`, `learning_rate`, depth of the base tree |
| Gradient boosting | `n_estimators`, `learning_rate`, `max_depth` of each tree |

sklearn's `"log_loss"` criterion for trees is the same Shannon entropy as `"entropy"`, so only
`"entropy"` is searched."""))

cells.append(code("""SEARCHES = {
    "tree": (make_tree(), {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [3, 5, 8, 12, 20, None],
                           "clf__min_samples_leaf": [1, 10, 50, 200], "clf__ccp_alpha": [0.0, 1e-4, 1e-3],
                           "clf__class_weight": [None, "balanced"]}),
    "random_forest": (make_rf(), {"clf__n_estimators": [50, 100, 300, 600], "clf__max_depth": [3, 4, 6, 8, 12, None],
                                  "clf__max_features": ["sqrt", 0.3, 0.6]}),
    "adaboost": (make_ada(), {"clf__n_estimators": [200, 500, 1000, 2000], "clf__learning_rate": [0.1, 0.2, 0.5, 1.0],
                              "clf__estimator__max_depth": [1, 2]}),
    "gradient_boosting": (make_gb(), {"clf__n_estimators": [100, 300, 600], "clf__learning_rate": [0.03, 0.1, 0.3],
                                      "clf__max_depth": [1, 2, 3]}),
}

if SMOKE:
    SEARCHES = {n: (m, {k: v[:2] for k, v in g.items()}) for n, (m, g) in SEARCHES.items()}

searches, grid_rows = {}, []
for name, (model, grid) in SEARCHES.items():
    t0 = time.perf_counter()
    gs = GridSearchCV(model, grid, cv=CV, scoring=SELECT, n_jobs=-1, refit=True, return_train_score=True)
    gs.fit(X_tr, y_tr)
    searches[name] = gs
    res = pd.DataFrame(gs.cv_results_)
    res["configuration"] = res["params"].apply(lambda d: ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items()))
    grid_rows.append(res.assign(model=name)[["model", "configuration", "mean_train_score", "mean_test_score",
                                             "std_test_score", "mean_fit_time", "rank_test_score"]])
    print(f"{name:18s} {len(res):3d} configs, {time.perf_counter() - t0:6.1f} s, best CV PR-AUC {gs.best_score_:.4f} with {gs.best_params_}")

grid_all = pd.concat(grid_rows)
grid_all.columns = ["model", "configuration", "train_pr_auc", "cv_pr_auc", "cv_sd", "fit_time_s", "rank"]
save_table(grid_all, "q4_grid", "Q4 hyperparameter search: 5-fold CV PR-AUC (average precision) on the training partition.", float_format="%.4f")
grid_all.sort_values(["model", "rank"]).groupby("model").head(5)"""))

cells.append(code("""def on_edge(gs, grid):
    edge = []
    for k, values in grid.items():
        v = gs.best_params_[k]
        numeric = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if v in numeric and len(numeric) > 2 and v in (min(numeric), max(numeric)):
            edge.append(f"{k.split('__')[-1]}={v}")
    return edge
for name, (_, grid) in SEARCHES.items():
    print(f"{name:18s} best value on a grid edge: {on_edge(searches[name], grid) or 'none'}")"""))

# ---------------- (b) tree
cells.append(md("""## (b) Single decision tree

Gini versus entropy (best CV score per depth, other hyperparameters at their best), and a small
depth-3 tree for interpretation. The small tree uses the tuned criterion, `min_samples_leaf` and
`class_weight`, with depth limited to 3 so its paths can be read."""))
cells.append(code("""tree_res = pd.DataFrame(searches["tree"].cv_results_)
tree_res["depth"] = tree_res["param_clf__max_depth"].apply(lambda v: "None" if v is None or v != v else int(v))
# Per criterion and depth: the configuration with the best CV score, and the training score of that same configuration.
best_rows = tree_res.loc[tree_res.groupby(["param_clf__criterion", "depth"])["mean_test_score"].idxmax()]
crit = (best_rows[["param_clf__criterion", "depth", "mean_test_score", "mean_train_score"]]
        .rename(columns={"param_clf__criterion": "criterion", "mean_test_score": "best_cv_pr_auc",
                         "mean_train_score": "train_pr_auc_of_that_config"}).reset_index(drop=True))
save_table(crit, "q4_tree_criterion", "Decision tree: best CV PR-AUC per criterion and depth.", float_format="%.4f")

fig, ax = plt.subplots(figsize=(5.5, 3))
order = [d for d in [3, 5, 8, 12, 20, "None"] if d in set(crit.depth)]
for c, style in [("gini", "o-"), ("entropy", "s--")]:
    sub = crit[crit.criterion == c].set_index("depth").loc[order]
    ax.plot([str(d) for d in order], sub.best_cv_pr_auc, style, label=f"{c}, CV")
    ax.plot([str(d) for d in order], sub.train_pr_auc_of_that_config, style, alpha=0.35, label=f"{c}, train")
ax.set_xlabel("max_depth"); ax.set_ylabel("PR-AUC"); ax.legend(fontsize=7)
ax.set_title("Decision tree: criterion and depth")
save_figure(fig, "q4_tree_depth")
plt.show()
crit.pivot(index="depth", columns="criterion", values="best_cv_pr_auc").loc[order]"""))

cells.append(code("""bp = {k.split("__")[-1]: v for k, v in searches["tree"].best_params_.items()}
small = make_tree(criterion=bp["criterion"], max_depth=3, min_samples_leaf=bp["min_samples_leaf"],
                  class_weight=bp["class_weight"]).fit(X_tr, y_tr)
names = small.named_steps["prep"].named_steps["columns"].get_feature_names_out()
clf = small.named_steps["clf"]

fig, ax = plt.subplots(figsize=(13, 5.5))
plot_tree(clf, feature_names=names, class_names=["no", "yes"], filled=True, impurity=False,
          proportion=True, rounded=True, fontsize=7, ax=ax)
ax.set_title(f"Depth-3 tree ({bp['criterion']}), proportions shown on training rows")
save_figure(fig, "q4_small_tree")
plt.show()
print(export_text(clf, feature_names=list(names), decimals=3))"""))

cells.append(code("""# One row per leaf: the path, how many training rows reach it, and the class balance there.
t = clf.tree_
Xt_tr = small.named_steps["prep"].transform(X_tr)
Xt_va = small.named_steps["prep"].transform(X_va)
leaf_tr, leaf_va = clf.apply(Xt_tr), clf.apply(Xt_va)

def paths(node=0, conds=()):
    if t.children_left[node] == -1:
        yield node, conds
        return
    f, thr = names[t.feature[node]], t.threshold[node]
    yield from paths(t.children_left[node], conds + (f"{f} <= {thr:.3f}",))
    yield from paths(t.children_right[node], conds + (f"{f} > {thr:.3f}",))

rows = []
for leaf, conds in paths():
    m_tr, m_va = leaf_tr == leaf, leaf_va == leaf
    rows.append({"leaf": leaf, "path": " AND ".join(conds), "train_n": int(m_tr.sum()),
                 "train_positive_rate": y_tr[m_tr].mean(), "val_n": int(m_va.sum()),
                 "val_positive_rate": y_va[m_va].mean() if m_va.any() else np.nan,
                 "predicted": ["no", "yes"][int(np.argmax(t.value[leaf][0]))]})
leaves = pd.DataFrame(rows).sort_values("train_n", ascending=False)
save_table(leaves, "q4_tree_paths", "Depth-3 tree: every decision path with its training and validation class balance.", float_format="%.3f")
leaves"""))

cells.append(md("""Do the two criteria choose different splits? The same depth-3 tree is grown with Gini and with
entropy (other settings unchanged) and the internal nodes are compared in the same (pre-order)
position. `contact` has only two values, so `contact_cellular <= 0.5` and `contact_telephone > 0.5`
are the same split."""))
cells.append(code("""def splits(criterion):
    m = make_tree(criterion=criterion, max_depth=3, min_samples_leaf=bp["min_samples_leaf"],
                  class_weight=bp["class_weight"]).fit(X_tr, y_tr)
    tr = m.named_steps["clf"].tree_
    fn = m.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    path = m.named_steps["clf"].decision_path(m.named_steps["prep"].transform(X_tr)).tocsc()
    rows_of = lambda node: frozenset(path[:, node].indices)
    out = []
    for node in range(tr.node_count):
        if tr.children_left[node] != -1:
            # the training rows at the node and those sent left identify the split, whatever the column is called
            out.append((f"{fn[tr.feature[node]]} <= {tr.threshold[node]:.3f}", rows_of(node), rows_of(tr.children_left[node])))
    return out
g, e = splits("gini"), splits("entropy")
crit_splits = pd.DataFrame([{"node": i + 1, "gini_split": a[0], "entropy_split": b[0], "rows_at_node": len(a[1]),
                             "same_partition": a[1] == b[1] and (a[2] == b[2] or a[2] == b[1] - b[2])}
                            for i, (a, b) in enumerate(zip(g, e))])
save_table(crit_splits, "q4_criterion_splits", "Depth-3 tree grown with Gini and with entropy: internal splits in the same position (same partition: the same training rows reach the node and are divided the same way).")
crit_splits"""))

# ---------------- (c) RF
cells.append(md("""## (c) Random forest: trees, depth, feature sampling

Search results above; the curves below vary one factor at a time around the tuned forest and show
training versus validation behaviour (analysis only, tuning was done by CV). The last study
measures the **correlation between individual trees' validation predictions** as `max_features`
changes, which is the mechanism behind the variance reduction of bagging."""))
cells.append(code("""rf_bp = {k.split("__")[-1]: v for k, v in searches["random_forest"].best_params_.items()}
prep_t = tree_preprocessor().fit(X_tr, y_tr)
A_tr, A_va = prep_t.transform(X_tr), prep_t.transform(X_va)

def auc_f1(y, p):
    s = scores_at(y, p, 0.5)
    return s["roc_auc"], s["macro_f1"]

# Number of trees: one 1000-tree forest, scored using its first k trees.
N_BIG = 100 if SMOKE else 1000
big = make_rf(n_estimators=N_BIG, max_depth=rf_bp["max_depth"], max_features=rf_bp["max_features"], n_jobs=-1).fit(X_tr, y_tr)
P_tr = np.stack([e.predict_proba(A_tr)[:, 1] for e in big.named_steps["clf"].estimators_])
P_va = np.stack([e.predict_proba(A_va)[:, 1] for e in big.named_steps["clf"].estimators_])
ks = [k for k in [1, 5, 10, 25, 50, 100, 200, 400, 600, 1000] if k <= N_BIG]
ntree = pd.DataFrame([{"n_trees": k, "train_roc_auc": roc_auc_score(y_tr, P_tr[:k].mean(0)),
                       "val_roc_auc": roc_auc_score(y_va, P_va[:k].mean(0))} for k in ks])

# Depth: train vs validation.
depth_rows = []
for d in [2, 4, 6, 8, 12, 16, 20, None]:
    m = make_rf(n_estimators=300, max_depth=d, max_features=rf_bp["max_features"], n_jobs=-1).fit(X_tr, y_tr)
    tr_auc, tr_f1 = auc_f1(y_tr, m.predict_proba(X_tr)[:, 1])
    p_va_d = m.predict_proba(X_va)[:, 1]
    va_auc, va_f1 = auc_f1(y_va, p_va_d)
    depth_rows.append({"max_depth": "None" if d is None else d, "train_roc_auc": tr_auc, "val_roc_auc": va_auc,
                       "train_macro_f1": tr_f1, "val_macro_f1": va_f1,
                       "val_share_p_ge_0.5": (p_va_d >= 0.5).mean()})  # how often the fixed 0.5 threshold says "yes"
depth_tab = pd.DataFrame(depth_rows)

fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].plot(ntree.n_trees, ntree.train_roc_auc, "o-", label="train"); axes[0].plot(ntree.n_trees, ntree.val_roc_auc, "s-", label="validation")
axes[0].set_xscale("log"); axes[0].set_xlabel("number of trees"); axes[0].set_ylabel("ROC-AUC"); axes[0].legend(); axes[0].set_title("RF: number of trees")
x = [str(d) for d in depth_tab.max_depth]
axes[1].plot(x, depth_tab.train_roc_auc, "o-", label="train"); axes[1].plot(x, depth_tab.val_roc_auc, "s-", label="validation")
axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("ROC-AUC"); axes[1].legend(); axes[1].set_title("RF: depth")
fig.tight_layout(); save_figure(fig, "q4_rf_trees_depth"); plt.show()
save_table(ntree, "q4_rf_ntrees", "Random forest: ROC-AUC as a function of the number of trees.", float_format="%.4f")
save_table(depth_tab, "q4_rf_depth", "Random forest: training versus validation behaviour by depth (300 trees).", float_format="%.4f")
depth_tab"""))

cells.append(code("""def mean_pairwise_corr(P):
    C = np.corrcoef(P)
    return C[np.triu_indices_from(C, k=1)].mean()

corr_rows = []
for mf in [1, "sqrt", 0.3, 0.6, 1.0]:
    for bootstrap in [True, False]:
        if not bootstrap and mf != 1.0:
            continue
        m = make_rf(n_estimators=100, max_depth=rf_bp["max_depth"], max_features=mf, n_jobs=-1)
        m.set_params(clf__bootstrap=bootstrap).fit(X_tr, y_tr)
        P = np.stack([e.predict_proba(A_va)[:, 1] for e in m.named_steps["clf"].estimators_])
        corr_rows.append({"max_features": str(mf), "bootstrap": bootstrap,
                          "mean_tree_correlation": mean_pairwise_corr(P),
                          "mean_single_tree_val_roc_auc": np.mean([roc_auc_score(y_va, p) for p in P]),
                          "forest_val_roc_auc": roc_auc_score(y_va, P.mean(0))})
corr_tab = pd.DataFrame(corr_rows)
save_table(corr_tab, "q4_rf_correlation", "Random forest (100 trees): correlation between trees' validation predictions versus feature sampling and bootstrap.", float_format="%.4f")
corr_tab"""))

# ---------------- (d) boosting
cells.append(md("""## (d) Boosting: number of estimators and learning rate

Staged predictions give the validation score after every boosting round without refitting. Each
curve is one learning rate; the other settings are the tuned ones. Validation log-loss is shown
next to ROC-AUC because ROC-AUC only checks the ranking, while log-loss also penalises poorly
calibrated probabilities (too extreme or squeezed towards the middle)."""))
cells.append(code("""ada_bp = {k.split("__")[-1]: v for k, v in searches["adaboost"].best_params_.items()}
gb_bp = {k.split("__")[-1]: v for k, v in searches["gradient_boosting"].best_params_.items()}
stage_rows = []
for family, lrs in [("adaboost", [0.05, 0.2, 0.5, 1.0]), ("gradient_boosting", [0.03, 0.1, 0.3])]:
    for lr_ in lrs:
        if family == "adaboost":
            m = make_ada(n_estimators=2 * N_BIG, learning_rate=lr_, max_depth=ada_bp["max_depth"]).fit(X_tr, y_tr)
        else:
            m = make_gb(n_estimators=N_BIG, learning_rate=lr_, max_depth=gb_bp["max_depth"]).fit(X_tr, y_tr)
        c = m.named_steps["clf"]
        for i, (p_tr, p_va) in enumerate(zip(c.staged_predict_proba(A_tr), c.staged_predict_proba(A_va)), start=1):
            if i in (1, 2, 5) or i % 10 == 0:
                stage_rows.append({"model": family, "learning_rate": lr_, "n_estimators": i,
                                   "train_roc_auc": roc_auc_score(y_tr, p_tr[:, 1]),
                                   "val_roc_auc": roc_auc_score(y_va, p_va[:, 1]),
                                   "val_log_loss": log_loss(y_va, p_va[:, 1])})
stages = pd.DataFrame(stage_rows)
stages.to_csv(TABLES / "q4_boosting_stages.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for col, family in enumerate(["adaboost", "gradient_boosting"]):
    for lr_, sub in stages[stages.model == family].groupby("learning_rate"):
        line, = axes[0, col].plot(sub.n_estimators, sub.val_roc_auc, label=f"lr={lr_} val")
        axes[0, col].plot(sub.n_estimators, sub.train_roc_auc, color=line.get_color(), ls=":", alpha=0.7)
        axes[1, col].plot(sub.n_estimators, sub.val_log_loss, color=line.get_color(), label=f"lr={lr_}")
    axes[0, col].set_title(f"{family}: ROC-AUC (solid val, dotted train)")
    axes[1, col].set_title(f"{family}: validation log-loss")
    axes[1, col].set_xlabel("number of estimators")
    axes[0, col].set_xscale("log"); axes[0, col].legend(fontsize=7); axes[1, col].legend(fontsize=7)
axes[0, 0].set_ylabel("ROC-AUC"); axes[1, 0].set_ylabel("log-loss")
fig.tight_layout(); save_figure(fig, "q4_boosting_stages"); plt.show()

best_stage = stages.loc[stages.groupby(["model", "learning_rate"]).val_roc_auc.idxmax(), ["model", "learning_rate", "n_estimators", "val_roc_auc"]]
save_table(best_stage, "q4_boosting_peak", "Boosting: round with the highest validation ROC-AUC per learning rate (analysis only, not used for tuning).", float_format="%.4f")
best_stage"""))

# ---------------- (e) comparison
cells.append(md("""## (e) Comparison: performance, cost and feature importance

Thresholds come from out-of-fold training predictions, as in Q2. Training and inference times are
measured single-threaded (forest `n_jobs=1`), median of 3 runs, on the full training partition
and on the validation partition respectively."""))
cells.append(code("""final = {name: {"builder": name, "params": {k.split("__")[-1]: v for k, v in gs.best_params_.items()}}
         for name, gs in searches.items()}
final["logreg (Q2 reference)"] = {"builder": "logreg", "params": q2["logreg"]["params"]}

def timed_fit_predict(builder, params):
    fits, preds = [], []
    for _ in range(3):
        m = build(builder, params)
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); fits.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); p = m.predict_proba(X_va)[:, 1]; preds.append(time.perf_counter() - t0)
    return m, p, np.median(fits), 1000 * np.median(preds) / len(X_va)

rows, fitted, p_val, oof = [], {}, {}, {}
for name, spec in final.items():
    model = build(spec["builder"], spec["params"])
    oof[name] = cross_val_predict(model, X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    thr = best_threshold(y_tr, oof[name])
    m, p, fit_s, s_per_1000 = timed_fit_predict(spec["builder"], spec["params"])
    fitted[name], p_val[name] = m, p
    s = scores_at(y_va, p, thr)
    rows.append({"model": name, "threshold": thr,
                 "oof_macro_f1": scores_at(y_tr, oof[name], thr)["macro_f1"],
                 "val_accuracy": s["accuracy"], "val_macro_f1": s["macro_f1"], "val_recall_yes": s["recall_1"],
                 "val_precision_yes": s["precision_1"], "val_roc_auc": s["roc_auc"], "val_pr_auc": s["pr_auc"],
                 "train_time_s": fit_s, "inference_s_per_1000": s_per_1000})
    final[name]["threshold"] = thr
comparison = pd.DataFrame(rows)
save_table(comparison, "q4_comparison", "Q4 comparison on the validation partition (threshold from out-of-fold training predictions; single-thread timings).", float_format="%.3f")
(TABLES / "q4_finalized.json").write_text(json.dumps(final, indent=2, default=str))
comparison.sort_values("oof_macro_f1", ascending=False)"""))

cells.append(md("""Probability quality on validation. ROC-AUC only checks the ranking; log-loss and the spread of
the predicted probabilities show whether the probabilities themselves can be read as probabilities.
The reference row predicts the training positive rate for every client."""))
cells.append(code("""prior = y_tr.mean()
cal_rows = [{"model": "constant (training positive rate)", "val_log_loss": log_loss(y_va, np.full(len(y_va), prior)),
             "mean_p": prior, "p01": prior, "p25": prior, "p50": prior, "p75": prior, "p99": prior}]
for name, p in p_val.items():
    q = np.percentile(p, [1, 25, 50, 75, 99])
    cal_rows.append({"model": name, "val_log_loss": log_loss(y_va, p), "mean_p": p.mean(),
                     "p01": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p99": q[4]})
calibration = pd.DataFrame(cal_rows)
save_table(calibration, "q4_calibration", f"Validation log-loss and percentiles of the predicted probability (observed positive rate {y_va.mean():.3f}).", float_format="%.3f")
calibration"""))

cells.append(code("""def group_of(feature_name):
    if feature_name == "never_contacted":
        return "pdays"
    if feature_name in NUMERIC:
        return feature_name
    return next(c for c in CATEGORICAL if feature_name.startswith(c + "_"))

imp = {}
for name in ["tree", "random_forest", "adaboost", "gradient_boosting"]:
    m = fitted[name]
    fn = m.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    imp[(name, "impurity")] = pd.Series(m.named_steps["clf"].feature_importances_, index=fn).groupby(group_of).sum()
    pi = permutation_importance(m, X_va, y_va, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    imp[(name, "permutation")] = pd.Series(pi.importances_mean, index=X_va.columns)
    imp[(name, "permutation_sd")] = pd.Series(pi.importances_std, index=X_va.columns)
importance = pd.DataFrame(imp).drop(index="duration", errors="ignore").fillna(0)
importance.columns = [f"{a}:{b}" for a, b in importance.columns]
importance = importance.sort_values("random_forest:permutation", ascending=False)
save_table(importance.reset_index().rename(columns={"index": "feature"}), "q4_importance",
           "Built-in impurity importance (one-hot columns summed per original feature) versus permutation importance on validation (drop in ROC-AUC, 10 repeats).", float_format="%.4f")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
top = importance.index[:15][::-1]
for ax, name in zip(axes, ["random_forest", "gradient_boosting"]):
    imp_norm = importance[f"{name}:impurity"] / importance[f"{name}:impurity"].sum()
    perm_norm = importance[f"{name}:permutation"].clip(lower=0) / importance[f"{name}:permutation"].clip(lower=0).sum()
    y = np.arange(len(top))
    ax.barh(y - 0.2, imp_norm.loc[top], height=0.4, label="impurity (normalised)")
    ax.barh(y + 0.2, perm_norm.loc[top], height=0.4, label="permutation on validation (normalised)")
    ax.set_yticks(y, top); ax.set_title(name); ax.legend(fontsize=7)
fig.tight_layout(); save_figure(fig, "q4_importance"); plt.show()
importance.round(4).head(15)"""))

cells.append(md("""### Controlled check: can importance be misleading?

Two deliberately constructed situations, used **only** for this check:

1. **A pure-noise numeric column** (`noise`, uniform random, unrelated to the target) is added to
   training and validation data. Impurity importance rewards features with many possible split
   points even when they carry no signal; permutation importance on held-out data should not.
2. **A near-duplicate of a strong feature** (`euribor3m_copy` = `euribor3m` + tiny noise) is
   added. Correlated features share credit, so each looks less important than the information
   they jointly carry."""))
cells.append(code("""rng = np.random.default_rng(SEED)
Xn_tr, Xn_va = X_tr.copy(), X_va.copy()
Xn_tr["noise"], Xn_va["noise"] = rng.uniform(size=len(Xn_tr)), rng.uniform(size=len(Xn_va))
Xn_tr["euribor3m_copy"] = Xn_tr["euribor3m"] + rng.normal(0, 0.01, len(Xn_tr))
Xn_va["euribor3m_copy"] = Xn_va["euribor3m"] + rng.normal(0, 0.01, len(Xn_va))

from takehome.prep import make_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
rows = []
# Unrestricted depth makes the effect visible; the "+ noise" variant is repeated at the tuned depth for comparison.
for variant, extra, depth in [("original", [], None), ("+ noise", ["noise"], None),
                              ("+ noise + euribor3m copy", ["noise", "euribor3m_copy"], None),
                              ("+ noise", ["noise"], rf_bp["max_depth"])]:
    m = Pipeline([("prep", make_preprocessor(numeric=NUMERIC + extra, scale=False)),
                  ("clf", RandomForestClassifier(n_estimators=300, max_depth=depth, max_features=rf_bp["max_features"],
                                                 n_jobs=-1, random_state=SEED))])
    cols = [c for c in Xn_tr.columns if c in NUMERIC + CATEGORICAL + extra]
    m.fit(Xn_tr[cols], y_tr)
    fn = m.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    imp_s = pd.Series(m.named_steps["clf"].feature_importances_, index=fn)
    imp_s = imp_s.groupby(lambda f: f if f in extra else group_of(f)).sum()
    pi = permutation_importance(m, Xn_va[cols], y_va, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
    perm = pd.Series(pi.importances_mean, index=cols)
    for f in ["euribor3m", "noise", "euribor3m_copy", "age", "campaign"]:
        if f in imp_s.index:
            rows.append({"variant": variant, "max_depth": "None" if depth is None else depth, "feature": f,
                         "n_unique_train": int(Xn_tr[f].nunique()),
                         "impurity_importance": imp_s[f],
                         "impurity_rank": int(imp_s.rank(ascending=False)[f]),
                         "permutation_importance": perm[f], "permutation_rank": int(perm.rank(ascending=False)[f])})
misleading = pd.DataFrame(rows)
save_table(misleading, "q4_importance_check", "Controlled importance check (random forest): added noise column and near-duplicate feature, at unrestricted depth and, for the noise variant, at the tuned depth.", float_format="%.4f")
misleading"""))

cells.append(md("""Written interpretation for (a)–(e) is in the report."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
