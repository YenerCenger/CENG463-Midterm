"""Builds notebooks/q1_data_leakage.ipynb from cell sources (run inside the project with uv)."""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q1 – Data preparation, leakage and experimental design

Dataset: UCI Bank Marketing (`bank-additional-full.csv`). Target `y`: did the client subscribe to a
term deposit after the telemarketing call?

This notebook only reads the **training** and **validation** partitions written by
`scripts/make_splits.py`. Structural facts (types, duplicates, missing codes) in part (a) are
counted on the full published file, before splitting, because the split itself depends on them
(duplicates are removed first). No statistic used for modelling is computed on validation or test
rows."""))

cells.append(code("""import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline

from takehome.config import SEED
from takehome.data import BANK_TARGET, bank_xy, load_bank
from takehome.prep import CATEGORICAL, NUMERIC, POST_OUTCOME, make_preprocessor
from takehome.report import save_figure, save_table

pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "macro_f1": "f1_macro"}"""))

# ---------------- (a)
cells.append(md("## (a) Dataset description and audit"))
cells.append(code("""raw = load_bank()
features = [c for c in raw.columns if c != BANK_TARGET]
num_cols = raw[features].select_dtypes("number").columns.tolist()
cat_cols = [c for c in features if c not in num_cols]
counts = raw[BANK_TARGET].value_counts()

overview = pd.DataFrame({
    "item": ["rows", "features", "numeric features", "categorical features",
             "class 'no'", "class 'yes'", "positive rate",
             "exact duplicate rows (second copies)", "cells with NaN"],
    "value": [len(raw), len(features), len(num_cols), len(cat_cols),
              counts["no"], counts["yes"], round(counts["yes"] / len(raw), 4),
              int(raw.duplicated().sum()), int(raw.isna().sum().sum())],
})
overview["value"] = overview["value"].map(lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:.4f}")
save_table(overview, "q1_overview", "Bank Marketing: overview of the published file.")
overview"""))

cells.append(code("""def audit_row(col):
    s = raw[col]
    row = {"feature": col, "type": "numeric" if col in num_cols else "categorical",
           "distinct": s.nunique()}
    if col in cat_cols:
        row["unknown_n"] = int((s == "unknown").sum())
        row["min"] = row["median"] = row["max"] = np.nan
    else:
        row["unknown_n"] = 0
        row["min"], row["median"], row["max"] = s.min(), s.median(), s.max()
    row["unknown_pct"] = 100 * row["unknown_n"] / len(s)
    row["top_value_pct"] = 100 * s.value_counts(normalize=True).iloc[0]
    return row

audit = pd.DataFrame([audit_row(c) for c in features])

# Rule-based flags: each one is a measurable property, checked below.
corr = raw[num_cols].corr()
def flags(r):
    out = []
    if r.feature in POST_OUTCOME:
        out.append("known only after the call (post-outcome)")
    if r.feature == "pdays":
        out.append(f"sentinel 999 in {100 * (raw.pdays == 999).mean():.1f}% of rows")
    if r.unknown_pct > 0:
        out.append(f"'unknown' code {r.unknown_pct:.1f}%")
    if r.top_value_pct > 95 and r.feature != "pdays":
        out.append(f"near-constant (top value {r.top_value_pct:.1f}%)")
    if r.type == "numeric":
        partners = [c for c in num_cols if c != r.feature and abs(corr.loc[r.feature, c]) > 0.9]
        if partners:
            out.append("|r|>0.9 with " + ", ".join(partners))
        q1, q3 = raw[r.feature].quantile([0.25, 0.75])
        if r["max"] > q3 + 10 * (q3 - q1) and q3 > q1:
            out.append("extreme right tail")
    return "; ".join(out)

audit["flags"] = audit.apply(flags, axis=1)
save_table(audit[["feature", "type", "distinct", "unknown_n", "unknown_pct", "min", "median", "max", "flags"]],
           "q1_audit", "Bank Marketing: dataset audit table (full published file).", float_format="%.2f")
audit"""))

cells.append(code("""print("default value counts:", raw["default"].value_counts().to_dict())
print("campaign: 99th percentile", raw["campaign"].quantile(0.99), "max", raw["campaign"].max())
print("pdays != 999 values:", raw.loc[raw.pdays != 999, "pdays"].describe().round(1).to_dict())
dups = raw[raw.duplicated(keep=False)]
print("duplicate groups:", len(dups.drop_duplicates()), "| classes in duplicates:", dups[BANK_TARGET].value_counts().to_dict())"""))

cells.append(md("""Numeric correlations (full file, descriptive only) and the class balance of the
`'unknown'` code on the **training** partition."""))
cells.append(code("""fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.grid(False)  # no grid lines across the cells
ax.set_xticks(range(len(num_cols)), num_cols, rotation=60, ha="right")
ax.set_yticks(range(len(num_cols)), num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Numeric features: correlation matrix")
save_figure(fig, "q1_correlation")
plt.show()

X_tr, y_tr = bank_xy("train")
X_va, y_va = bank_xy("val")
rows = []
for col in CATEGORICAL:
    is_unk = X_tr[col] == "unknown"
    if is_unk.any():
        rows.append({"feature": col, "unknown_n": int(is_unk.sum()),
                     "positive_rate_unknown": y_tr[is_unk].mean(),
                     "positive_rate_known": y_tr[~is_unk].mean()})
unknown_rates = pd.DataFrame(rows)
save_table(unknown_rates, "q1_unknown_rates", "Positive rate when a categorical field is 'unknown' versus known (training partition).")
unknown_rates"""))

cells.append(md("""The published file is ordered by call date (May 2008 – November 2010, per the dataset
documentation). Positive rate along the original row order, training partition only:"""))
cells.append(code("""order = pd.Series(y_tr.values, index=X_tr.index).sort_index()
bins = pd.qcut(order.index, 20, labels=False)
by_bin = order.groupby(bins).mean()
macro = X_tr.sort_index()["euribor3m"].groupby(bins).mean()

fig, ax1 = plt.subplots(figsize=(7, 3))
ax1.bar(by_bin.index, by_bin.values, color="#4C72B0")
ax1.set_xlabel("position in the published file (20 equal-size bins, earliest left)")
ax1.set_ylabel("positive rate")
ax2 = ax1.twinx()
ax2.plot(macro.index, macro.values, color="#DD8452", marker="o", ms=3)
ax2.set_ylabel("mean euribor3m", color="#DD8452")
ax1.set_title("Positive rate and interest rate drift along the file order (training rows)")
save_figure(fig, "q1_temporal_drift")
plt.show()
pd.DataFrame({"positive_rate": by_bin.round(3), "euribor3m": macro.round(2)}).T"""))

cells.append(md("""How much of the signal is the period rather than the client? Same logistic regression (`C = 1`) and
the same 5-fold CV on the training partition, fitted on different feature groups. The macro
indicators describe the economy on the call date, not the client."""))
cells.append(code("""from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
CALENDAR = ["month", "day_of_week"]
client_num = [c for c in NUMERIC if c not in MACRO]
client_cat = [c for c in CATEGORICAL if c not in CALENDAR]

def macro_only(cols):
    # plain scaler: make_preprocessor would add the client-level never_contacted flag
    return ColumnTransformer([("num", StandardScaler(), cols)])

groups = {
    "client and contact history (" + str(len(client_num) + len(client_cat)) + " columns)": make_preprocessor(client_num, client_cat),
    "macro indicators only (5 columns)": macro_only(MACRO),
    "euribor3m only (1 column)": macro_only(["euribor3m"]),
    "all features (19 columns)": make_preprocessor(),
}
rows = []
for name, pre in groups.items():
    r = cross_validate(make_pipeline(pre, LogisticRegression(max_iter=3000)), X_tr, y_tr, cv=CV,
                       scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"}, n_jobs=-1)
    rows.append({"features": name, "cv_roc_auc": r["test_roc_auc"].mean(), "cv_roc_auc_sd": r["test_roc_auc"].std(),
                 "cv_pr_auc": r["test_pr_auc"].mean(), "cv_pr_auc_sd": r["test_pr_auc"].std()})
feature_groups = pd.DataFrame(rows)
save_table(feature_groups, "q1_feature_groups",
           "Logistic regression on different feature groups, 5-fold CV on the training partition (positive rate 0.113).")
feature_groups"""))

# ---------------- (b)
cells.append(md("""## (b) Partitions; stratified versus ordinary random sampling

Partitions were created once by `scripts/make_splits.py` (seed 463): 12 exact duplicates removed,
then 20 % test, and 25 % of the remainder as validation, both stratified on `y`."""))
cells.append(code("""from takehome.config import TABLES
sizes = pd.read_csv(TABLES / "split_sizes.csv").query("dataset == 'bank'")[["part", "n", "share", "positive_rate"]]
sizes"""))

cells.append(md("""Simulation: repeat the same 60/20/20 procedure 200 times with different seeds, with and
without `stratify`, and measure how far each partition's positive rate falls from the rate of the
pool being split. It uses only the training labels (24,705 rows) as the pool, plus small pools of
200 and 1,000 rows drawn from them, to show how the gap grows when data are scarce."""))
cells.append(code("""def partition_rates(y, seed, stratify):
    idx = np.arange(len(y))
    s = y if stratify else None
    dev, test = train_test_split(idx, test_size=0.20, random_state=seed, stratify=s)
    s_dev = y[dev] if stratify else None
    train, val = train_test_split(dev, test_size=0.25, random_state=seed, stratify=s_dev)
    return {p: y[i].mean() for p, i in {"train": train, "val": val, "test": test}.items()}

rng = np.random.default_rng(SEED)
y_pool = y_tr.to_numpy()
records = []
for pool_size in [200, 1000, len(y_pool)]:
    for rep in range(200):
        y_sub = y_pool if pool_size == len(y_pool) else rng.choice(y_pool, size=pool_size, replace=False)
        base = y_sub.mean()
        for method, strat in [("stratified", True), ("random", False)]:
            rates = partition_rates(y_sub, seed=rep, stratify=strat)
            for part, r in rates.items():
                records.append({"pool_size": pool_size, "method": method, "part": part,
                                "abs_dev_pp": 100 * abs(r - base),
                                "n_pos": round(r * {"train": 0.6, "val": 0.2, "test": 0.2}[part] * pool_size)})
sim = pd.DataFrame(records)

dev_table = (sim.groupby(["pool_size", "method"])["abs_dev_pp"]
             .agg(mean="mean", p95=lambda s: s.quantile(0.95), max="max").reset_index())
small_val = sim.query("pool_size == 200 and part == 'val'").groupby("method")["n_pos"].agg(
    lambda s: (s <= 2).mean()).rename("share_val_with_<=2_positives")
dev_table = dev_table.merge(small_val, left_on="method", right_index=True, how="left")
dev_table.loc[dev_table.pool_size != 200, "share_val_with_<=2_positives"] = np.nan
save_table(dev_table, "q1_split_deviation",
           "Absolute deviation (percentage points) of partition positive rate from the pool rate, 200 repetitions.")
dev_table"""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=False)
for ax, n in zip(axes, [200, 1000, len(y_pool)]):
    data = [sim.query("pool_size == @n and method == @m")["abs_dev_pp"] for m in ["stratified", "random"]]
    ax.boxplot(data, tick_labels=["stratified", "random"], showfliers=True)
    ax.set_title(f"pool = {n:,} rows")
axes[0].set_ylabel("|partition rate - pool rate| (pp)")
fig.suptitle("Class-proportion deviation, 200 repeated 60/20/20 splits")
fig.tight_layout()
save_figure(fig, "q1_split_deviation")
plt.show()"""))

cells.append(md("""When does random (stratified) splitting fail? Here the rows are ordered by call date, so a random
split puts every period into both training and evaluation. The check below uses the training and
validation rows only (the test split stays closed). For several cut points the model is fitted on
all rows **before** the cut and evaluated on the next 10 % of the file (*temporal*), and compared with
a fit and evaluation set of the same sizes drawn at random from the same pool (*random*). Same
valid pipeline and logistic regression as in part (d)."""))
cells.append(code("""X_pool = pd.concat([X_tr, X_va]).sort_index()
y_pool_t = pd.concat([y_tr, y_va]).loc[X_pool.index]
n = len(X_pool)
rng_t = np.random.default_rng(SEED)
rows = []
for cut in [0.5, 0.6, 0.7, 0.8, 0.9]:
    a, b = int(cut * n), min(int((cut + 0.1) * n), n)
    temporal = (np.arange(a), np.arange(a, b))
    perm = rng_t.permutation(n)
    random_ = (perm[:a], perm[a:b])
    for method, (fit_i, eval_i) in [("temporal", temporal), ("random", random_)]:
        model = make_pipeline(make_preprocessor(), LogisticRegression(max_iter=3000))
        model.fit(X_pool.iloc[fit_i], y_pool_t.iloc[fit_i])
        p = model.predict_proba(X_pool.iloc[eval_i])[:, 1]
        y_e = y_pool_t.iloc[eval_i]
        rows.append({"cut": cut, "method": method, "n_fit": len(fit_i), "n_eval": len(eval_i),
                     "fit_positive_rate": y_pool_t.iloc[fit_i].mean(), "eval_positive_rate": y_e.mean(),
                     "mean_predicted_p": p.mean(), "roc_auc": roc_auc_score(y_e, p),
                     "pr_auc": average_precision_score(y_e, p),
                     "recall_yes_at_0.5": ((p >= 0.5) & (y_e == 1)).sum() / max(int(y_e.sum()), 1)})
temporal_split = pd.DataFrame(rows)
save_table(temporal_split, "q1_temporal_split",
           "Temporal versus random evaluation on training + validation rows: fit on rows before the cut, evaluate on the next 10 % of the file (temporal) or on same-size random sets (random).")
temporal_split"""))
cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for method, style in [("temporal", "-o"), ("random", "--s")]:
    d = temporal_split.query("method == @method")
    axes[0].plot(d.cut, d.roc_auc, style, label=method)
    axes[1].plot(d.cut, d.eval_positive_rate, style, label=f"{method}: actual positive rate")
    axes[1].plot(d.cut, d.mean_predicted_p, style, alpha=0.4, label=f"{method}: mean predicted p")
axes[0].set_xlabel("cut point (share of file used for fitting)"); axes[0].set_ylabel("ROC-AUC on evaluation block")
axes[1].set_xlabel("cut point"); axes[1].set_ylabel("rate")
axes[0].legend(); axes[1].legend(fontsize=7)
fig.suptitle("Random versus temporal evaluation (train + validation rows only)")
fig.tight_layout()
save_figure(fig, "q1_temporal_split")
plt.show()"""))

# ---------------- (c)
cells.append(md("""## (c) Leakage-safe preprocessing pipeline

Defined in `src/takehome/prep.py`. Every fitted step sits inside the pipeline and is therefore
refitted on the training part of each cross-validation fold."""))
cells.append(code("""prep = make_preprocessor()

prep_table = pd.DataFrame([
    {"columns": "pdays", "step": "999 -> missing + binary flag never_contacted", "learns from data": "no (fixed rule)"},
    {"columns": "numeric (" + str(len(NUMERIC)) + ") + never_contacted", "step": "median imputation", "learns from data": "yes (training medians)"},
    {"columns": "numeric", "step": "standard scaling (mean 0, sd 1)", "learns from data": "yes (training mean/sd)"},
    {"columns": "categorical (" + str(len(CATEGORICAL)) + ")", "step": "constant imputation ('missing')", "learns from data": "no"},
    {"columns": "categorical", "step": "one-hot, 'unknown' kept as a category, unseen categories -> all zeros", "learns from data": "yes (training vocabulary)"},
    {"columns": "duration", "step": "dropped (post-outcome)", "learns from data": "no"},
])
save_table(prep_table, "q1_preprocessing", "Preprocessing steps and whether each step is fitted on data.")
prep_table"""))

cells.append(code("""Xt = prep.fit_transform(X_tr)
names = prep.named_steps["columns"].get_feature_names_out()
print("training matrix:", Xt.shape, "| numeric medians learned on training rows only:")
print(dict(zip(NUMERIC + ["never_contacted"],
               prep.named_steps["columns"].named_transformers_["num"][0].statistics_.round(3))))

# Unknown-category check: a validation row with a category never seen in training is encoded as all zeros.
probe = X_va.head(1).copy()
probe["job"] = "astronaut"
row = prep.transform(probe)[0]
job_cols = [i for i, n in enumerate(names) if n.startswith("job_")]
print("unseen category 'astronaut' -> job one-hot block:", row[job_cols])"""))

cells.append(code("""family = pd.DataFrame([
    {"model family": "Logistic regression", "numeric": "impute + scale", "categorical": "one-hot", "used in": "Q2, Q4, Q5"},
    {"model family": "k-NN", "numeric": "impute + scale", "categorical": "one-hot", "used in": "Q2, Q5"},
    {"model family": "Naive Bayes", "numeric": "variant-specific (chosen in Q2)", "categorical": "variant-specific (chosen in Q2)", "used in": "Q2, Q5"},
    {"model family": "Trees and ensembles", "numeric": "impute only (scaling not applied)", "categorical": "one-hot", "used in": "Q4, Q5"},
])
save_table(family, "q1_model_families", "Representation used for each model family in this study.")
family"""))

# ---------------- (d)
cells.append(md("""## (d) Controlled leakage demonstration

Three procedures, same model (logistic regression, `C = 1`), same 5-fold CV on the training
partition, and the same validation partition:

* **VALID** – the pipeline above; `duration` excluded.
* **INVALID_A (post-outcome feature)** – identical, but `duration` is added as a numeric input.
* **INVALID_B (preprocessing and feature selection fitted on all rows)** – imputation, scaling,
  one-hot encoding and `SelectKBest(k=15)` are fitted once on *all* training rows before
  cross-validation (so every held-out fold has already been seen), and on training + validation
  rows before the validation evaluation.

The INVALID procedures exist only to demonstrate the problem and are not used anywhere else."""))
cells.append(code("""def lr():
    return LogisticRegression(max_iter=3000)

def val_scores(model, X_fit, y_fit, X_eval, y_eval):
    model.fit(X_fit, y_fit)
    p = model.predict_proba(X_eval)[:, 1]
    return {"val_roc_auc": roc_auc_score(y_eval, p), "val_pr_auc": average_precision_score(y_eval, p),
            "val_macro_f1": f1_score(y_eval, (p >= 0.5).astype(int), average="macro")}

def cv_scores(model, X, y):
    r = cross_validate(model, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    return {f"cv_{k}": r[f"test_{k}"].mean() for k in SCORING} | {f"cv_{k}_sd": r[f"test_{k}"].std() for k in SCORING}

results = []

valid = make_pipeline(make_preprocessor(), lr())
results.append({"procedure": "VALID"} | cv_scores(valid, X_tr, y_tr) | val_scores(valid, X_tr, y_tr, X_va, y_va))

leaky_a = make_pipeline(make_preprocessor(numeric=NUMERIC + ["duration"]), lr())
results.append({"procedure": "INVALID_A: duration as input"} | cv_scores(leaky_a, X_tr, y_tr)
               | val_scores(leaky_a, X_tr, y_tr, X_va, y_va))

def global_fit(X_all, y_all):
    t = make_pipeline(make_preprocessor(), SelectKBest(f_classif, k=15))
    return t.fit(X_all, y_all)

t_train = global_fit(X_tr, y_tr)                      # sees every CV fold, including held-out ones
cv_b = cv_scores(lr(), t_train.transform(X_tr), y_tr)
X_trva, y_trva = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
t_all = global_fit(X_trva, y_trva)                    # sees the validation rows and their labels
val_b = val_scores(lr(), t_all.transform(X_tr), y_tr, t_all.transform(X_va), y_va)
results.append({"procedure": "INVALID_B: preprocessing + selection before splitting"} | cv_b | val_b)

# Same selection step, but fitted correctly inside the pipeline, to isolate the leakage effect.
valid_sel = make_pipeline(make_preprocessor(), SelectKBest(f_classif, k=15), lr())
results.append({"procedure": "VALID + SelectKBest inside pipeline"} | cv_scores(valid_sel, X_tr, y_tr)
               | val_scores(valid_sel, X_tr, y_tr, X_va, y_va))

leak = pd.DataFrame(results)
save_table(leak, "q1_leakage", "Leakage demonstration: valid pipeline versus deliberately invalid procedures (INVALID rows are for demonstration only). INVALID_B fits preprocessing and SelectKBest on all training rows before CV, and on training + validation rows before the validation evaluation.", float_format="%.4f")
leak.set_index("procedure").T"""))

cells.append(md("""Why INVALID_B changes so little: compare the 15 columns that `SelectKBest` picks when fitted on all
training rows with the 15 it picks inside each CV fold (training part of the fold only)."""))
cells.append(code("""def selected(X_fit, y_fit):
    t = global_fit(X_fit, y_fit)
    names = t[0].named_steps["columns"].get_feature_names_out()
    return set(names[t[1].get_support()])

all_rows = selected(X_tr, y_tr)
overlap = []
for i, (fit_idx, _) in enumerate(CV.split(X_tr, y_tr), start=1):
    fold = selected(X_tr.iloc[fit_idx], y_tr.iloc[fit_idx])
    overlap.append({"fold": i, "rows_used_in_fold": len(fit_idx), "same_columns_as_all_rows": len(all_rows & fold),
                    "of_k": 15})
overlap = pd.DataFrame(overlap)
save_table(overlap, "q1_selection_overlap",
           "SelectKBest (k = 15): columns chosen inside each CV fold that are also chosen when fitted on all training rows.")
overlap"""))

cells.append(code("""valid_auc = leak.loc[leak.procedure == "VALID", "cv_roc_auc"].item()
for _, r in leak.iterrows():
    print(f"{r.procedure:55s} CV ROC-AUC {r.cv_roc_auc:.4f} ({r.cv_roc_auc - valid_auc:+.4f} vs VALID)")

fig, ax = plt.subplots(figsize=(6, 3))
for cls, color in [(0, "#4C72B0"), (1, "#DD8452")]:
    ax.hist(X_tr.loc[y_tr == cls, "duration"].clip(upper=1500), bins=60, alpha=0.6, density=True,
            color=color, label=f"y = {cls}")
ax.set_xlabel("call duration (s, clipped at 1500)")
ax.set_ylabel("density")
ax.legend()
ax.set_title("duration by class (training partition)")
save_figure(fig, "q1_duration_by_class")
plt.show()
print("calls with duration == 0:", int((X_tr.duration == 0).sum()), "| positives among them:", int(y_tr[X_tr.duration == 0].sum()))"""))

# ---------------- (e)
cells.append(md("""## (e) Experimental-protocol diagram

The audit table is `tables/q1_audit.tex` (part a). The diagram below summarises the protocol used
in Q1, Q2, Q4 and Q5."""))
cells.append(code("""from matplotlib.patches import FancyBboxPatch

boxes = {
    "raw":   (0.05, 0.80, "Published file\\n41,188 rows"),
    "dedup": (0.05, 0.58, "Remove 12 exact\\nduplicates (41,176)"),
    "split": (0.05, 0.36, "Stratified split, seed 463\\n60 / 20 / 20"),
    "train": (0.38, 0.62, "Train 24,705\\n5-fold CV (pipeline refit\\nper fold): hyperparameters;\\nout-of-fold threshold"),
    "val":   (0.38, 0.32, "Validation 8,235\\nerror analysis, importance,\\nrobustness, bootstrap CI\\n(no tuning)"),
    "test":  (0.38, 0.04, "Test 8,236\\nlocked until Q5e"),
    "freeze":(0.72, 0.47, "Freeze settings and\\nselection rule (frozen file);\\nrefit on train + validation"),
    "final": (0.72, 0.10, "One evaluation of all\\nfrozen candidates on test"),
}
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.set_axis_off()
W, H = 0.25, 0.17
for key, (x, y, text) in boxes.items():
    face = {"test": "#F4CCCC", "final": "#F4CCCC", "val": "#FFF2CC", "train": "#D9EAD3"}.get(key, "#DDE6F3")
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.01", fc=face, ec="#333333", lw=0.8))
    ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=7.5)
def arrow(a, b, dx_a=W, dy_a=H / 2, dx_b=0, dy_b=H / 2):
    xa, ya, _ = boxes[a]; xb, yb, _ = boxes[b]
    ax.annotate("", xy=(xb + dx_b, yb + dy_b), xytext=(xa + dx_a, ya + dy_a),
                arrowprops=dict(arrowstyle="->", lw=0.9))
arrow("raw", "dedup", dx_a=W / 2, dy_a=0, dx_b=W / 2, dy_b=H)
arrow("dedup", "split", dx_a=W / 2, dy_a=0, dx_b=W / 2, dy_b=H)
for p in ["train", "val", "test"]:
    arrow("split", p)
arrow("train", "freeze"); arrow("val", "freeze")
arrow("freeze", "final", dx_a=W / 2, dy_a=0, dx_b=W / 2, dy_b=H)
arrow("test", "final")
ax.set_title("Experimental protocol (classification task)")
save_figure(fig, "q1_protocol")
plt.show()"""))

cells.append(md("""Written interpretation for (a)–(e), including the failure modes in (e), is in the report."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
