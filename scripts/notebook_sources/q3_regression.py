"""Builds notebooks/q3_regression.ipynb (run inside the project with uv)."""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q3 – Numerical regression, regularization and generalization

Dataset: Ames Housing (De Cock, 2011), target `SalePrice` in US dollars. Fixed random 60/20/20
partition from `scripts/make_splits.py` (seed 463). Every analysis that informs a modelling choice
uses the **training** partition only; hyperparameters are chosen by 5-fold CV on the training
partition with **RMSE on the log scale (RMSLE)**, a relative error that a single extreme house cannot
dominate; reported MAE, RMSE and R2 are in dollars. The **validation** partition is used once per finalized model and
for the residual study. The test partition is not loaded."""))

cells.append(code("""import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor

from takehome.config import SEED, TABLES
from takehome.data import ames_xy
from takehome.prep_ames import (QUALITY_COLUMNS, ames_columns, make_ames_preprocessor, make_regressor,
                                neg_rmsle, recode_quality)
from takehome.report import save_figure, save_table

pd.set_option("display.width", 180)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)
SELECT = neg_rmsle  # selection: RMSE of log(price); reporting: dollar metrics

X_tr, y_tr = ames_xy("train")
X_va, y_va = ames_xy("val")
NUM, CAT = ames_columns(recode_quality(X_tr))
print("train", X_tr.shape, "| val", X_va.shape, "|", len(NUM), "numeric (incl. 10 recoded quality grades),", len(CAT), "categorical")

def metrics(y, p):
    rmsle = np.sqrt(np.mean((np.log(y) - np.log(np.clip(p, 1.0, None))) ** 2))
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p), "R2": r2_score(y, p), "RMSLE": rmsle}"""))

# ---------------- (a)
cells.append(md("""## (a) Audit (training partition)

Missing data: in this file an empty cell is a genuinely missing value, while the text `NA` means
the feature is absent (no pool, no garage). The two are counted separately."""))
cells.append(code("""raw_cols = [c for c in X_tr.columns]
miss = pd.DataFrame({
    "missing_cells": X_tr.isna().sum(),
    "absent_NA_text": (X_tr == "NA").sum(),
}).assign(missing_pct=lambda d: 100 * d.missing_cells / len(X_tr),
          absent_pct=lambda d: 100 * d.absent_NA_text / len(X_tr))
miss = miss[(miss.missing_cells > 0) | (miss.absent_NA_text > 0)].sort_values("missing_cells", ascending=False)
save_table(miss.reset_index().rename(columns={"index": "feature"}), "q3_missing",
           "Ames training partition: genuinely missing cells versus 'NA' = feature absent.", float_format="%.1f")

overview = pd.DataFrame({"item": ["training rows", "validation rows", "features (excl. Order, PID)",
                                  "numeric after recoding", "categorical", "columns with missing cells",
                                  "missing cells", "SalePrice mean (USD)", "SalePrice median (USD)",
                                  "SalePrice skewness", "log(SalePrice) skewness"],
                         "value": [len(X_tr), len(X_va), X_tr.shape[1], len(NUM), len(CAT),
                                   int((X_tr.isna().sum() > 0).sum()), int(X_tr.isna().sum().sum()),
                                   round(y_tr.mean()), round(y_tr.median()), round(y_tr.skew(), 3),
                                   round(np.log(y_tr).skew(), 3)]})
overview["value"] = overview["value"].map(lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:.4f}")
save_table(overview, "q3_overview", "Ames Housing: overview (training partition unless stated).")
display(overview)
miss"""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(11, 3))
axes[0].hist(y_tr / 1000, bins=50, color="#4C72B0"); axes[0].set_xlabel("SalePrice (k USD)"); axes[0].set_title(f"raw, skew {y_tr.skew():.2f}")
axes[1].hist(np.log(y_tr), bins=50, color="#55A868"); axes[1].set_xlabel("log SalePrice"); axes[1].set_title(f"log, skew {np.log(y_tr).skew():.2f}")
big = X_tr["Gr Liv Area"] > 4000
axes[2].scatter(X_tr.loc[~big, "Gr Liv Area"], y_tr[~big] / 1000, s=4, alpha=0.4)
axes[2].scatter(X_tr.loc[big, "Gr Liv Area"], y_tr[big] / 1000, s=25, color="red", label="> 4000 sq ft")
# labels to the left of each point, alternating above/below so nearby points do not overlap
for k, i in enumerate(y_tr[big].sort_values(ascending=False).index):
    axes[2].annotate(X_tr.loc[i, "Sale Condition"], (X_tr.loc[i, "Gr Liv Area"], y_tr[i] / 1000), fontsize=7,
                     xytext=(-6, 6 if k % 2 == 0 else -11), textcoords="offset points", ha="right")
axes[2].margins(y=0.14)  # room for the point labels below the title
axes[2].set_xlabel("Gr Liv Area (sq ft)"); axes[2].set_ylabel("k USD"); axes[2].legend(fontsize=7); axes[2].set_title("possible outliers")
fig.tight_layout(); save_figure(fig, "q3_target_outliers"); plt.show()

outliers = X_tr.loc[big, ["Gr Liv Area", "Lot Area", "Overall Qual", "Neighborhood", "Sale Condition", "Sale Type"]].assign(SalePrice=y_tr[big])
save_table(outliers.reset_index().rename(columns={"index": "row"}), "q3_outliers", "Training houses above 4000 sq ft of living area (flagged in the data documentation).", float_format="%.0f")
outliers"""))

cells.append(code("""num_tr = recode_quality(X_tr)[NUM]
corr_target = num_tr.corrwith(np.log(y_tr)).sort_values(key=abs, ascending=False)
C = num_tr.corr()
pairs = [(a, b, C.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:] if abs(C.loc[a, b]) > 0.75]
pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]).sort_values("pearson_r", key=abs, ascending=False)
save_table(pairs, "q3_correlated_pairs", "Highly correlated numeric predictor pairs (|r| > 0.75, training partition).", float_format="%.3f")
save_table(corr_target.head(12).rename("r_with_log_price").reset_index().rename(columns={"index": "feature"}),
           "q3_target_correlation", "Numeric predictors most correlated with log(SalePrice), training partition.", float_format="%.3f")
display(corr_target.head(12).round(3))
pairs"""))

# ---------------- (b)
cells.append(md("""## (b) Models

All models except the dummy are `Pipeline(preprocessing, model)` fitted on **log(SalePrice)** and
evaluated on predictions transformed back to dollars. Scaling is inside the pipeline. Search spaces:

| Model | Hyperparameters (5-fold CV RMSLE) |
|---|---|
| Dummy | predicts the training mean |
| OLS | none |
| Ridge | `alpha` |
| Lasso | `alpha` |
| Decision tree | `max_depth`, `min_samples_leaf` |
| Random forest | `max_features`, `min_samples_leaf` (500 trees) |"""))

cells.append(code("""def reg(model, log_target=True, scale=True):
    return make_regressor(model, NUM, CAT, log_target=log_target, scale=scale)

P = "regressor__reg__"
SEARCHES = {
    "ridge": (reg(Ridge()), {P + "alpha": list(np.logspace(-2, 3, 21))}),
    "lasso": (reg(Lasso(max_iter=100000)), {P + "alpha": list(np.logspace(-5, -1, 17))}),
    "tree": (reg(DecisionTreeRegressor(random_state=SEED), scale=False),
             {P + "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 15, None], P + "min_samples_leaf": [1, 5, 10, 20, 40]}),
    "random_forest": (reg(RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=1), scale=False),
                      {P + "max_features": [0.1, 0.2, 0.33, 0.5, 1.0], P + "min_samples_leaf": [1, 2, 4, 8]}),
}
searches, rows = {}, []
for name, (model, grid) in SEARCHES.items():
    t0 = time.perf_counter()
    gs = GridSearchCV(model, grid, cv=KF, scoring={"rmsle": SELECT, "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
                      refit="rmsle", n_jobs=-1, return_train_score=True).fit(X_tr, y_tr)
    searches[name] = gs
    best = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
    # min_samples_leaf=1 is the natural lower limit, not a grid edge.
    edge = [f"{k.split('__')[-1]}={gs.best_params_[k]}" for k, v in grid.items()
            if gs.best_params_[k] in (min(x for x in v if x is not None), max(x for x in v if x is not None))
            and not (k.endswith('min_samples_leaf') and gs.best_params_[k] == 1)]
    print(f"{name:14s} {time.perf_counter() - t0:5.1f} s  best {best}  CV RMSLE {-gs.best_score_:.4f}  on grid edge: {edge or 'none'}")

fixed = {"dummy (mean)": DummyRegressor(strategy="mean"), "ols": reg(LinearRegression())}
cv_rows = []
for name, m in list(fixed.items()) + [(n, gs.best_estimator_) for n, gs in searches.items()]:
    from sklearn.model_selection import cross_validate
    r = cross_validate(clone(m), X_tr, y_tr, cv=KF, scoring={"rmsle": SELECT, "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
                       return_train_score=True, n_jobs=-1)
    cv_rows.append({"model": name, "cv_RMSLE": -r["test_rmsle"].mean(), "cv_RMSE": -r["test_rmse"].mean(), "cv_RMSE_sd": r["test_rmse"].std(),
                    "cv_MAE": -r["test_mae"].mean(), "cv_R2": r["test_r2"].mean(), "train_RMSE": -r["train_rmse"].mean()})
cv_table = pd.DataFrame(cv_rows)
save_table(cv_table, "q3_cv", "Q3 cross-validation on the training partition (RMSLE unitless, other errors in USD; tuned models at their best setting).", float_format="%.3f")
cv_table.round(3)"""))

cells.append(md("""Finalized settings: the CV-selected hyperparameters are written to `tables/q3_finalized.json`, which
`q3e_final_test.ipynb` reads for the single test evaluation."""))
cells.append(code("""def plain(v):
    return None if v is None else (v.item() if hasattr(v, "item") else v)
q3_final = {"dummy (mean)": {"params": {"strategy": "mean"}, "log_target": False},
            "ols": {"params": {}, "log_target": True}}
for name, gs in searches.items():
    q3_final[name] = {"params": {k.split("__")[-1]: plain(v) for k, v in gs.best_params_.items()}, "log_target": True,
                      "cv_RMSLE": -gs.best_score_}
q3_final["random_forest"]["params"]["n_estimators"] = 500
(TABLES / "q3_finalized.json").write_text(json.dumps(q3_final, indent=2) + "\\n")
q3_final"""))

cells.append(md("""Fold-level RMSE can be dominated by single houses. Per-fold scores of OLS and Ridge:"""))
cells.append(code("""fold_rows = []
for name, m in [("ols", fixed["ols"]), ("ridge", searches["ridge"].best_estimator_), ("random_forest", searches["random_forest"].best_estimator_)]:
    for k, (tr, te) in enumerate(KF.split(X_tr)):
        mm = clone(m).fit(X_tr.iloc[tr], y_tr.iloc[tr])
        p = mm.predict(X_tr.iloc[te])
        worst = np.abs(y_tr.iloc[te].values - p).max()
        fold_rows.append({"model": name, "fold": k + 1, "RMSE": root_mean_squared_error(y_tr.iloc[te], p),
                          "MAE": mean_absolute_error(y_tr.iloc[te], p), "largest_abs_error": worst,
                          "fold_has_house_over_4000sqft": bool((X_tr.iloc[te]["Gr Liv Area"] > 4000).any())})
folds = pd.DataFrame(fold_rows)
save_table(folds, "q3_cv_folds", "Per-fold CV errors (USD); a single house can dominate a fold's RMSE.", float_format="%.0f")
folds"""))

cells.append(md("""Representation check: the same OLS and Ridge fitted on the raw dollar target instead of log."""))
cells.append(code("""rep = []
for name, m_log, m_raw in [("ols", reg(LinearRegression()), reg(LinearRegression(), log_target=False)),
                           ("ridge", searches["ridge"].best_estimator_, reg(Ridge(alpha=searches["ridge"].best_params_[P + "alpha"]), log_target=False))]:
    for target, m in [("log", m_log), ("raw", m_raw)]:
        from sklearn.model_selection import cross_validate
        r = cross_validate(clone(m), X_tr, y_tr, cv=KF, scoring={"rmsle": SELECT, "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}, n_jobs=-1)
        rep.append({"model": name, "target": target, "cv_RMSLE": -r["test_rmsle"].mean(), "cv_RMSE": -r["test_rmse"].mean(), "cv_MAE": -r["test_mae"].mean()})
rep = pd.DataFrame(rep)
save_table(rep, "q3_target_transform", "Log versus raw target (5-fold CV; RMSE and MAE in USD).", float_format="%.4f")
rep"""))

# ---------------- (c)
cells.append(md("""## (c) Underfitting and overfitting

Three complexity axes, each with training versus validation RMSE (validation used for analysis
only; the tuned values above come from CV): tree depth, polynomial degree on six strong numeric
predictors, and training-set size (learning curves)."""))
cells.append(code("""depth_rows = []
for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]:
    m = reg(DecisionTreeRegressor(max_depth=d, random_state=SEED), scale=False).fit(X_tr, y_tr)
    depth_rows.append({"max_depth": "None" if d is None else d,
                       "train_RMSE": root_mean_squared_error(y_tr, m.predict(X_tr)),
                       "val_RMSE": root_mean_squared_error(y_va, m.predict(X_va)),
                       "train_RMSLE": -neg_rmsle(m, X_tr, y_tr), "val_RMSLE": -neg_rmsle(m, X_va, y_va)})
depth_tab = pd.DataFrame(depth_rows)

POLY = ["Overall Qual", "Gr Liv Area", "Total Bsmt SF", "Garage Cars", "Year Built", "Lot Area"]
poly_rows = []
for deg in [1, 2, 3, 4]:
    from sklearn.compose import TransformedTargetRegressor
    m = TransformedTargetRegressor(
        regressor=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PolynomialFeatures(deg, include_bias=False),
                                StandardScaler(), Ridge(alpha=1e-6)),
        func=np.log, inverse_func=np.exp).fit(X_tr[POLY], y_tr)
    n_feat = m.regressor_.named_steps["polynomialfeatures"].n_output_features_
    poly_rows.append({"degree": deg, "n_features": n_feat,
                      "train_RMSE": root_mean_squared_error(y_tr, m.predict(X_tr[POLY])),
                      "val_RMSE": root_mean_squared_error(y_va, m.predict(X_va[POLY])),
                      "val_MAE": mean_absolute_error(y_va, m.predict(X_va[POLY])),
                      "train_RMSLE": -neg_rmsle(m, X_tr[POLY], y_tr), "val_RMSLE": -neg_rmsle(m, X_va[POLY], y_va)})
poly_tab = pd.DataFrame(poly_rows)

sizes = np.linspace(0.1, 1.0, 8)
lc = {}
for name, m in [("ridge", searches["ridge"].best_estimator_), ("random_forest", searches["random_forest"].best_estimator_)]:
    n, tr_s, te_s = learning_curve(clone(m), X_tr, y_tr, train_sizes=sizes, cv=KF, scoring=SELECT, n_jobs=-1)
    lc[name] = (n, -tr_s.mean(1), -te_s.mean(1))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
x = [str(d) for d in depth_tab.max_depth]
axes[0].plot(x, depth_tab.train_RMSE / 1000, "o-", label="train"); axes[0].plot(x, depth_tab.val_RMSE / 1000, "s-", label="validation")
axes[0].set_xlabel("max_depth"); axes[0].set_title("Decision tree depth")
axes[1].plot(poly_tab.degree, poly_tab.train_RMSLE, "o-", label="train"); axes[1].plot(poly_tab.degree, poly_tab.val_RMSLE, "s-", label="validation")
axes[1].set_yscale("log"); axes[1].set_xlabel("polynomial degree (6 features)"); axes[1].set_ylabel("RMSLE (log axis)"); axes[1].set_title("Polynomial degree")
for name, (n, tr, te) in lc.items():
    line, = axes[2].plot(n, te, "s-", label=f"{name} CV")
    axes[2].plot(n, tr, "o:", color=line.get_color(), label=f"{name} train")
axes[2].set_xlabel("training rows"); axes[2].set_title("Learning curves (5-fold CV)")
axes[0].set_ylabel("RMSE (k USD)"); axes[2].set_ylabel("RMSLE")
for ax in axes:
    ax.legend(fontsize=7)
fig.tight_layout(); save_figure(fig, "q3_complexity"); plt.show()
save_table(depth_tab, "q3_tree_depth", "Decision tree regressor: training versus validation error by depth (RMSE in USD, RMSLE unitless).", float_format="%.4f")
save_table(poly_tab, "q3_polynomial", "Polynomial degree on six numeric predictors: training versus validation error (RMSE, MAE in USD; RMSLE unitless).", float_format="%.4g")
display(depth_tab.round(0)); poly_tab.round(0)"""))

cells.append(md("""Which validation houses make the degree-4 polynomial explode? The largest log-scale errors,
with the predictors that lie outside the training range, and the validation RMSLE after leaving
out the worst one and the worst three houses."""))
cells.append(code("""m4 = TransformedTargetRegressor(
    regressor=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PolynomialFeatures(4, include_bias=False),
                            StandardScaler(), Ridge(alpha=1e-6)),
    func=np.log, inverse_func=np.exp).fit(X_tr[POLY], y_tr)
p4 = pd.Series(m4.predict(X_va[POLY]), index=X_va.index)
log_err = np.log(np.clip(p4, 1.0, None)) - np.log(y_va)
lo, hi = X_tr[POLY].min(), X_tr[POLY].max()
worst = log_err.abs().sort_values(ascending=False).index[:5]
poly_worst = X_va.loc[worst, POLY].assign(
    outside_training_range=[", ".join(c for c in POLY if not lo[c] <= X_va.loc[i, c] <= hi[c]) or "none" for i in worst],
    actual=y_va[worst], predicted=p4[worst], log_error=log_err[worst])
rmsle_without = lambda k: float(np.sqrt((log_err.drop(worst[:k]) ** 2).mean()))
print(f"degree-4 validation RMSLE: all {rmsle_without(0):.3f} | without worst 1: {rmsle_without(1):.3f} | without worst 3: {rmsle_without(3):.3f}")
print("training maxima:", hi.to_dict())
save_table(poly_worst.reset_index().rename(columns={"index": "row"}), "q3_polynomial_worst",
           f"Degree-4 polynomial: the five validation houses with the largest log errors (validation RMSLE {rmsle_without(0):.2f}; "
           f"{rmsle_without(1):.2f} without the worst house, {rmsle_without(3):.2f} without the worst three).", float_format="%.4g")
poly_worst"""))

# ---------------- (d)
cells.append(md("""## (d) Ridge and Lasso: regularization strength, shrinkage and sparsity

CV curves come from the searches above. Coefficient paths are fitted on the training partition
(log target, standardized inputs) across the same alpha grids."""))
cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
for name, ax in [("ridge", axes[0]), ("lasso", axes[0])]:
    res = pd.DataFrame(searches[name].cv_results_)
    a = res["param_" + P + "alpha"].astype(float)
    ax.errorbar(a, -res.mean_test_rmsle, yerr=res.std_test_rmsle, fmt="o-", ms=3, capsize=2, label=f"{name} CV")
axes[0].set_xscale("log"); axes[0].set_xlabel("alpha"); axes[0].set_ylabel("CV RMSLE"); axes[0].legend(fontsize=7)
axes[0].set_title("CV error versus alpha")

prep = make_ames_preprocessor(NUM, CAT).fit(X_tr)
Z_tr = prep.transform(X_tr); names = prep.named_steps["columns"].get_feature_names_out()
ylog = np.log(y_tr)
show = ["Gr Liv Area", "Overall Qual", "Total Bsmt SF", "1st Flr SF", "Garage Cars", "Garage Area", "TotRms AbvGrd", "Year Built"]
idx = [list(names).index(f) for f in show]
paths = {}
for name, Model, grid in [("ridge", Ridge, np.logspace(-2, 4, 40)), ("lasso", Lasso, np.logspace(-5, -0.5, 40))]:
    coefs = np.array([(Model(alpha=a, max_iter=100000) if name == "lasso" else Model(alpha=a)).fit(Z_tr, ylog).coef_ for a in grid])
    paths[name] = (grid, coefs)
for ax, name in [(axes[1], "ridge"), (axes[2], "lasso")]:
    grid, coefs = paths[name]
    for j, f in zip(idx, show):
        ax.plot(grid, coefs[:, j], label=f)
    ax.axvline(searches[name].best_params_[P + "alpha"], color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_title(f"{name} coefficient paths (dotted: CV choice)")
axes[1].set_ylabel("coefficient (log price per sd)"); axes[2].legend(fontsize=6, ncol=2)
fig.tight_layout(); save_figure(fig, "q3_ridge_lasso"); plt.show()

nz = pd.DataFrame({"alpha": paths["lasso"][0], "lasso_nonzero_coefficients": (np.abs(paths["lasso"][1]) > 1e-10).sum(1)})
save_table(nz.iloc[::4], "q3_lasso_sparsity", "Lasso: number of non-zero coefficients (of %d) versus alpha." % Z_tr.shape[1], float_format="%.5f")
nz.iloc[::4]"""))

cells.append(code("""ols_fit = LinearRegression().fit(Z_tr, ylog)
ridge_fit = Ridge(alpha=searches["ridge"].best_params_[P + "alpha"]).fit(Z_tr, ylog)
lasso_fit = Lasso(alpha=searches["lasso"].best_params_[P + "alpha"], max_iter=100000).fit(Z_tr, ylog)
pair_feats = ["Garage Cars", "Garage Area", "Gr Liv Area", "TotRms AbvGrd", "Total Bsmt SF", "1st Flr SF", "Year Built", "Garage Yr Blt"]
coef_tab = pd.DataFrame({f: {"OLS": ols_fit.coef_[list(names).index(f)], "Ridge (CV alpha)": ridge_fit.coef_[list(names).index(f)],
                             "Lasso (CV alpha)": lasso_fit.coef_[list(names).index(f)]} for f in pair_feats}).T
summary = pd.DataFrame({"model": ["OLS", "Ridge", "Lasso"],
                        "alpha": [0, searches["ridge"].best_params_[P + "alpha"], searches["lasso"].best_params_[P + "alpha"]],
                        "L2_norm_of_coefficients": [np.linalg.norm(m.coef_) for m in [ols_fit, ridge_fit, lasso_fit]],
                        "max_abs_coefficient": [np.abs(m.coef_).max() for m in [ols_fit, ridge_fit, lasso_fit]],
                        "nonzero_coefficients": [(np.abs(m.coef_) > 1e-10).sum() for m in [ols_fit, ridge_fit, lasso_fit]]})
save_table(coef_tab.reset_index().rename(columns={"index": "feature"}), "q3_correlated_coefficients",
           "Coefficients (log price per standard deviation) of correlated feature pairs: OLS, Ridge and Lasso.", float_format="%.4f")
save_table(summary, "q3_shrinkage", "Shrinkage and sparsity at the CV-chosen alpha (%d input columns)." % Z_tr.shape[1], float_format="%.4f")
display(summary); coef_tab.round(4)"""))

# ---------------- (e)
cells.append(md("""## (e) Validation metrics, prediction and residual plots, large residuals

One validation house is a documented anomaly class (living area above 4000 sq ft sold as a
partial sale). It is **kept** in the validation results; a second, clearly labelled row per model
reports the metrics without it, to show how much a single house moves each metric."""))
cells.append(code("""final = {"dummy (mean)": fixed["dummy (mean)"], "ols": fixed["ols"]} | {n: gs.best_estimator_ for n, gs in searches.items()}
anomaly = (X_va["Gr Liv Area"] > 4000) & X_va["Sale Condition"].isin(["Partial", "Abnorml"])
print("validation anomalies:", list(X_va.index[anomaly]))
pred, val_rows = {}, []
for name, m in final.items():
    m = clone(m).fit(X_tr, y_tr)
    final[name] = m
    pred[name] = m.predict(X_va)
    val_rows.append({"model": name, "rows": "all validation"} | metrics(y_va, pred[name]))
    val_rows.append({"model": name, "rows": "excluding documented anomaly"} | metrics(y_va[~anomaly], pred[name][~anomaly]))
val_tab = pd.DataFrame(val_rows)
save_table(val_tab, "q3_validation", "Q3 validation metrics (MAE, RMSE in USD; R2, RMSLE unitless); second row per model excludes the single documented anomaly.", float_format="%.3f")
val_tab.round(3)"""))

cells.append(code("""fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
for col, name in enumerate(["ridge", "random_forest"]):
    p = pred[name]
    ax = axes[0, col]
    ax.scatter(y_va / 1000, p / 1000, s=6, alpha=0.5)
    ax.scatter(y_va[anomaly] / 1000, p[anomaly] / 1000, s=40, color="red", label="documented anomaly")
    lim = [0, max(y_va.max(), p.max()) / 1000 * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlabel("actual (k USD)"); ax.set_ylabel("predicted (k USD)")
    ax.set_title(f"{name}: predicted vs actual"); ax.legend(fontsize=7)
    ax = axes[1, col]
    ax.scatter(p / 1000, (y_va - p) / 1000, s=6, alpha=0.5)
    ax.scatter(p[anomaly] / 1000, (y_va[anomaly] - p[anomaly]) / 1000, s=40, color="red")
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("predicted (k USD)"); ax.set_ylabel("residual = actual - predicted (k USD)")
    ax.set_title(f"{name}: residuals vs predictions")
fig.tight_layout(); save_figure(fig, "q3_residuals"); plt.show()"""))

cells.append(code("""best_name = min(searches, key=lambda n: -searches[n].best_score_)
print("lowest CV RMSLE:", best_name)
cols = ["Gr Liv Area", "Overall Qual", "Overall Cond", "Year Built", "Neighborhood", "Sale Condition", "Sale Type", "Lot Area", "Total Bsmt SF"]
big_res = []
for name in dict.fromkeys(["ridge", best_name]):
    r = pd.Series(y_va.values - pred[name], index=X_va.index)
    top = r.abs().sort_values(ascending=False).index[:8]
    big_res.append(X_va.loc[top, cols].assign(model=name, actual=y_va[top], predicted=pred[name][X_va.index.get_indexer(top)].round(),
                                              residual=r[top].round()))
big_res = pd.concat(big_res).reset_index().rename(columns={"index": "row"})
save_table(big_res, "q3_large_residuals", "Eight largest validation residuals (USD) for Ridge and the lowest-CV-RMSLE model.", float_format="%.0f")
big_res"""))

cells.append(code("""r_ridge = pd.Series(y_va.values - pred["ridge"], index=X_va.index)
r_rf = pd.Series(y_va.values - pred["random_forest"], index=X_va.index)
seg = (pd.DataFrame({"Sale Condition": X_va["Sale Condition"], "ridge": r_ridge, "random_forest": r_rf})
       .groupby("Sale Condition").agg(n=("ridge", "size"), ridge_mean_residual=("ridge", "mean"), ridge_median_abs=("ridge", lambda s: s.abs().median()),
                                      rf_mean_residual=("random_forest", "mean"), rf_median_abs=("random_forest", lambda s: s.abs().median())))
price_band = pd.qcut(y_va, 5)
band = (pd.DataFrame({"band": price_band, "ridge": r_ridge, "random_forest": r_rf})  # ordered intervals, cheapest first
        .groupby("band", observed=True).agg(n=("ridge", "size"), ridge_mean_residual=("ridge", "mean"), rf_mean_residual=("random_forest", "mean")))
save_table(seg.reset_index(), "q3_residuals_by_sale", "Validation residuals (USD) by sale condition.", float_format="%.0f")
save_table(band.reset_index(), "q3_residuals_by_price", "Mean validation residual (USD) by actual-price quintile.", float_format="%.0f")
display(seg.round(0)); band.round(0)"""))

cells.append(md("""Sensitivity: the data documentation recommends removing houses above 4000 sq ft. Here the
non-normal sales among them (`Partial`, `Abnorml`) are removed from the **training** partition
only; the validation partition is unchanged."""))
cells.append(code("""drop = (X_tr["Gr Liv Area"] > 4000) & X_tr["Sale Condition"].isin(["Partial", "Abnorml"])
print("training rows removed:", list(X_tr.index[drop]))
sens = []
for name in ["ols", "ridge", "lasso", "random_forest"]:
    m = clone(final[name]).fit(X_tr[~drop], y_tr[~drop])
    p = m.predict(X_va)
    sens.append({"model": name, "training": "outliers removed"} | metrics(y_va, p)
                | {f"{k}_excl_anomaly": v for k, v in metrics(y_va[~anomaly], p[~anomaly]).items()})
    sens.append({"model": name, "training": "all rows"} | metrics(y_va, pred[name])
                | {f"{k}_excl_anomaly": v for k, v in metrics(y_va[~anomaly], pred[name][~anomaly]).items()})
sens = pd.DataFrame(sens)
save_table(sens, "q3_outlier_sensitivity", "Effect of removing documented training outliers on validation metrics (USD).", float_format="%.3f")
sens.round(3)"""))

cells.append(md("""Written interpretation for (a)–(e) is in the report."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
