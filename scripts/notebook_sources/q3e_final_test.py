"""Builds notebooks/q3e_final_test.ipynb: the single evaluation of the Q3 regression models on the Ames
test partition.

Nothing here tunes or selects: the hyperparameters are read from tables/q3_finalized.json, which
q3_regression.ipynb writes from its cross-validation (its SHA-256 is checked below).
"""

import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Q3 – Final evaluation on the Ames test partition (run once)

The hyperparameters of every Q3 model were chosen by 5-fold CV RMSLE on the training partition and
are read from `tables/q3_finalized.json`. Following the same protocol as Q5(e), each finalized model is
refitted on train + validation (2,344 houses) and scored on the test partition (586 houses) once.
The validation scores (trained on train only, Table `q3_validation`) are shown next to the test scores.
**Test results are reported; they do not change any model.**"""))

cells.append(code("""import hashlib, json
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

from takehome.config import SEED, TABLES
from takehome.data import ames_xy, load_test
from takehome.prep_ames import ames_columns, make_regressor, recode_quality
from takehome.report import save_table

pd.set_option("display.width", 180)

FINAL_SHA256 = "8d53a5bdd3bfb51df859388ced620cd30c71afe1cd2496d491c4182d628cb776"
assert hashlib.sha256((TABLES / "q3_finalized.json").read_bytes()).hexdigest() == FINAL_SHA256, \\
    "tables/q3_finalized.json differs from the finalized version"
final = json.loads((TABLES / "q3_finalized.json").read_text())

X_tr, y_tr = ames_xy("train")
X_va, y_va = ames_xy("val")
X_te, y_te = load_test("ames")  # the Ames test partition is read here for the first and only time
X_fit, y_fit = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
NUM, CAT = ames_columns(recode_quality(X_tr))
print(f"refit rows: {len(y_fit):,} | test rows: {len(y_te):,} | test mean price: {y_te.mean():,.0f}")

def metrics(y, p):
    rmsle = np.sqrt(np.mean((np.log(y) - np.log(np.clip(p, 1.0, None))) ** 2))
    return {"MAE": mean_absolute_error(y, p), "RMSE": root_mean_squared_error(y, p), "R2": r2_score(y, p), "RMSLE": rmsle}"""))

cells.append(code("""def build(name):
    p = final[name]["params"]
    if name == "dummy (mean)":
        return DummyRegressor(strategy="mean")
    model, scale = {
        "ols": (LinearRegression(), True),
        "ridge": (Ridge(alpha=p.get("alpha")), True),
        "lasso": (Lasso(alpha=p.get("alpha"), max_iter=100000), True),
        "tree": (DecisionTreeRegressor(max_depth=p.get("max_depth"), min_samples_leaf=p.get("min_samples_leaf"),
                                       random_state=SEED), False),
        "random_forest": (RandomForestRegressor(n_estimators=p.get("n_estimators"), max_features=p.get("max_features"),
                                                min_samples_leaf=p.get("min_samples_leaf"), random_state=SEED, n_jobs=1), False),
    }[name]
    return make_regressor(model, NUM, CAT, log_target=True, scale=scale)

anomaly = (X_te["Gr Liv Area"] > 4000) & X_te["Sale Condition"].isin(["Partial", "Abnorml"])
print("documented anomalies in test:", list(X_te.index[anomaly]))
rows, pred = [], {}
for name in final:
    m = build(name).fit(X_fit, y_fit)
    pred[name] = m.predict(X_te)
    rows.append({"model": name, "rows": "all test"} | metrics(y_te, pred[name]))
    if anomaly.any():
        rows.append({"model": name, "rows": "excluding documented anomaly"} | metrics(y_te[~anomaly], pred[name][~anomaly]))
test_tab = pd.DataFrame(rows)
if not anomaly.any():
    test_tab = test_tab.drop(columns="rows")  # no documented anomaly in test: one row per model
save_table(test_tab, "q3_test_results",
           "Q3: single test evaluation of the finalized regression models (refitted on train + validation; MAE, RMSE in USD; R2, RMSLE unitless).",
           float_format="%.3f")
test_tab.round(3)"""))

cells.append(code("""val = pd.read_csv(TABLES / "q3_validation.csv").query("rows == 'all validation'").set_index("model")
te = (test_tab.query("rows == 'all test'") if "rows" in test_tab else test_tab).set_index("model")
cmp = pd.DataFrame({"val_RMSLE": val["RMSLE"], "test_RMSLE": te["RMSLE"], "val_MAE": val["MAE"], "test_MAE": te["MAE"],
                    "val_R2": val["R2"], "test_R2": te["R2"]}).loc[list(final)]
cmp["val_rank"] = cmp["val_RMSLE"].rank().astype(int)
cmp["test_rank"] = cmp["test_RMSLE"].rank().astype(int)
save_table(cmp.reset_index().rename(columns={"index": "model"}), "q3_val_vs_test",
           "Q3: validation (trained on train) versus test (refitted on train + validation); MAE in USD, ranks by RMSLE.",
           float_format="%.3f")
cmp.round(3)"""))

cells.append(md("""Written interpretation is in the report (section 5.2)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
