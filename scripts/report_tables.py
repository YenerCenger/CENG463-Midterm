"""Report-layout tables built from the generated CSV/JSON files (no model is fitted here).

Usage: uv run python scripts/report_tables.py   (after the notebooks; reproduce.sh runs it last)

Writes:
- tables/q3_finalized_report.tex, tables/q4_finalized_report.tex: the selected hyperparameters of the
  Q3 and Q4 models (from q3_finalized.json, q4_finalized.json and q4_grid.csv);
- tables/q4_importance_report.tex: the impurity/permutation importance table (q4_importance.csv) in a
  layout that fits the page (one column pair per model; the permutation SDs stay in the CSV);
- tables/q5_selection_report.tex: the Q5(d) selection table (q5_selection.csv) split into a raw-criteria
  panel and a normalised-score panel.
"""

import json

import pandas as pd

from takehome.config import TABLES


def tex(s) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def table(caption, label, colspec, header, rows, note=None):
    out = ["\\begin{table}[htbp]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", *header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    if note:
        out.append(f"\\par\\smallskip\\footnotesize {note}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def fmt(v):
    if v is None:
        return "none"
    if isinstance(v, float):
        return f"{v:.4g}"
    return tex(v)


def params(d):
    return ", ".join(f"{tex(k)}\\,=\\,{fmt(v)}" for k, v in d.items()) or "--"


def q3_finalized():
    final = json.loads((TABLES / "q3_finalized.json").read_text())
    cv = pd.read_csv(TABLES / "q3_cv.csv").set_index("model")["cv_RMSLE"]
    names = {"dummy (mean)": "Dummy", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
             "tree": "Decision tree", "random_forest": "Random forest"}
    rows = []
    for k, v in final.items():
        p = dict(v["params"])
        target = "log(price)" if v["log_target"] else "price"
        rows.append(f"{names[k]} & {params(p)} & {target} & {cv[k]:.4f} \\\\")
    (TABLES / "q3_finalized_report.tex").write_text(table(
        "Finalized Q3 regression models: hyperparameters selected by 5-fold CV RMSLE on the training partition.",
        "tab:q3_finalized", "l>{\\raggedright\\arraybackslash}p{0.42\\linewidth}ll", ["model & selected hyperparameters & fitted on & CV RMSLE \\\\"], rows,
        "Grids in Section~\\ref{sec:validation}; the random forest uses 500 trees. These settings are "
        "the ones refitted for the single test evaluation (Table~\\ref{tab:q3_test_results})."))


def q4_finalized():
    final = json.loads((TABLES / "q4_finalized.json").read_text())
    grid = pd.read_csv(TABLES / "q4_grid.csv").query("rank == 1").set_index("model")
    names = {"tree": "Decision tree", "random_forest": "Random forest", "adaboost": "AdaBoost",
             "gradient_boosting": "Gradient boosting", "logreg (Q2 reference)": "Log.\\ regression (Q2 ref.)"}
    rows = []
    for k, v in final.items():
        p = dict(v["params"])
        if k == "adaboost":
            p = {"base_max_depth": p.pop("max_depth"), **p}
        cv = (f"{grid.loc[k, 'cv_pr_auc']:.4f} $\\pm$ {grid.loc[k, 'cv_sd']:.4f}" if k in grid.index else "see Table~\\ref{tab:q2_finalized}")
        rows.append(f"{names[k]} & {params(p)} & {v['threshold']:.2f} & {cv} \\\\")
    (TABLES / "q4_finalized_report.tex").write_text(table(
        "Finalized Q4 models: configuration selected by 5-fold CV PR-AUC, and decision threshold chosen by out-of-fold Macro-F1 (training data only).",
        "tab:q4_finalized", ">{\\raggedright\\arraybackslash}p{0.17\\linewidth}>{\\raggedright\\arraybackslash}p{0.42\\linewidth}cl",
        ["model & selected hyperparameters & thresh. & CV PR-AUC ($\\pm$ SD) \\\\"], rows,
        "SD: population standard deviation over the 5 folds (ddof = 0, as reported by scikit-learn); Table~\\ref{tab:q5_cv_summary} uses the sample SD (ddof = 1), which is larger by a factor $\\sqrt{5/4}$. "
        "Full grid results in \\texttt{tables/q4\\_grid.csv}. These are the Q4 candidates carried into Q5."))


def q4_importance():
    df = pd.read_csv(TABLES / "q4_importance.csv")
    models = [("tree", "Tree"), ("random_forest", "Random forest"), ("adaboost", "AdaBoost"), ("gradient_boosting", "Grad.\\ boosting")]
    header = [" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, n in models) + " \\\\",
              " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(models))),
              "feature & " + " & ".join("imp. & perm." for _ in models) + " \\\\"]
    rows = []
    for _, r in df.iterrows():
        cells = []
        for m, _ in models:
            cells += [f"{r[m + ':impurity']:.3f}", f"{r[m + ':permutation']:.3f}"]
        rows.append(f"\\texttt{{{tex(r['feature'])}}} & " + " & ".join(cells) + " \\\\")
    (TABLES / "q4_importance_report.tex").write_text(table(
        "Built-in impurity importance (imp.; one-hot columns summed per original feature) versus permutation "
        "importance on validation (perm.; mean drop in ROC-AUC over 10 repeats).",
        "tab:q4_importance", "l" + "rr" * len(models), header, rows,
        "Permutation standard deviations (at most 0.006) are in \\texttt{tables/q4\\_importance.csv}."))


def q5_selection():
    df = pd.read_csv(TABLES / "q5_selection.csv")
    raw_h = ["rank & model & CV Macro-F1 (SD) & robust.\\ drop & train (s) & infer.\\ (ms/1000) & interp.\\ (1--5) & simpl.\\ (1--5) \\\\"]
    norm_h = ["rank & model & perform. & robust. & interpret. & cost & simplic. & weighted total \\\\"]
    raw, norm = [], []
    for _, r in df.iterrows():
        raw.append(f"{int(r['rank'])} & {tex(r['model'])} & {r['cv_macro_f1']:.4f} ({r['cv_macro_f1_sd']:.4f}) & "
                   f"{r['robustness_mean_drop']:.4f} & {r['train_time_s']:.2f} & {1000 * r['inference_s_per_1000']:.1f} & "
                   f"{int(r['interpretability_score'])} & {int(r['simplicity_score'])} \\\\")
        norm.append(f"{int(r['rank'])} & {tex(r['model'])} & {r['norm_performance']:.3f} & {r['norm_robustness']:.3f} & "
                    f"{r['norm_interpretability']:.3f} & {r['norm_cost']:.3f} & {r['norm_simplicity']:.3f} & "
                    f"\\textbf{{{r['weighted_total']:.3f}}} \\\\")
    out = ["\\begin{table}[htbp]", "\\centering\\small",
           "\\caption{Q5(d): multi-criteria selection table. (a) measured and assigned criteria (robust.\\ drop: mean Macro-F1 drop "
           "under hidden features; infer.: inference time); (b) min--max normalised scores (1 = best) and weighted total.}", "\\label{tab:q5_selection}",
           "\\textbf{(a) Criteria}\\par\\smallskip",
           "\\begin{adjustbox}{max width=\\linewidth}", "\\begin{tabular}{clcrrrcc}", "\\toprule", *raw_h, "\\midrule", *raw,
           "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}", "\\par\\bigskip", "\\textbf{(b) Normalised scores}\\par\\smallskip",
           "\\begin{tabular}{clrrrrrr}", "\\toprule", *norm_h, "\\midrule", *norm, "\\bottomrule", "\\end{tabular}",
           "\\end{table}"]
    (TABLES / "q5_selection_report.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    q3_finalized()
    q4_finalized()
    q4_importance()
    q5_selection()
    print("written: q3_finalized_report, q4_finalized_report, q4_importance_report, q5_selection_report")
