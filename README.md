# CENG 463 Take-Home Midterm (Fall 2026)

End-to-end machine-learning study for the CENG 463 take-home midterm (İzmir Institute of Technology).

| Questions | Task | Dataset |
|---|---|---|
| Q1, Q2, Q4, Q5 | Binary classification: will the client subscribe to a term deposit? | UCI Bank Marketing, `bank-additional-full.csv` (Moro, Cortez & Rita, 2014) |
| Q3 | Regression: house sale price (USD) | Ames Housing (De Cock, 2011) |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. One command reruns everything from a
clean clone (data download, splits, all notebooks in order, including the final test evaluation):

```bash
bash scripts/reproduce.sh
```

Step by step:

```bash
uv sync                                   # exact package versions from uv.lock
uv run python scripts/download_data.py    # fetches both datasets, verifies SHA-256
uv run python scripts/env_report.py       # writes ENVIRONMENT.md
uv run python scripts/make_splits.py      # fixed train/val/test indices (seed 463)
```

Without uv: `python -m venv .venv && .venv/bin/pip install -r requirements.txt -e .`

Notebooks in `notebooks/` run in this order: `q1_data_leakage`, `q2_classification`,
`q3_regression`, `q4_trees_ensembles`, `q5_robustness_selection`, `q5b_corruption_detail`,
`q3e_final_test`, `q5e_final_test`. Each can be executed headless with
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.
Each notebook is generated from `scripts/notebook_sources/<name>.py`
(`uv run python scripts/notebook_sources/<name>.py notebooks/<name>.ipynb`).
After executing, `uv run python scripts/clean_notebook_paths.py notebooks/*.ipynb` replaces
machine-specific paths that library warnings print into the outputs. Every table and figure in the report is
written by code to `tables/` and `figures/`; nothing is typed in by hand. `scripts/report_tables.py` builds
the report-layout versions of a few tables (selected Q3/Q4 hyperparameters, importance, Q5 selection) from
the generated CSV/JSON files. Figure style (fonts, colours, axes) comes from `notebooks/matplotlibrc`,
which matplotlib reads because notebooks execute in `notebooks/`; it changes no data. The serif face is
Charter (as in the report); machines without it fall back to STIX Two Text or DejaVu Serif.

Training and inference times are measured on every run, so the timing columns and the cost-based
Q5 tables (`q5_selection`, `q5_sensitivity`, `q5_random_weights`) vary slightly between runs. All
scores, the selected model and the test results are identical across runs (checked on a clean clone,
2026-11-28).

### Frozen selection rule and the test evaluation

- `tables/q5_frozen.json` was written by `q5_robustness_selection.ipynb` on 2026-11-12. On
  2026-11-14, before any test data was read, the field `refit_before_test` was added to it by hand
  to record the decision to refit every candidate on train + validation before the test
  evaluation; the Q5 notebook source was updated to write the same field. The committed Q5 notebook
  was not re-executed after that change, because re-executing it rewrites the frozen file; its
  source therefore differs from `scripts/notebook_sources/q5_robustness_selection.py` only in that
  field and one sentence describing it.
- The weights were confirmed on 2026-11-25 and the file was frozen; `q5e_final_test.ipynb` was
  then run. The notebook checks that the frozen file is unchanged against its recorded SHA-256
  (`c7980cde90fec006343e4372b3da57b0638076b1ea6007fc9cec4c4dce29e02d`).
- Re-running `q5_robustness_selection.ipynb` rewrites `tables/q5_frozen.json` (new timestamp), and
  `q5e_final_test.ipynb` then stops. Keep a copy of the file before re-running Q5 and restore it
  before Q5e (`scripts/reproduce.sh` does this).

## Report

```bash
uv run python scripts/env_report.py       # environment table (run on the machine that produced the results)
cd report && tectonic -X compile main.tex # needs Tectonic (or any LaTeX with latexmk)
uv run python scripts/check_report.py     # lists remaining drafting markers and missing inputs
```

## Layout

```
data/raw/     downloaded data (not committed; recreated by the download script)
splits/       fixed train/validation/test row indices
src/takehome/ shared code: paths, seed, loaders
scripts/      download, split, reproduce, notebook-source and report scripts
notebooks/    one notebook per question
tables/       generated tables (.csv, .tex)
figures/      generated figures (.pdf, .png)
report/       LaTeX source and compiled PDF
```

## Protocol

- Random seed 463 everywhere.
- The test splits are fixed once and each is read by a single notebook, once: Ames in `q3e_final_test`
  (after `tables/q3_finalized.json` is written; SHA-256 checked), Bank in `q5e_final_test`.
- All preprocessing is fitted inside scikit-learn pipelines, so it only ever sees training folds.

## Data sources and licences

- S. Moro, P. Cortez, P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.*
  Decision Support Systems 62:22–31, 2014. UCI ML Repository, dataset 222, CC BY 4.0.
- D. De Cock. *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression
  Project.* Journal of Statistics Education 19(3), 2011.

LLM assistance is disclosed in Section 8 of the report.
