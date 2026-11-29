#!/usr/bin/env bash
# Reproduce every table and figure from a clean clone, in the order the study was run.
#
#   bash scripts/reproduce.sh
#
# Needs uv and Python 3.12. Approximate run time on the machine in ENVIRONMENT.md: ~40 min
# (Q4 alone ~25 min); longer on a busy or slower machine.
#
# Note on Q5e: q5_robustness_selection.ipynb rewrites tables/q5_frozen.json (its "frozen_on"
# timestamp changes on every run). The single test evaluation must use the selection rule exactly
# as it was frozen, so the script keeps a copy of the frozen file and restores it before Q5e;
# q5e_final_test.ipynb checks the file's SHA-256 and refuses to run otherwise. Re-running Q5e reproduces the committed test
# tables exactly; it does not re-select anything.
set -euo pipefail
cd "$(dirname "$0")/.."

uv sync
uv run python scripts/download_data.py
uv run python scripts/make_splits.py
cp tables/q5_frozen.json "${TMPDIR:-/tmp}/q5_frozen.json.keep"

run() { echo "== $1"; uv run jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.timeout=-1 "notebooks/$1.ipynb"; }

for nb in q1_data_leakage q2_classification q3_regression q4_trees_ensembles \
          q5_robustness_selection q5b_corruption_detail; do
  run "$nb"
done

cp "${TMPDIR:-/tmp}/q5_frozen.json.keep" tables/q5_frozen.json
run q3e_final_test
run q5e_final_test
uv run python scripts/report_tables.py
uv run python scripts/env_report.py

uv run python scripts/clean_notebook_paths.py notebooks/*.ipynb
echo "Done. Training/inference times and the cost-based Q5 tables vary slightly between runs;"
echo "all scores, the selected model and the test results are identical."
