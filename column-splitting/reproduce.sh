#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
#
# One command to rebuild results.
#   bash reproduce.sh demo     synthetic data only: tests and the single-patient demo (about a minute)
#   bash reproduce.sh          main experiments on the three datasets that download without an account (about three hours on 2 CPU cores)
#   bash reproduce.sh all      all seven datasets; first place the Kaggle files as described in SOURCES.md
# Saved results in results/ are never overwritten: re-runs happen in build/run/ and are compared with them.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
MODE="${1:-public}"
case "$MODE" in demo|public|all) ;; *) echo "usage: bash reproduce.sh [demo|public|all]"; exit 2;; esac

if [ -z "${SKIP_VENV:-}" ]; then
  [ -d .venv ] || python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install -q -r requirements.txt
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

echo "== tests"
PYTHONPATH="$ROOT" python -m pytest -q tests
echo "== synthetic single-patient demo"
PYTHONPATH="$ROOT" python demo/run_demo.py
[ "$MODE" = demo ] && exit 0

RUN="$ROOT/build/run"
rm -rf "$RUN"; mkdir -p "$RUN/results" "$RUN/data" "$ROOT/build/cache"
cp -r skas experiments tests demo "$RUN/"
if [ "$MODE" = all ]; then cp -r data/raw "$RUN/data/raw"; fi
cd "$RUN"
export PYTHONPATH="$RUN"

echo "== datasets"
python "$ROOT/tools/fetch_retail.py" "$ROOT/build/cache" data/online_retail_II.xlsx
python experiments/data_prep.py
python experiments/g_prep.py tpch
python experiments/g_prep.py diabetes
SETS="retail tpch diabetes"
if [ "$MODE" = all ]; then
  for d in olist instacart rossmann homecredit; do python experiments/g_prep.py "$d"; done
  SETS="retail tpch diabetes olist instacart rossmann homecredit"
fi
python -m pytest -q tests

echo "== experiments"
for d in $SETS; do python experiments/g_run.py "$d" 20; done
python experiments/e16_joint.py retail 5 20
for d in $SETS; do [ "$d" = retail ] || python experiments/e16_joint.py "$d" 10 20; done
python experiments/e16_joint.py tpch 10 20 bin
python experiments/e16_joint.py diabetes 10 20 bin
if [ "$MODE" = all ]; then
  python experiments/e16_joint.py olist 10 20 bin
  python experiments/e16_joint.py homecredit 5 20 bin
fi
for d in $SETS; do python experiments/e18_readable_column.py "$d" 3 20; done
for d in $SETS; do python experiments/e19_layouts.py "$d" attack 3 20; python experiments/e19_layouts.py "$d" hide 10; done
python experiments/e19_recheck.py
python experiments/e12_baseline.py 20
python experiments/e15_tag_finder.py retail 5
python experiments/e15_tag_finder.py tpch 5
python experiments/e14.py retail known 20
python experiments/e14.py retail inserts 20
python experiments/e17_ks_check.py diabetes 20 10 9000
if [ "$MODE" = all ]; then python experiments/build_tables.py; fi

echo "== one masked column per attribute (SKAS_LAYOUT=spread1)"
ONE="$RUN/one"; mkdir -p "$ONE/results"; cp -r skas experiments data "$ONE/"
(
  cd "$ONE"; export PYTHONPATH="$ONE" SKAS_LAYOUT=spread1
  for d in $SETS; do python experiments/g_run.py "$d" 20; python experiments/e18_readable_column.py "$d" 3 20; done
  python experiments/e16_joint.py retail 5 20
  for d in $SETS; do [ "$d" = retail ] || python experiments/e16_joint.py "$d" 10 20; done
  python experiments/e16_joint.py tpch 10 20 bin
  python experiments/e16_joint.py diabetes 10 20 bin
  python experiments/e14.py retail known 20
  python experiments/e14.py retail inserts 20
  python experiments/e17_ks_check.py diabetes 20 10 9000
  python experiments/e8_cost.py
)

echo "== comparison with saved results"
python "$ROOT/tools/compare_results.py" "$ROOT/results" "$RUN/results" > "$ROOT/build/comparison.md"
python "$ROOT/tools/compare_results.py" "$ROOT/results/one_column" "$ONE/results" > "$ROOT/build/comparison_one_column.md"
echo "written: build/comparison.md, build/comparison_one_column.md"
