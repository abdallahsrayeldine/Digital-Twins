#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
#
# One command to rebuild results.
#   bash reproduce.sh demo        tests and one small synthetic example (a few minutes)
#   bash reproduce.sh synthetic   the 99 synthetic random graphs, no download
#   bash reproduce.sh             downloads the four networks and rebuilds all tables (more than an hour)
# Saved tables in results/tables are never overwritten: new ones are written to build/.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
MODE="${1:-full}"
case "$MODE" in demo|synthetic|full) ;; *) echo "usage: bash reproduce.sh [demo|synthetic|full]"; exit 2;; esac

if [ -z "${SKIP_VENV:-}" ]; then
  [ -d .venv ] || python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install -q -r code/requirements.txt
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MPLBACKEND=Agg

echo "== tests"
python -m pytest -q -p no:cacheprovider code/tests/test_heuristics.py
python code/tests/test_lex.py | tee /tmp/test_lex.$$.log | tail -3
grep -q '^FAILURES 0$' /tmp/test_lex.$$.log; rm -f /tmp/test_lex.$$.log
echo "== example"
python code/example.py
[ "$MODE" = demo ] && exit 0

RAW="$ROOT/build/raw"; TABLES="$ROOT/build/tables"
rm -rf "$RAW" "$TABLES"
EXTRA=""
if [ "$MODE" = synthetic ]; then EXTRA="--no-real"; else echo "== networks"; python tools/fetch_datasets.py; fi

echo "== experiments"
python code/experiments/run_all.py --part splitting --out "$RAW" $EXTRA
[ "$MODE" = full ] && python code/experiments/run_all.py --part lt-real --out "$RAW"
python code/experiments/run_all.py --part lt-syn --out "$RAW"
python code/experiments/make_tables.py --res "$RAW" --out "$TABLES"
python tools/compare_tables.py results/tables/summary.json "$TABLES/summary.json" > build/comparison.md
echo "written: build/tables, build/comparison.md"
