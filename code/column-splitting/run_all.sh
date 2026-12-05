#!/bin/bash
# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
# Records the order of the 26 Nov 2026 runs; it writes into results/ in place. Prefer reproduce.sh.
# Download the datasets first (see SOURCES.md) into data/,
# then convert them: PYTHONPATH=. python3 experiments/g_prep.py <name>   (see the functions in g_prep.py)
# Retail needs experiments/data_prep.py first.  Each step writes to results/.
set -e
export PYTHONPATH=.
python3 -m pytest -q tests
for d in retail tpch diabetes olist instacart rossmann homecredit; do
  python3 experiments/g_run.py $d 20          # per-dataset battery
done
for d in tpch diabetes olist instacart rossmann homecredit; do python3 experiments/e16_joint.py $d 10 20; done
python3 experiments/e16_joint.py retail 5 20
for d in tpch diabetes olist; do python3 experiments/e16_joint.py $d 10 20 bin; done
python3 experiments/e16_joint.py homecredit 5 20 bin
python3 experiments/e17_ks_check.py diabetes 20 10 9000
for d in retail tpch diabetes olist instacart rossmann homecredit; do python3 experiments/e18_readable_column.py $d 3 20; done
python3 experiments/e12_baseline.py 20
python3 experiments/e15_tag_finder.py retail 5; python3 experiments/e15_tag_finder.py tpch 5
python3 experiments/e14.py retail known 20
python3 experiments/e14.py retail inserts 20
python3 experiments/build_tables.py                # writes results/table3_rows.tex, table5_rows.tex
