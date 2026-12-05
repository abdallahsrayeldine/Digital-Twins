# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E7c: empirical check of the analytic false-accept probability of E7b (final c4 encoder, oracle table). For 6 known rows with per-row
FAR between 1e-3 and 3e-2, test 20,000 random wrong seeds by the real reconstruct path and compare the pass rate with the product of widths."""
import numpy as np, pandas as pd, time
from skas.relation import split_relation, reconstruct_relation
from experiments.e7b_known_rows_final import widths, df, SENS, SC
from experiments.common import COND2
seed = b"e7c"; st, ad = split_relation(df, {c: "spread3" for c in SENS}, seed, rng_seed=1, scale=SC, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
w = widths(st, ad, seed, df); far = w["Quantity"] * w["Price"] * w["Customer ID"]
rs = np.random.default_rng(11); pool = np.where((far >= 1e-3) & (far <= 3e-2))[0]; rows = []
for i in rs.choice(pool, 6, replace=False):
    sub = st.iloc[[i]].copy(); truth = df.iloc[[i]]; hit = 0; t0 = time.time(); N = 20000
    # a single row: Customer ID context-keyed by its Invoice; the stored subset keeps the Invoice column
    for j in range(N):
        b = reconstruct_relation(sub, ad, f"w{j}".encode())
        hit += int(abs(b.Quantity.iloc[0] - truth.Quantity.iloc[0]) < 1e-9 and abs(b.Price.iloc[0] - truth.Price.iloc[0]) < 5e-4 and b["Customer ID"].iloc[0] == truth["Customer ID"].iloc[0])
    rows.append(dict(row=int(i), analytic_far=float(far[i]), empirical_pass=hit / N, hits=hit, N=N, expected_hits=round(far[i] * N, 1), secs=round(time.time() - t0)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/e7c_validate_far.csv", index=False)
