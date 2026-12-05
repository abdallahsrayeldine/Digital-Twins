# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E7d: diagnose E7c row 427909 (46 hits vs 26 expected from the product of widths). Same split as E7c (seed b'e7c', rng_seed 1). For a few
rows, run N wrong seeds through the real reconstruct path and record per attribute: Quantity correct, Price correct, Price correct given
Quantity correct, Customer ID correct; compare each rate with its own analytic width (Price width conditional on Quantity correct).
Also report rows' identifiers (StockCode, Quantity, Price, invoice size) and the group sizes, to see which step of the chain misses."""
import sys, numpy as np, pandas as pd, time
from skas.relation import split_relation, reconstruct_relation
from experiments.e7b_known_rows_final import widths, df, SENS, SC
from experiments.common import COND2
seed = b"e7c"; st, ad = split_relation(df, {c: "spread3" for c in SENS}, seed, rng_seed=1, scale=SC, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
w = widths(st, ad, seed, df); N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; res = []
for i in [427909, 640939, 115150]:
    sub = st.iloc[[i]].copy(); t = df.iloc[i]; q = p = pq = c = a = 0; t0 = time.time()
    for j in range(N):
        b = reconstruct_relation(sub, ad, f"d{j}".encode()); qo = abs(b.Quantity.iloc[0] - t.Quantity) < 1e-9; po = abs(b.Price.iloc[0] - t.Price) < 5e-4; co = b["Customer ID"].iloc[0] == t["Customer ID"]
        q += qo; p += po; pq += (po and qo); c += co; a += (qo and po and co)
    r = dict(row=i, stock=t.StockCode, quantity=t.Quantity, price=t.Price, inv_size=int(t.inv_size), w_quantity=w["Quantity"][i], emp_quantity=q / N, w_price=w["Price"][i], emp_price_and_quantity=pq / N, emp_price_given_quantity=pq / max(q, 1),
             w_customer=w["Customer ID"][i], emp_customer=c / N, w_all=w["Quantity"][i] * w["Price"][i] * w["Customer ID"][i], emp_all=a / N, hits=int(a), N=N, secs=round(time.time() - t0))
    res.append(r); print(r, flush=True)
pd.DataFrame(res).to_csv("results/e7d_diagnose_far.csv", index=False)
