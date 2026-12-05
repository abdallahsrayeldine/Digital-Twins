# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E7: how many known rows confirm a guessed seed (full cleaned dataset, SO family).

For each column, pick k known rows at random, then try N wrong seeds; a wrong seed
'passes' if decoding reproduces all k known plaintexts. Reports the pass rate
against k, next to the analytic value prod p(u_i).
"""
import numpy as np, pandas as pd, csv
from skas import prf
from skas.relation import split_relation
from skas.prf import U64

df = pd.read_pickle("data/retail_clean.pkl")
SEED = b"admin-seed-E7"
SCALE = {"Price": 1000}
cols = ["Quantity", "Price", "Customer ID"]
st, ad = split_relation(df, {c: "so" for c in cols}, SEED, scale=SCALE)
rng = np.random.default_rng(0)
N = 20000
rows = []
for c in cols:
    n1, n2 = ad.names[c]
    c1 = st[n1].to_numpy(dtype=U64); c2 = st[n2].to_numpy(dtype=U64)
    dte = ad.dte[c]
    truth = np.round(df[c].to_numpy() * SCALE.get(c, 1)).astype(np.int64)
    for k in (1, 2, 3, 4, 6, 8):
        idx = rng.choice(len(df), size=k, replace=False)
        kn = truth[idx]
        analytic = float(np.prod(dte.prob(kn)))
        passed = 0
        for t in range(N):
            ws = b"wrong-%d" % t
            m = prf.prf64(ws, "mask", c, idx.astype(U64)) & U64(dte.M - 1)
            s = (c2[idx] + c1[idx] - m) & U64(dte.M - 1)
            passed += bool(np.array_equal(dte.decode(s), kn))
        rows.append({"column": c, "k_known_rows": k, "wrong_seeds_tried": N,
                     "pass_rate": passed / N, "analytic_prod_p": analytic,
                     "known_values": list(map(int, kn))})
        print(c, k, passed / N, round(analytic, 6))
pd.DataFrame(rows).to_csv("results/e7_known_rows.csv", index=False)
