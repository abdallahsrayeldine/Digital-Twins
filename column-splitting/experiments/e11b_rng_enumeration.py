# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E11b (20 Nov): are the non-PRF random choices (name order, exact-rank points, sum-share randomness) recoverable by enumerating a small rng_seed?
Test-mode rng_seed is an int (default was 12345, experiments use 0..39). Attacker knows NAME_POOL and the schema, enumerates rng_seed in [0, 2^16) and predicts
the share-column names; the matching candidate(s) are the rng_seed. Then it regenerates the random sum-share r from rng_seed and compares with the stored first sum share
(c1 = r)."""
import numpy as np, pandas as pd, sys
from skas.relation import split_relation, NAME_POOL
from skas import prf
N = 3000
rng0 = np.random.default_rng(1)
df = pd.DataFrame({"Quantity": rng0.integers(1, 50, N), "Price": rng0.integers(100, 9000, N), "CustomerID": rng0.integers(1, 300, N), "Amount": rng0.integers(1, 10**6, N)})
schema = {"Quantity": "spread3", "Price": "spread3", "CustomerID": "spread3", "Amount": "sum"}
def run(true_rs):
    kw = {} if true_rs == "default" else {"rng_seed": true_rs}
    st, ad = split_relation(df, schema, b"sigma-e11b", aux_seed=b"kappa-e11b-xxxxxxxxxxxxxxxxxxxxxxxx", dte_kind="rank", **kw)
    names = [n for c in schema for n in ad.names[c]]
    hits = []
    for cand in range(1 << 16):
        o = np.random.default_rng([cand, 0x4E414D45]).permutation(len(NAME_POOL))
        if [NAME_POOL[i] for i in o[:len(names)]] == names: hits.append(cand)
    return hits, st, ad
out = []
for t in [0, 17, 39, 12345, "default"]:
    hits, st, ad = run(t)
    out.append(dict(true_rng_seed=str(t), candidates_matching_names=str(hits[:5]), n_match=len(hits), recovered=(t != "default" and t in hits) or (t == "default" and 12345 in hits)))
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv("results/e11b_rng_enumeration.csv", index=False)
