# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E11: do stored share-column names verify the honey seed?"""
import numpy as np, pandas as pd, os, sys
from skas import prf
from skas.relation import split_relation, NAME_POOL
rng = np.random.default_rng(0)
n = 2000
df = pd.DataFrame({"Quantity": rng.integers(1, 50, n), "Price": rng.integers(100, 9000, n),
                   "CustomerID": rng.integers(1, 300, n), "Amount": rng.integers(1, 10**6, n)})
schema = {"Quantity": "spread3", "Price": "spread3", "CustomerID": "spread3", "Amount": "sum"}
seed = b"honey-seed-0123456"; aux = b"aux-key-independent-xxxxxxxxxxxxxxxx"
stored, admin = split_relation(df, schema, seed, aux_seed=aux, dte_kind="rank")
counts = [len(admin.names[c]) for c in schema]
true_names = [nm for c in schema for nm in admin.names[c]]
def predict(s):
    order = np.argsort(prf.prf64(s, "names", "pool", np.arange(len(NAME_POOL), dtype=np.uint64)))
    return [NAME_POOL[i] for i in order[:sum(counts)]]
def match(s): 
    p = predict(s); return float(np.mean([a == b for a, b in zip(p, true_names)]))
wrong = [match(os.urandom(16)) for _ in range(1000)]
out = {"true_seed_match": match(seed), "wrong_mean": float(np.mean(wrong)), "wrong_max": float(np.max(wrong)),
       "wrong_frac_all_match": float(np.mean([w == 1.0 for w in wrong])), "n_share_cols": sum(counts)}
print(out)
pd.DataFrame([out]).to_csv("results/e11_name_verifier.csv", index=False)
