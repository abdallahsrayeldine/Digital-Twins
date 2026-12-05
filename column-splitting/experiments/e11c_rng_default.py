# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E11c: after the fix (rng_seed=None -> OS entropy), the enumeration attack of E11b recovers nothing."""
import numpy as np, pandas as pd
from skas.relation import split_relation, NAME_POOL
r = np.random.default_rng(1); N = 3000
df = pd.DataFrame({"Quantity": r.integers(1, 50, N), "Price": r.integers(100, 9000, N), "CustomerID": r.integers(1, 300, N)})
schema = {c: "spread3" for c in df}; res = []
for t in range(5):
    st, ad = split_relation(df, schema, b"sigma", dte_kind="rank"); names = [n for c in schema for n in ad.names[c]]
    hits = [c for c in range(1 << 16) if [NAME_POOL[i] for i in np.random.default_rng([c, 0x4E414D45]).permutation(24)[:len(names)]] == names]
    res.append(dict(trial=t, n_match=len(hits)))
print(res); pd.DataFrame(res).to_csv("results/e11c_rng_default.csv", index=False)
