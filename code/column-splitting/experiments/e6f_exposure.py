# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E6f: privacy cost of the conditional encoder. Share of rows whose wrong-seed decode equals the true value (the value is
exposed without the seed because it is functionally determined by plaintext columns, or by chance), per column and config.
Oracle table (the table leaked) and attacker table (fitted on the other half of the customers). 5 repetitions x 3 wrong seeds."""
import numpy as np, pandas as pd, os
from skas.relation import split_relation, reconstruct_relation
from experiments.common import COND, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); SENS = ["Quantity", "Price", "Customer ID"]; SC = {"Price": 1000}
CONF = {"rank (unconditional)": dict(dte_kind="rank"), "cond ms30 md2": dict(dte_kind="rank", conditions=COND, min_support=30, min_distinct=2),
        "cond ms30 md1": dict(dte_kind="rank", conditions=COND, min_support=30, min_distinct=1), "cond ms5 md1": dict(dte_kind="rank", conditions=COND, min_support=5, min_distinct=1)}
rows = []
for r in range(5):
    g = np.random.default_rng(100 + r); cust = df["Customer ID"].unique(); g.shuffle(cust); h = set(cust[: len(cust) // 2])
    A = df[df["Customer ID"].isin(h)].reset_index(drop=True); B = df[~df["Customer ID"].isin(h)].reset_index(drop=True)
    for name, k in CONF.items():
        seed = f"t{r}".encode(); sch = {c: "spread3" for c in SENS}
        st, ad = split_relation(B, sch, seed, rng_seed=r, scale=SC, bits=33, context={"Customer ID": "Invoice"}, **k)
        adA = split_relation(A, sch, b"att", rng_seed=999, scale=SC, bits=33, context={"Customer ID": "Invoice"}, **k)[1] if "conditions" in k else None
        for w in range(3):
            ws = f"w{r}-{w}".encode(); o = reconstruct_relation(st, ad, ws)
            res = dict(config=name, rep=r, decoder="oracle", **{c: float(np.isclose(o[c].to_numpy(), B[c].to_numpy()).mean()) for c in SENS}); rows.append(res)
            if adA is not None:
                a = reconstruct_relation(st, type(ad)(**{**ad.__dict__, "dte": adA.dte}), ws)
                rows.append(dict(config=name, rep=r, decoder="attacker", **{c: float(np.isclose(a[c].to_numpy(), B[c].to_numpy()).mean()) for c in SENS}))
D = pd.DataFrame(rows); O = D.groupby(["config", "decoder"])[SENS].mean().round(4); print(O); O.to_csv("results/e6f_exposure.csv")
