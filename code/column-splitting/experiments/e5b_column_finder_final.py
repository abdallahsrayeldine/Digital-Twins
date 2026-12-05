# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E5b: Column Finder (Naveed-style signature attack) on the FINAL design: c4 conditional encoder, context key for Customer ID,
random value order (D18), shares of Quantity/Price/Customer ID plus K covers, of which a third are invoice-constant (context covers, D7).
Attacker holds the true columns of a different half of the customers and picks, per sensitive attribute, the nearest stored column
(L1 on log distinct count + top-100 sorted frequencies). Reported: group hit (attacker chooses among shares+covers only, chance = 3/(9+K))
and top-1 over ALL stored columns. R repetitions, fresh customer split, fresh seed, fresh covers (seed base 5000+r). Replaces E5 (older design)."""
import sys, numpy as np, pandas as pd
from skas.relation import split_relation
from experiments.common import COND2, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")).reset_index(drop=True)
SENS = ["Quantity", "Price", "Customer ID"]; ORD = ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 20; T = 100
def sig(x):
    c = np.sort(pd.Series(x).value_counts().to_numpy())[::-1]; f = np.zeros(T); k = min(T, len(c)); f[:k] = c[:k] / c.sum()
    return np.log(len(c)), f
def dist(a, b): return abs(a[0] - b[0]) + np.abs(a[1] - b[1]).sum()
rows = []
for r in range(R):
    rng = np.random.default_rng(5000 + r); cust = df["Customer ID"].unique(); rng.shuffle(cust); h = set(cust[: len(cust) // 2])
    A = df[df["Customer ID"].isin(h)].reset_index(drop=True); B = df[~df["Customer ID"].isin(h)].reset_index(drop=True)
    aux = {c: sig(A[c].to_numpy()) for c in SENS + ORD}
    st, ad = split_relation(B, {c: "spread3" for c in SENS}, f"e5b-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"},
                            dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1, value_order="random")
    inv = pd.factorize(B.Invoice)[0]
    for K in (0, 9, 18, 36):
        stored = {c: st[c].to_numpy() for c in ORD}; owner = {c: c for c in ORD}
        for c in SENS:
            for s in ad.names[c]: stored[s] = st[s].to_numpy(); owner[s] = c
        nctx = K // 3
        for j in range(K):
            stored[f"cover{j}"] = (rng.integers(0, 2048, size=inv.max() + 1)[inv] if j < nctx else rng.integers(0, 2048, size=len(B))); owner[f"cover{j}"] = "cover"
        S = {k: sig(v) for k, v in stored.items()}
        for a in SENS:
            d = {k: dist(aux[a], v) for k, v in S.items()}; best = min(d, key=d.get)
            grp = {k: v for k, v in d.items() if owner[k] in SENS or owner[k] == "cover"}
            rows.append(dict(rep=r, K=K, attr=a, hit_all=owner[best] == a, group_hit=owner[min(grp, key=grp.get)] == a, chance_group=3 / (9 + K)))
    print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv("results/e5b_column_finder_final_raw.csv", index=False)
out = D.groupby("K").agg(group_hit=("group_hit", "mean"), hit_all=("hit_all", "mean"), chance=("chance_group", "mean"), n=("rep", "size")).round(3).reset_index()
print(out.to_string(index=False)); out.to_csv("results/e5b_column_finder_final.csv", index=False)
print(D.groupby(["K", "attr"]).group_hit.mean().round(2).to_string())
