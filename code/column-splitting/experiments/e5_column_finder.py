# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E5: Column Finder attack (in the style of Naveed et al. 2015, with a stronger signature).
The attacker holds auxiliary data: true columns for a DIFFERENT random half of the customers.
The target is the other half, stored (a) in plain, or (b) with SKAS: sensitive attributes
(Quantity, Price, Customer ID) spread over 3 columns each, plus K uniform cover columns.
Attacker: for each auxiliary column, compute the signature (log distinct count + top-100 sorted
relative frequencies) and take the nearest stored column (L1 distance).
Reported per configuration: top-1 hit rate for ordinary attributes (sanity check that the attacker
works), top-1 hit rate for sensitive attributes (hit = the chosen column is one of that attribute's
shares), and the 'isolated-group' hit rate when the attacker only chooses among shares+covers
(chance = 3/(9+K)). 12 repetitions: fresh customer split, fresh seed, fresh covers."""
import numpy as np, pandas as pd
from skas.relation import split_relation
df = pd.read_pickle("data/retail_clean.pkl")
SENS = ["Quantity", "Price", "Customer ID"]; ORD = ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]
R = 12; T = 100

def sig(x):
    c = np.sort(pd.Series(x).value_counts().to_numpy())[::-1]; f = np.zeros(T); k = min(T, len(c)); f[:k] = c[:k] / c.sum()
    return np.log(len(c)), f
def dist(a, b): return abs(a[0] - b[0]) + np.abs(a[1] - b[1]).sum()

rows = []
for r in range(R):
    rng = np.random.default_rng(r); cust = df["Customer ID"].unique(); rng.shuffle(cust)
    A = df[df["Customer ID"].isin(cust[: len(cust) // 2])].reset_index(drop=True); B = df[~df["Customer ID"].isin(cust[: len(cust) // 2])].reset_index(drop=True)
    aux = {c: sig(A[c].to_numpy()) for c in SENS + ORD}
    for K in ("plain", 0, 9, 18, 36):
        if K == "plain":
            stored = {c: B[c].to_numpy() for c in SENS + ORD}; owner = {c: c for c in stored}
        else:
            st, ad = split_relation(B, {c: "spread3" for c in SENS}, f"seed-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33)
            stored = {c: st[c].to_numpy() for c in ORD}; owner = {c: c for c in ORD}
            for c in SENS:
                for s in ad.names[c]: stored[s] = st[s].to_numpy(); owner[s] = c
            for j in range(K): stored[f"cover{j}"] = rng.integers(0, 2048, size=len(B)); owner[f"cover{j}"] = "cover"
        S = {k: sig(v) for k, v in stored.items()}
        for a in SENS + ORD:
            d = {k: dist(aux[a], v) for k, v in S.items()}
            best = min(d, key=d.get); hit = owner[best] == a
            grp = {k: v for k, v in d.items() if owner[k] in SENS or owner[k] == "cover"} if K != "plain" else None
            ghit = (owner[min(grp, key=grp.get)] == a) if (grp and a in SENS) else None
            rows.append(dict(rep=r, config=("plain" if K == "plain" else f"SKAS K={K}"), attr=a, kind="sensitive" if a in SENS else "ordinary", hit=hit, group_hit=ghit))
D = pd.DataFrame(rows); D.to_csv("results/e5_column_finder_raw.csv", index=False)
out = D.groupby(["config", "kind"]).agg(top1_hit=("hit", "mean")).round(3).reset_index()
g = D[D.kind == "sensitive"].groupby("config").agg(isolated_group_hit=("group_hit", lambda s: s.dropna().astype(float).mean())).round(3).reset_index()
out = out.merge(g, on="config", how="left")
out["chance_in_group"] = out.config.map(lambda c: None if c == "plain" else round(3 / (9 + int(c.split("=")[1])), 3))
print(out.to_string(index=False)); out.to_csv("results/e5_column_finder.csv", index=False)
print(D[D.config == "plain"].groupby("attr").hit.mean().round(2).to_string())
