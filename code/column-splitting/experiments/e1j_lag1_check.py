# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1j: is the E1h lag-1 signal (row shares vs row covers, AUC 0.572, above the permutation null) real? Direct test on the stored share VALUES:
signed lag-1 autocorrelation z-scores (iid null: z ~ N(0,1)) and serial chi-square on adjacent pairs, shares vs numpy-uniform covers of the same width."""
import sys, numpy as np, pandas as pd
from scipy import stats
from skas.relation import split_relation
from experiments.common import COND2, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); n = len(df); R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
def z_lag1(x):
    a = x.astype(np.float64); a -= a.mean(); return float((a[:-1] * a[1:]).sum() / (a * a).sum() * np.sqrt(len(a)))
def pair_chi(x, k=32):
    b = (x * k // 2048).astype(int); t = np.bincount(b[:-1] * k + b[1:], minlength=k * k); e = (len(b) - 1) / (k * k); return float(((t - e) ** 2 / e).sum()), k * k - 1
rows = []
for r in range(R):
    st, ad = split_relation(df, {"Quantity": "spread3", "Price": "spread3"}, f"seed-e1j-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
    g = np.random.default_rng(80000 + r)
    for c in ad.names["Quantity"] + ad.names["Price"]:
        x = st[c].to_numpy().astype(np.int64); chi, dfree = pair_chi(x); rows.append(dict(rep=r, kind="share", col=c, z=z_lag1(x), chi=chi, dfree=dfree))
    for j in range(6):
        x = g.integers(0, 2048, size=n); chi, dfree = pair_chi(x); rows.append(dict(rep=r, kind="cover", col=f"cov{j}", z=z_lag1(x), chi=chi, dfree=dfree))
    print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv("results/e1j_lag1_check.csv", index=False)
for k, g in D.groupby("kind"):
    print(k, "n cols", len(g), "mean z", round(g.z.mean(), 3), "sd z", round(g.z.std(), 3), "mean |z|", round(g.z.abs().mean(), 3), "share |z|>2.58", round((g.z.abs() > 2.58).mean(), 3),
          "mean chi/df", round((g.chi / g.dfree).mean(), 4), "KS p of z vs N(0,1)", round(stats.kstest(g.z, "norm").pvalue, 4))
