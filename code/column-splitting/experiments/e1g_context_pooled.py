# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1g: do context-keyed Customer ID share columns differ from context covers? 40 repetitions (fresh seed and
covers each), cheap per-column features on the 3 shares and 9 context covers only; two-sided Mann-Whitney per
feature (pooled over repetitions) with Bonferroni over the 6 features, plus the pooled AUC of each feature."""
import numpy as np, pandas as pd, zlib
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation
df = pd.read_pickle("data/retail_clean.pkl"); n = len(df); SENS = ["Quantity", "Price", "Customer ID"]
def codes(x): return pd.factorize(pd.Series(x))[0].astype(np.int64)
def feat(x):
    c = codes(x); cnt = np.bincount(c); p = cnt / cnt.sum(); d = len(cnt)
    a = c - c.mean(); ecdf = np.cumsum(np.bincount(c) / n)
    return dict(entropy=float(-(p * np.log(p)).sum() / np.log(d)), distinct=d,
                ks=float(np.max(np.abs(ecdf - np.arange(1, len(ecdf) + 1) / len(ecdf)))),
                lag1=float((a[:-1] * a[1:]).sum() / (a * a).sum()), zlib=len(zlib.compress(c.astype(np.uint16).tobytes(), 6)) / (2 * n),
                runs=float((x[1:] != x[:-1]).mean()))
rows = []
for r in range(40):
    st, ad = split_relation(df, {c: "spread3" for c in SENS}, f"seed-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"})
    inv = codes(st["Invoice"].to_numpy()); rng = np.random.default_rng(31000 + r)
    for s in ad.names["Customer ID"]: rows.append(dict(rep=r, cls="share", **feat(st[s].to_numpy())))
    for j in range(9): rows.append(dict(rep=r, cls="cover", **feat(rng.integers(0, 2048, size=inv.max() + 1)[inv])))
D = pd.DataFrame(rows); D.to_csv("results/e1g_context_pooled_raw.csv", index=False)
out = []
for f in ["entropy", "ks", "lag1", "zlib", "runs"]:
    a = D[D.cls == "share"][f]; b = D[D.cls == "cover"][f]; p = mannwhitneyu(a, b).pvalue
    out.append(dict(feature=f, mean_share=round(a.mean(), 6), mean_cover=round(b.mean(), 6), p_raw=round(p, 4), p_bonferroni=round(min(1, p * 5), 4), AUC=round(roc_auc_score(D.cls == "share", D[f]), 3)))
O = pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv("results/e1g_context_pooled.csv", index=False)
