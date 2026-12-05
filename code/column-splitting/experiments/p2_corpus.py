# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 2, step 2: how common are 'share-like' columns in real tables? Features per column as in E1e (entropy normalised,
distinct, KS of the frequency ecdf from uniform, |lag-1| autocorrelation of first-appearance codes, zlib ratio), on the first
100,000 rows in stored order. Share-like = 100 <= distinct <= 5000, entropy >= 0.98, KS <= 0.005, lag1 <= 0.02 (the range of the
9 share and 18 cover columns in E1e is entropy 1.000, KS 0.001-0.002, lag1 0.000-0.004)."""
import sys, zlib, warnings, numpy as np, pandas as pd
from ucimlrepo import fetch_ucirepo
warnings.filterwarnings("ignore")
IDS = [2, 222, 350, 275, 296, 31, 357, 360, 468, 352, 229, 117, 381, 235, 320, 45, 20, 9, 78, 80, 94, 144, 159, 183, 186, 265, 277, 300, 327, 332, 338, 367, 372, 411, 445, 464, 477, 492, 519, 544, 563, 572, 601, 697, 849, 891]
def feat(x):
    c = pd.factorize(pd.Series(x), use_na_sentinel=False)[0].astype(np.int64); n = len(c); cnt = np.bincount(c); cnt = cnt[cnt > 0]; d = len(cnt); p = cnt / n
    ent = float(-(p * np.log(p)).sum() / np.log(d)) if d > 1 else 0.0
    ecdf = np.cumsum(np.bincount(c) / n); ks = float(np.max(np.abs(ecdf - np.arange(1, len(ecdf) + 1) / len(ecdf))))
    a = c - c.mean(); lag1 = abs(float((a[:-1] * a[1:]).sum() / max((a * a).sum(), 1e-12)))
    z = len(zlib.compress(c.astype(np.uint32).tobytes(), 6)) / (n * 4)
    return dict(n=n, distinct=d, entropy=ent, ks_uniform=ks, lag1=lag1, zlib=z)
rows = []; ok = []
for i in IDS:
    try:
        r = fetch_ucirepo(id=i); X = r.data.original if r.data.original is not None else pd.concat([r.data.features, r.data.targets], axis=1)
        X = X.iloc[:100000]
        if len(X) < 1000: continue
        ok.append((i, r.metadata.name, len(X), X.shape[1]))
        for col in X.columns:
            rows.append(dict(dataset=r.metadata.name, uci_id=i, column=str(col), dtype=str(X[col].dtype), **feat(X[col].to_numpy())))
    except Exception as e:
        print("skip", i, type(e).__name__, str(e)[:60], flush=True)
D = pd.DataFrame(rows); D.to_csv("results/p2_corpus_features.csv", index=False)
D["share_like"] = (D.distinct.between(100, 5000)) & (D.entropy >= 0.98) & (D.ks_uniform <= 0.005) & (D.lag1 <= 0.02)
print(len(ok), "datasets,", len(D), "columns;", int(D.share_like.sum()), "share-like columns")
print(D[D.share_like][["dataset", "column", "dtype", "n", "distinct", "entropy", "ks_uniform", "lag1"]].to_string(index=False))
# nearest misses: relax each criterion
for name, m in [("entropy>=0.95", D.entropy >= 0.95), ("ks<=0.02", D.ks_uniform <= 0.02), ("lag1<=0.05", D.lag1 <= 0.05), ("distinct 100-5000", D.distinct.between(100, 5000))]:
    print(name, int(m.sum()))
