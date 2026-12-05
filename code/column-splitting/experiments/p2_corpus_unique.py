# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 follow-up: among high-cardinality columns of the UCI corpus (distinct >= 0.5 n), how many look random (value-rank lag-1
autocorrelation |rho| < 0.05)? A wide (non-chunked) share column would look like such a column."""
import warnings, numpy as np, pandas as pd
from scipy.stats import rankdata
import time
from ucimlrepo import fetch_ucirepo as _f
def fetch_ucirepo(id):
    for k in range(5):
        try: return _f(id=id)
        except Exception: time.sleep(3 * (k + 1))
    raise RuntimeError(id)
warnings.filterwarnings("ignore")
F = pd.read_csv("results/p2_corpus_features.csv"); F = F[F.distinct >= 0.5 * F.n]
rows = []
for i, g in F.groupby("uci_id"):
    r = fetch_ucirepo(id=int(i)); X = r.data.original if r.data.original is not None else pd.concat([r.data.features, r.data.targets], axis=1); X = X.iloc[:100000]
    for col in g.column:
        c = [k for k in X.columns if str(k) == col][0]; col_s = X[c]; v = rankdata(col_s.astype(str).to_numpy()) if not pd.api.types.is_numeric_dtype(col_s) else rankdata(col_s.fillna(col_s.median()).to_numpy())
        a = v - v.mean(); rho = float((a[:-1] * a[1:]).sum() / (a * a).sum())
        rows.append(dict(dataset=r.metadata.name, column=col, dtype=str(X[c].dtype), distinct_frac=round(g[g.column == col].distinct.iloc[0] / g.n.iloc[0], 3), value_rank_lag1=round(rho, 3)))
D = pd.DataFrame(rows); D.to_csv("results/p2_corpus_unique.csv", index=False)
print(len(D), "high-cardinality columns;", int((D.value_rank_lag1.abs() < 0.05).sum()), "with |rho| < 0.05")
print(D[D.value_rank_lag1.abs() < 0.05].to_string(index=False))
print(D.value_rank_lag1.abs().describe().round(3))
