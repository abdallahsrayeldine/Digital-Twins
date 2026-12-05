# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""D6 follow-up: fresh admin seed AND fresh covers per repetition, so the share set is not fixed.
Per rep: 9 share columns (spread over 3 columns for 3 attributes) + K cover columns.
Detector: rank all stored columns by normalised entropy (distinct count as tie-break).
Reports precision@9 vs chance, and AUC shares vs covers (0.5 = indistinguishable)."""
import numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu
from skas.relation import split_relation
df = pd.read_pickle("data/retail_clean.pkl"); n = len(df)
SENS = ["Quantity", "Price", "Customer ID"]
def stat(x):
    c = np.bincount(x.astype(np.int64)); c = c[c > 0]; p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(c))), len(c)
S, C = [], []   # entropies of share and cover columns, pooled over reps
rows = []; R = 12; t0 = time.time()
per_rep = []
for r in range(R):
    st, ad = split_relation(df, {c: "spread3" for c in SENS}, f"seed-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33)
    sh = [stat(st[x].to_numpy()) for c in SENS for x in ad.names[c]]
    rng = np.random.default_rng(777 + r)
    cv = [stat(rng.integers(0, 2048, size=n)) for _ in range(36)]
    per_rep.append((sh, cv)); S += [e for e, _ in sh]; C += [e for e, _ in cv]
    print(r, round(time.time() - t0), flush=True)
print("pooled Mann-Whitney shares vs covers: p =", mannwhitneyu(S, C).pvalue, " mean share", np.mean(S), " mean cover", np.mean(C))
for K in (9, 18, 36):
    prec, auc = [], []
    for sh, cv in per_rep:
        cvk = cv[:K]; sc = np.array([e for e, _ in sh] + [e for e, _ in cvk]); lab = np.array([1] * 9 + [0] * K)
        prec.append(lab[np.argsort(-sc)[:9]].mean()); auc.append(roc_auc_score(lab, sc))
    rows.append({"K": K, "precision_at_9": round(np.mean(prec), 3), "chance": round(9 / (9 + K), 3), "AUC_shares_vs_covers": round(np.mean(auc), 3)})
    print(rows[-1])
pd.DataFrame(rows).to_csv("results/d6_cover_independent.csv", index=False)
