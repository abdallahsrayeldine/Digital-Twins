# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""D6: do cover columns restore a chance baseline for the entropy / distinct-count attacker?

Setup: spread_3cols relation (9 share columns of 11-bit chunks, 2048 values each) plus K cover
columns, each uniform over 2048 values (same profile as a share chunk) and unrelated to the
data. The attacker ranks every column of the stored relation by normalised entropy (and by
closeness of the distinct count to 2048), highest first; ties are broken by the exact scores.
Reported per K, averaged over R independent draws of the cover columns:
  precision@9 = fraction of the 9 top-ranked columns that are share columns;
  chance      = 9 / (9 + K + number of natural columns that look just as uniform);
  AUC_vs_all  = AUC of share columns against all other columns.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation

df = pd.read_pickle("data/retail_clean.pkl")
SENS = ["Quantity", "Price", "Customer ID"]
n = len(df)
st, ad = split_relation(df, {c: "spread3" for c in SENS}, b"admin-seed-D6", scale={"Price": 1000}, bits=33)
shares = [x for c in SENS for x in ad.names[c]]


def stat(x):
    vc = pd.Series(x).value_counts(); p = vc.to_numpy() / vc.sum(); d = len(vc)
    return d, float(-(p * np.log(p)).sum() / np.log(d))


nat = {k: st[k] for k in ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]}
d = st["InvoiceDate"]; nat.update(hour=d.dt.hour, weekday=d.dt.weekday, month=d.dt.month, line_no=st.groupby("Invoice").cumcount())
base = {k: stat(v.to_numpy()) for k, v in nat.items()}
base.update({s: stat(st[s].to_numpy()) for s in shares})
print({k: (v[0], round(v[1], 4)) for k, v in base.items() if k in nat or k in shares[:2]})
rows = []
R = 20
for K in (0, 3, 9, 18, 36):
    prec, auc, aucc = [], [], []
    for r in range(R):
        rng = np.random.default_rng(1000 * K + r)
        feats = dict(base)
        for j in range(K):
            feats[f"cover{j}"] = stat(rng.integers(0, 2048, size=n))
        names = list(feats)
        lab = np.array([k in shares for k in names])
        ent = np.array([feats[k][1] for k in names])
        dist = -np.abs(np.log(np.array([feats[k][0] for k in names]) / 2048))   # closer to 2048 = more suspicious
        score = ent + 1e-3 * dist                                              # entropy first, distinct count second
        top = np.argsort(-score)[:9]
        prec.append(lab[top].mean())
        auc.append(roc_auc_score(lab, score))
        if K:
            cov = np.array([k.startswith("cover") for k in names]); m = lab | cov
            aucc.append(roc_auc_score(lab[m], score[m]))
    uniform_like = sum(1 for k, v in base.items() if k in nat and v[1] > 0.995)
    rows.append({"K_cover_columns": K, "precision_at_9": round(float(np.mean(prec)), 3),
                 "chance_precision": round(9 / (9 + K + uniform_like), 3),
                 "AUC_shares_vs_all_others": round(float(np.mean(auc)), 3),
                 "AUC_shares_vs_covers_only": round(float(np.mean(aucc)), 3) if K else None})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/d6_cover_columns.csv", index=False)
