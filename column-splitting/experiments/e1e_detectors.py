# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1/E2 (first version): stronger column detectors against shares and covers.
Per repetition: fresh admin seed + fresh covers. Stored relation = 9 share columns (spread over
3 columns for Quantity, Price, Customer ID) + K cover columns + the ordinary columns.
Features per column: normalised entropy, distinct count, KS distance from uniform, lag-1
autocorrelation, zlib ratio, within-invoice constancy, max normalised mutual information with any
other column (50k-row sample).  Detectors: (1) each feature alone, (2) logistic regression and
gradient boosting trained on the other repetitions (leave-one-repetition-out).
Metric: AUC shares vs covers (0.5 = indistinguishable) and shares vs ordinary columns."""
import numpy as np, pandas as pd, zlib, time, warnings
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from skas.relation import split_relation
warnings.filterwarnings("ignore")
df = pd.read_pickle("data/retail_clean.pkl"); n = len(df)
SENS = ["Quantity", "Price", "Customer ID"]; K = 18; R = 12
FEATS = ["entropy", "distinct", "ks_uniform", "lag1", "zlib", "inv_const", "max_nmi"]

def codes(x):
    return pd.factorize(pd.Series(x))[0].astype(np.int64)

def features(cols, inv_codes, rng):
    names = list(cols); C = {k: codes(v) for k, v in cols.items()}
    m = 50000; idx = np.sort(rng.choice(n, m, replace=False)); P = 200000
    out = {}
    for k in names:
        c = C[k]; cnt = np.bincount(c); cnt = cnt[cnt > 0]; p = cnt / cnt.sum(); d = len(cnt)
        ent = float(-(p * np.log(p)).sum() / np.log(d)) if d > 1 else 0.0
        srt = np.sort(cnt) ; cdf = np.cumsum(np.sort(c)) # placeholder not used
        # KS distance of the value-frequency distribution from uniform over its own support
        ecdf = np.cumsum(np.bincount(c) / n); ks = float(np.max(np.abs(ecdf - np.arange(1, len(ecdf) + 1) / len(ecdf))))
        a = c - c.mean(); lag1 = float((a[:-1] * a[1:]).sum() / max((a * a).sum(), 1e-12))
        z = len(zlib.compress(c.astype(np.uint16 if d < 65536 else np.uint32).tobytes(), 6)) / (c.size * (2 if d < 65536 else 4))
        g = inv_codes[:P]; pair = g * (c[:P].max() + 1) + c[:P]
        const = float(len(np.unique(g)) / len(np.unique(pair)))
        out[k] = dict(entropy=ent, distinct=np.log(d), ks_uniform=ks, lag1=abs(lag1), zlib=z, inv_const=const)
    for k in names:
        out[k]["max_nmi"] = max(nmi(C[k][idx], C[j][idx]) for j in names if j != k)
    return out

reps = []; t0 = time.time()
for r in range(R):
    st, ad = split_relation(df, {c: "spread3" for c in SENS}, f"seed-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33)
    shares = [x for c in SENS for x in ad.names[c]]
    rng = np.random.default_rng(5000 + r)
    d = st["InvoiceDate"]
    cols = {k: st[k].to_numpy() for k in ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]}
    cols.update(hour=d.dt.hour.to_numpy(), weekday=d.dt.weekday.to_numpy(), month=d.dt.month.to_numpy())
    for s in shares: cols[s] = st[s].to_numpy()
    for j in range(K): cols[f"cover{j}"] = rng.integers(0, 2048, size=n)
    inv = codes(st["Invoice"].to_numpy())
    f = features(cols, inv, rng)
    rows = [dict(rep=r, col=k, kind=("share" if k in shares else "cover" if k.startswith("cover") else "ordinary"), **v) for k, v in f.items()]
    reps.append(pd.DataFrame(rows)); print(r, round(time.time() - t0), flush=True)
D = pd.concat(reps); D.to_csv("results/e1e_column_features.csv", index=False)

res = []
sc = D[D.kind != "ordinary"]
for f in FEATS:
    # orient each feature by whichever direction separates better on the pooled data (optimistic for attacker)
    a = roc_auc_score(sc.kind == "share", sc[f]); res.append(dict(detector=f"single: {f}", AUC_shares_vs_covers=round(max(a, 1 - a), 3)))
for name, mk in [("logistic regression", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                 ("gradient boosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0))]:
    aucs, aucs_ord = [], []
    for r in range(R):
        tr, te = sc[sc.rep != r], sc[sc.rep == r]
        m = mk().fit(tr[FEATS], tr.kind == "share"); p = m.predict_proba(te[FEATS])[:, 1]
        aucs.append(roc_auc_score(te.kind == "share", p))
        allte = D[(D.rep == r) & (D.kind != "cover")]
        aucs_ord.append(roc_auc_score(allte.kind == "share", m.predict_proba(allte[FEATS])[:, 1]))
    res.append(dict(detector=f"{name} (leave-one-repetition-out)", AUC_shares_vs_covers=round(float(np.mean(aucs)), 3), AUC_shares_vs_ordinary=round(float(np.mean(aucs_ord)), 3), sd=round(float(np.std(aucs)), 3)))
R_ = pd.DataFrame(res); print(R_.to_string(index=False)); R_.to_csv("results/e1e_detectors.csv", index=False)
print(D.groupby("kind")[FEATS].mean().round(4).to_string())
