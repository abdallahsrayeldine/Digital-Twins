# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1f: stealth with a context-keyed Customer ID. Share columns of Customer ID are constant within an invoice;
config A adds only row-level covers, config B adds the same number of covers of which half are also constant within
an invoice (context covers). Same seven features and detectors as E1e. Original docstring follows.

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
SENS = ["Quantity", "Price", "Customer ID"]; R = 8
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
    st, ad = split_relation(df, {c: "spread3" for c in SENS}, f"seed-{r}".encode(), rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"})
    shares = [x for c in SENS for x in ad.names[c]]
    d = st["InvoiceDate"]; inv = codes(st["Invoice"].to_numpy()); ninv = inv.max() + 1
    base = {k: st[k].to_numpy() for k in ["Invoice", "StockCode", "Description", "InvoiceDate", "Country"]}
    base.update(hour=d.dt.hour.to_numpy(), weekday=d.dt.weekday.to_numpy(), month=d.dt.month.to_numpy())
    for s_ in shares: base[s_] = st[s_].to_numpy()
    for cfg, (kr, kc) in {"A: 18 row covers": (18, 0), "B: 9 row + 9 context covers": (9, 9)}.items():
        rng = np.random.default_rng(9000 + r)
        cols = dict(base)
        for j in range(kr): cols[f"cover_row{j}"] = rng.integers(0, 2048, size=n)
        for j in range(kc): cols[f"cover_ctx{j}"] = rng.integers(0, 2048, size=ninv)[inv]
        f = features(cols, inv, rng)
        reps.append(pd.DataFrame([dict(rep=r, cfg=cfg, col=k, kind=("share_ctx" if k in ad.names["Customer ID"] else "share_row" if k in shares else "cover" if k.startswith("cover") else "ordinary"), **v) for k, v in f.items()]))
    print(r, round(time.time() - t0), flush=True)
D = pd.concat(reps); D.to_csv("results/e1f_context_features.csv", index=False)
res = []
for cfg in D.cfg.unique():
    X = D[(D.cfg == cfg) & D.kind.isin(["share_ctx", "share_row", "cover"])].copy(); X["is_share"] = X.kind != "cover"
    for name, mk in [("logistic regression", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))), ("gradient boosting", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0))]:
        a_all, a_ctx = [], []
        for r in range(R):
            tr, te = X[X.rep != r], X[X.rep == r]
            m = mk().fit(tr[FEATS], tr.is_share); p = m.predict_proba(te[FEATS])[:, 1]
            a_all.append(roc_auc_score(te.is_share, p))
            t2 = te[te.kind != "share_row"]; a_ctx.append(roc_auc_score(t2.kind == "share_ctx", p[(te.kind != "share_row").to_numpy()]))
        res.append(dict(config=cfg, detector=name, AUC_all_shares_vs_covers=round(float(np.mean(a_all)), 3), AUC_customer_id_shares_vs_covers=round(float(np.mean(a_ctx)), 3)))
    # simplest cue: constant within invoice and uniform
    cue = X[(X.inv_const > 0.9)]; pc = []
    for r in range(R):
        c = cue[cue.rep == r]; pc.append((c.kind == "share_ctx").mean() if len(c) else np.nan)
    res.append(dict(config=cfg, detector="columns constant within an invoice: fraction that are Customer ID shares (chance = 3/count)", AUC_all_shares_vs_covers=round(float(np.nanmean(pc)), 3), AUC_customer_id_shares_vs_covers=round(float(3 / cue.groupby("rep").size().mean()), 3)))
R_ = pd.DataFrame(res); print(R_.to_string(index=False)); R_.to_csv("results/e1f_context_stealth.csv", index=False)
