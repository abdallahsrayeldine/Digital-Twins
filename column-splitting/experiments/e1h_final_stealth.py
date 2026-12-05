# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1h: within-group stealth on the FINAL design (c4 encoder, stored row_id, context-keyed Customer ID with context covers,
eq-family StockId, sum-family Amount). Per repetition: fresh admin seed, fresh covers, fresh split rng.
Stored relation = ordinary columns (+ row_id) + spread shares of Quantity, Price, Customer ID (9 columns, 3 of them context-keyed)
+ eq shares of StockId (tag, r, c2) + sum shares of Amount (2 columns) + K row covers (11-bit uniform) + 3 context covers
(11-bit, constant within an invoice) + 2 wide covers (33-bit) + 2 wide covers (64-bit).
Features per column as in E1e (entropy, distinct, KS from uniform, lag-1, zlib, within-invoice constancy, max NMI on a 30k sample).
Tasks: T1 row shares vs row covers; T2 context shares vs context covers; T3 wide shares (eq r/c2, sum) vs wide covers of their width;
T4 eq tag column vs ordinary columns (the equality family leaks frequencies by design: Column Finder hit rate for StockId).
Detectors: single features (oriented in the attacker's favour), logistic regression and gradient boosting with leave-one-repetition-out,
with a label-permutation null that runs the whole CV pipeline on permuted labels (CV on a no-signal task is biased below 0.5)."""
import sys, os, zlib, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from skas.relation import split_relation
from experiments.common import COND2, add_derived
warnings.filterwarnings("ignore")
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); n = len(df)
df["Amount"] = np.round(df.Quantity * df.Price * 1000).astype("int64"); df["StockId"] = pd.factorize(df.StockCode)[0].astype("int64")
SPREAD = ["Quantity", "Price", "Customer ID"]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 40; K = int(sys.argv[2]) if len(sys.argv) > 2 else 18
FEATS = ["entropy", "distinct", "ks_uniform", "lag1", "zlib", "inv_const", "max_nmi"]
def codes(x): return pd.factorize(pd.Series(x))[0].astype(np.int64)
def features(cols, inv_codes, rng):
    names = list(cols); C = {k: codes(v) for k, v in cols.items()}; idx = np.sort(rng.choice(n, 30000, replace=False)); P = 200000; out = {}
    for k in names:
        c = C[k]; cnt = np.bincount(c); cnt = cnt[cnt > 0]; p = cnt / cnt.sum(); d = len(cnt)
        ent = float(-(p * np.log(p)).sum() / np.log(d)) if d > 1 else 0.0
        ecdf = np.cumsum(np.bincount(c) / n); ks = float(np.max(np.abs(ecdf - np.arange(1, len(ecdf) + 1) / len(ecdf))))
        a = c - c.mean(); lag1 = float((a[:-1] * a[1:]).sum() / max((a * a).sum(), 1e-12))
        z = len(zlib.compress(c.astype(np.uint16 if d < 65536 else np.uint32).tobytes(), 6)) / (c.size * (2 if d < 65536 else 4))
        g = inv_codes[:P]; pair = g * (c[:P].max() + 1) + c[:P]
        out[k] = dict(entropy=ent, distinct=np.log(d), ks_uniform=ks, lag1=abs(lag1), zlib=z, inv_const=float(len(np.unique(g)) / len(np.unique(pair))))
    for k in names: out[k]["max_nmi"] = max(nmi(C[k][idx], C[j][idx]) for j in names if j != k)
    return out
def sig(x, T=100):
    c = np.sort(pd.Series(x).value_counts().to_numpy())[::-1]; f = np.zeros(T); k = min(T, len(c)); f[:k] = c[:k] / c.sum(); return np.log(len(c)), f
rows = []; cf = []; t0 = time.time()
for r in range(R):
    seed = f"seed-final-{r}".encode(); g = np.random.default_rng(50000 + r)
    st, ad = split_relation(df, {**{c: "spread3" for c in SPREAD}, "StockId": "eq", "Amount": "sum"}, seed, rng_seed=r, scale={"Price": 1000}, bits=33,
                            context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
    st = st.drop(columns=["inv_size"]); d = st["InvoiceDate"]; inv = codes(st["Invoice"].to_numpy()); ninv = inv.max() + 1
    kind = {}; cols = {k: st[k].to_numpy() for k in ["Invoice", "StockCode", "Description", "InvoiceDate", "Country", "row_id"]}
    for k in cols: kind[k] = "ordinary"
    cols.update(hour=d.dt.hour.to_numpy(), weekday=d.dt.weekday.to_numpy(), month=d.dt.month.to_numpy()); kind.update(hour="ordinary", weekday="ordinary", month="ordinary")
    for c in SPREAD:
        for s_ in ad.names[c]: cols[s_] = st[s_].to_numpy(); kind[s_] = "share_ctx" if c == "Customer ID" else "share_row"
    eq = ad.names["StockId"]; kind_eq = {eq[0]: "tag", eq[1]: "share_wide33", eq[2]: "share_wide33"}
    for s_ in eq: cols[s_] = st[s_].to_numpy(); kind[s_] = kind_eq[s_]
    for s_ in ad.names["Amount"]: cols[s_] = st[s_].to_numpy(); kind[s_] = "share_wide64"
    for j in range(K): cols[f"cover_row{j}"] = g.integers(0, 2048, size=n); kind[f"cover_row{j}"] = "cover_row"
    for j in range(3): cols[f"cover_ctx{j}"] = g.integers(0, 2048, size=ninv)[inv]; kind[f"cover_ctx{j}"] = "cover_ctx"
    for j in range(2): cols[f"cover_w33_{j}"] = g.integers(0, 1 << 33, size=n); kind[f"cover_w33_{j}"] = "cover_wide33"
    for j in range(2): cols[f"cover_w64_{j}"] = g.integers(0, 1 << 62, size=n) * 2 + g.integers(0, 2, size=n); kind[f"cover_w64_{j}"] = "cover_wide64"
    f = features(cols, inv, g)
    rows.append(pd.DataFrame([dict(rep=r, col=k, kind=kind[k], **v) for k, v in f.items()]))
    # T4: Column Finder on the tag column (aux = other half of customers; here aux = a different random half of the invoices' customers)
    cust = df["Customer ID"].unique(); g.shuffle(cust); A = df[df["Customer ID"].isin(cust[: len(cust) // 2])]
    aux = {a: sig(A[a].to_numpy()) for a in ["StockId", "Quantity", "Price", "Country"]}; tagsig = sig(st[eq[0]].to_numpy())
    for a, s_ in aux.items():
        dist = lambda x, y: abs(x[0] - y[0]) + np.abs(x[1] - y[1]).sum()
        cand = {k: dist(s_, sig(v)) for k, v in cols.items() if kind[k] in ("tag", "ordinary") or k.startswith("cover_row")}
        best = min(cand, key=cand.get); cf.append(dict(rep=r, attr=a, best=best, hit_tag=(kind[best] == "tag"), tag_dist=dist(s_, tagsig)))
    print(r, round(time.time() - t0), flush=True)
D = pd.concat(rows); D.to_csv("results/e1h_features.csv", index=False); pd.DataFrame(cf).to_csv("results/e1h_columnfinder_raw.csv", index=False)
CF = pd.DataFrame(cf); print("Column Finder, tag column picked as the match of aux column:\n", CF.groupby("attr").hit_tag.mean().round(3).to_string())
MK = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)}
def cv_auc(X, y_col, mk):
    a = []
    for r in range(R):
        tr, te = X[X.rep != r], X[X.rep == r]
        if te[y_col].nunique() < 2: continue
        m = mk().fit(tr[FEATS], tr[y_col]); a.append(roc_auc_score(te[y_col], m.predict_proba(te[FEATS])[:, 1]))
    return float(np.mean(a))
rs = np.random.default_rng(1); res = []
TASKS = {"T1 row shares vs row covers": ("share_row", "cover_row"), "T2 context shares vs context covers": ("share_ctx", "cover_ctx"), "T3a eq wide shares vs 33-bit covers": ("share_wide33", "cover_wide33"), "T3b sum shares vs 64-bit covers": ("share_wide64", "cover_wide64")}
for tname, (pos, neg) in TASKS.items():
    X = D[D.kind.isin([pos, neg])].copy(); X["y"] = (X.kind == pos).astype(int)
    for f in FEATS:
        a = roc_auc_score(X.y, X[f]); res.append(dict(task=tname, detector=f"single: {f}", AUC=round(max(a, 1 - a), 3)))
    for mname, mk in MK.items():
        obs = cv_auc(X, "y", mk); null = []
        for _ in range(60):
            Xp = X.copy(); Xp["y"] = Xp.groupby("rep").y.transform(lambda s: rs.permutation(s.to_numpy())); null.append(cv_auc(Xp, "y", mk))
        res.append(dict(task=tname, detector=f"{mname} LORO-CV", AUC=round(obs, 3), perm_mean=round(float(np.mean(null)), 3), perm_p05=round(float(np.percentile(null, 5)), 3), perm_p95=round(float(np.percentile(null, 95)), 3)))
O = pd.DataFrame(res); print(O.to_string(index=False)); O.to_csv("results/e1h_final_stealth.csv", index=False)
print(D.groupby("kind")[FEATS].mean().round(4).to_string())
