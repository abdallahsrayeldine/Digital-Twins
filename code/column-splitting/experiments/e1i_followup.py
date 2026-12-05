# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E1i: follow-up to E1h (20 Nov). Fixes two E1h defects.
(1) Wide columns: E1h computed features on first-appearance codes, which are identical for every all-distinct column, so tasks T3a/T3b
    carried no information. Here features use the stored VALUES: KS of x/2^b from uniform, lag-1 autocorrelation, zlib ratio on raw bytes,
    maximum bit bias. Wide eq shares (33-bit) and sum shares (64-bit) are compared with covers of the same width.
(2) Column Finder for the eq tag column: E1h left StockCode and Description (plaintext twins of StockId) among the candidates, so a hit rate
    of 0 meant nothing. Here the plaintext source columns are removed from the candidate set (an attribute is not stored twice).
(3) Single-feature AUCs get a within-repetition label-permutation null (1000 permutations), applied to the E1h features and the new ones."""
import sys, zlib, time, warnings, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from skas import families as F
from skas.encoders import RankDTE
warnings.filterwarnings("ignore")
U64 = np.uint64; R = int(sys.argv[1]) if len(sys.argv) > 1 else 40
df = pd.read_pickle("data/retail_clean.pkl"); n = len(df)
stock = pd.factorize(df.StockCode)[0].astype("int64"); amount = np.round(df.Quantity * df.Price * 1000).astype("int64").to_numpy()
rid = np.arange(n, dtype=U64)
def wfeat(x, b):
    x = np.asarray(x, dtype=U64); u = x.astype(np.float64) / 2.0 ** b; s = np.sort(u)
    ks = float(np.sqrt(n) * np.max(np.maximum(np.abs(s - (np.arange(1, n + 1)) / n), np.abs(s - np.arange(0, n) / n))))
    a = u - u.mean(); lag1 = float(abs((a[:-1] * a[1:]).sum() / (a * a).sum()))
    z = len(zlib.compress(x.astype("<u8").tobytes(), 6)) / (8 * n)
    bits = [float(abs(((x >> U64(j)) & U64(1)).mean() - 0.5)) * np.sqrt(n) for j in range(b)]
    return dict(ks_raw=ks, lag1_raw=lag1, zlib_raw=z, bitbias=max(bits))
def sig(x, T=100):
    c = np.sort(pd.Series(x).value_counts().to_numpy())[::-1]; f = np.zeros(T); k = min(T, len(c)); f[:k] = c[:k] / c.sum(); return np.log(len(c)), f
dist = lambda x, y: abs(x[0] - y[0]) + np.abs(x[1] - y[1]).sum()
d = df.InvoiceDate; ordc = {"Invoice": df.Invoice.to_numpy(), "InvoiceDate": d.to_numpy(), "Country": df.Country.to_numpy(), "hour": d.dt.hour.to_numpy(), "weekday": d.dt.weekday.to_numpy(), "month": d.dt.month.to_numpy(), "row_id": rid}
rows = []; cf = []; t0 = time.time()
for r in range(R):
    seed = f"seed-e1i-{r}".encode(); g = np.random.default_rng(70000 + r); rng = np.random.default_rng(r)
    dte = RankDTE(33).fit(stock)
    tag, s1, s2 = F.eq_split(stock, seed, "StockId", dte, rng, 4, rid); c1, c2 = F.sum_split(amount, seed, "Amount", rng, rid=rid)
    for name, x, b, kind in [("eq_r", s1, 33, "share33"), ("eq_c2", s2, 33, "share33"), ("sum_c1", c1, 64, "share64"), ("sum_c2", c2, 64, "share64")]:
        rows.append(dict(rep=r, col=name, kind=kind, **wfeat(x, b)))
    for j in range(2): rows.append(dict(rep=r, col=f"cov33_{j}", kind="cover33", **wfeat(g.integers(0, 1 << 33, size=n), 33)))
    for j in range(2): rows.append(dict(rep=r, col=f"cov64_{j}", kind="cover64", **wfeat(g.integers(0, 2**64, size=n, dtype=np.uint64), 64)))
    cust = df["Customer ID"].unique(); g.shuffle(cust); A = stock[df["Customer ID"].isin(cust[: len(cust) // 2]).to_numpy()]
    s_ = sig(A); cand = {k: sig(v) for k, v in ordc.items()}; cand["TAG"] = sig(tag)
    for j in range(18): cand[f"cover_row{j}"] = sig(g.integers(0, 2048, size=n))
    ds = {k: dist(s_, v) for k, v in cand.items()}; best = min(ds, key=ds.get)
    rank_tag = int(rankdata([ds[k] for k in ds])[list(ds).index("TAG")]); cf.append(dict(rep=r, best=best, hit_tag=(best == "TAG"), rank_of_tag=rank_tag, n_candidates=len(ds)))
    print(r, round(time.time() - t0), flush=True)
W = pd.DataFrame(rows); W.to_csv("results/e1i_wide_features.csv", index=False); CF = pd.DataFrame(cf); CF.to_csv("results/e1i_columnfinder.csv", index=False)
print("Column Finder (eq tag column, plaintext twins removed): hit rate", CF.hit_tag.mean().round(3), "mean rank of tag among", int(CF.n_candidates.iloc[0]), "candidates:", CF.rank_of_tag.mean().round(2), "chance hit rate", round(1 / CF.n_candidates.iloc[0], 3))
rs = np.random.default_rng(3)
def auc_null(X, feats, ycol, nperm=1000):
    out = []
    for f in feats:
        a = roc_auc_score(X[ycol], X[f]); obs = max(a, 1 - a); nl = []
        reps = [x.index.to_numpy() for _, x in X.groupby("rep")]
        for _ in range(nperm):
            y = X[ycol].to_numpy().copy()
            for ix in reps: y[np.searchsorted(X.index.to_numpy(), ix)] = rs.permutation(y[np.searchsorted(X.index.to_numpy(), ix)])
            a2 = roc_auc_score(y, X[f]); nl.append(max(a2, 1 - a2))
        out.append(dict(feature=f, AUC=round(obs, 3), null_mean=round(float(np.mean(nl)), 3), null_p95=round(float(np.percentile(nl, 95)), 3), null_p99=round(float(np.percentile(nl, 99)), 3)))
    return pd.DataFrame(out)
res = []
for tname, (pos, neg) in {"T3a eq 33-bit shares vs 33-bit covers": ("share33", "cover33"), "T3b sum 64-bit shares vs 64-bit covers": ("share64", "cover64")}.items():
    X = W[W.kind.isin([pos, neg])].reset_index(drop=True); X["y"] = (X.kind == pos).astype(int)
    o = auc_null(X, ["ks_raw", "lag1_raw", "zlib_raw", "bitbias"], "y", 300); o.insert(0, "task", tname); res.append(o)
D = pd.read_csv("results/e1h_features.csv"); FE = ["entropy", "distinct", "ks_uniform", "lag1", "zlib", "inv_const", "max_nmi"]
for tname, (pos, neg) in {"T1 row shares vs row covers (E1h)": ("share_row", "cover_row"), "T2 context shares vs context covers (E1h)": ("share_ctx", "cover_ctx")}.items():
    X = D[D.kind.isin([pos, neg])].reset_index(drop=True); X["y"] = (X.kind == pos).astype(int)
    o = auc_null(X, FE, "y", 300); o.insert(0, "task", tname); res.append(o)
O = pd.concat(res); O["above_p95"] = O.AUC > O.null_p95; print(O.to_string(index=False)); O.to_csv("results/e1i_single_feature_null.csv", index=False)
