# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Replication battery on further datasets (generic version of the earlier per-dataset scripts, written from
e1h_final_stealth.py, e6d/e6e and e7b).
Per dataset: D13 encoder rule (fixed in advance, `choose_conditions`), then R repetitions with fresh seed and covers.
  T1  row shares vs row covers; T2' context shares vs context covers (7 features, logistic regression / gradient boosting, leave-one-repetition-out,
      label-permutation null 60 permutations)
  T2  table-free tests: KS of seed-space values from uniform, true seed vs W wrong seeds (ONE value per context for context-keyed attributes, E13),
      Spearman between two row-level secrets (|rho|), AUC with the sign in the attacker's favour
  T3  known rows, oracle table: per-row log10 false-accept probability (product of the interval widths; context width once), seeds left at 30 bits after 2 rows
  cost: bytes per row of the share columns, split time per 100,000 rows
Usage: PYTHONPATH=. python3 experiments/g_run.py <dataset> [reps]"""
import sys, os, zlib, time, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import spearmanr
from skas.relation import split_relation, _keycol, ctx_ids
from skas.attack import seedspace
warnings.filterwarnings("ignore")
TAU, MIN_SUPPORT, MIN_DISTINCT, CAND_CAP = 0.10, 5, 1, 100
from experiments.common import COND2
from experiments.layout import LAYOUT, PIECES, COVER_HIGH, SQL_BYTES, PACKED_BYTES
DATASETS = {
    "retail": dict(path="data/retail_g.pkl", entity="Customer ID", sens=["Quantity", "Price", "Customer ID"], context={"Customer ID": "Invoice"}, fixed=COND2),
    "tpch": dict(path="data/tpch_li.pkl", entity="o_custkey", sens=["l_quantity", "l_extendedprice", "o_custkey"], context={"o_custkey": "l_orderkey"}),
    "diabetes": dict(path="data/diabetes.pkl", entity="patient_nbr", sens=["num_lab_procedures", "num_medications", "diag_1", "race"], context={"race": "patient_nbr"}),
    "olist": dict(path="data/olist.pkl", entity="customer_idx", sens=["price", "freight_value", "customer_idx"], context={"customer_idx": "order_idx"}),
    "instacart": dict(path="data/instacart.pkl", entity="user_id", sens=["add_to_cart_order", "product_id", "user_id"], context={"user_id": "order_id"}),
    "rossmann": dict(path="data/rossmann.pkl", entity="Store", sens=["Sales", "Customers", "CompetitionDistance"], context={"CompetitionDistance": "Store"}),
    "homecredit": dict(path="data/homecredit.pkl", entity="SK_ID_CURR", sens=["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_INCOME_TOTAL"], context={"AMT_INCOME_TOTAL": "SK_ID_CURR"}),
}
FEATS = ["entropy", "distinct", "ks_uniform", "lag1", "zlib", "ctx_const", "max_nmi"]
def codes(x): return pd.factorize(pd.Series(np.asarray(x)))[0].astype(np.int64)
def H(c):
    p = np.bincount(c); p = p[p > 0] / len(c); return float(-(p * np.log(p)).sum())
def mi(a, b):
    j = a.astype(np.int64) * (b.max() + 1) + b; return H(a) + H(b) - H(codes(j))
def mi_corr(a, b, rng, nperm=10):
    """plug-in mutual information minus the mean over permutations of b (permutation-corrected, nats)"""
    return mi(a, b) - float(np.mean([mi(a, rng.permutation(b)) for _ in range(nperm)]))
def choose_conditions(df, cfg, aux_mask, verbose=True):
    """D13 rule, fixed before the data were touched: for each secret attribute, candidate conditioning columns are the plaintext (non-secret) columns with at most
    CAND_CAP distinct values and the EARLIER row-level secrets (in schema order); a candidate is kept if its permutation-corrected mutual information with the attribute
    on the auxiliary half is at least TAU of the attribute's entropy. Kept columns are ordered by MI; the back-off chain drops them from the end ((all), ..., (first), ()).
    Context-keyed attributes are scored at context level (one row per context) and may use plaintext columns only."""
    rng = np.random.default_rng(5); aux = df[aux_mask]; sens = cfg["sens"]; ctx = cfg["context"]; plain = [c for c in df.columns if c not in sens and df[c].nunique() <= CAND_CAP]
    cond = {}; scores = {}
    for i, col in enumerate(sens):
        d = aux
        if col in ctx: d = aux.drop_duplicates(ctx[col])
        if len(d) > 200000: d = d.sample(200000, random_state=0)
        a = codes(d[col]); ha = H(a); cands = [c for c in plain if c != ctx.get(col)]
        if col not in ctx: cands += [s for s in sens[:i] if s not in ctx and df[s].nunique() <= CAND_CAP]   # earlier row-level secrets with a small domain
        sc = {c: mi_corr(a, codes(d[c]), rng) / ha for c in cands}; scores[col] = sc
        kept = sorted([c for c, v in sc.items() if v >= TAU], key=lambda c: -sc[c])
        if kept: cond[col] = [tuple(kept[:j]) for j in range(len(kept), 0, -1)] + [()]
        if verbose: print(col, "H=%.2f nats" % ha, "top:", sorted(sc.items(), key=lambda t: -t[1])[:4], "->", cond.get(col, "no conditioning"), flush=True)
    return cond, scores
def features(cols, ctxc, n, rng):
    names = list(cols); C = {k: codes(v) for k, v in cols.items()}; idx = np.sort(rng.choice(n, min(30000, n), replace=False)); P = min(200000, n); out = {}
    for k in names:
        c = C[k]; cnt = np.bincount(c); cnt = cnt[cnt > 0]; p = cnt / cnt.sum(); d = len(cnt)
        ent = float(-(p * np.log(p)).sum() / np.log(d)) if d > 1 else 0.0
        ecdf = np.cumsum(np.bincount(c) / n); ks = float(np.max(np.abs(ecdf - np.arange(1, len(ecdf) + 1) / len(ecdf))))
        a = c - c.mean(); lag1 = float((a[:-1] * a[1:]).sum() / max((a * a).sum(), 1e-12))
        z = len(zlib.compress(c.astype(np.uint16 if d < 65536 else np.uint32).tobytes(), 6)) / (c.size * (2 if d < 65536 else 4))
        g = ctxc[:P]; pair = g * (c[:P].max() + 1) + c[:P]
        out[k] = dict(entropy=ent, distinct=np.log(d), ks_uniform=ks, lag1=abs(lag1), zlib=z, ctx_const=float(len(np.unique(g)) / len(np.unique(pair))))
    for k in names: out[k]["max_nmi"] = max(nmi(C[k][idx], C[j][idx]) for j in names if j != k)
    return out
def widths(stored, ad, seed, truth, sens):
    """per-row interval width (fraction of Z_M) of the true value, for each secret, under the true table (oracle)"""
    ints = {c: truth[c].to_numpy().astype(np.int64) for c in sens}; out = {}
    for c in sens:
        d = ad.dte[c]; s, _ = seedspace(stored, ad, seed, c, per_context=False); s = s.astype(np.int64)
        if c in ad.conditions:
            need = sorted({x for lev in ad.conditions[c] for x in lev}); d.keys = pd.DataFrame({x: _keycol(x, ints, truth) for x in need})
            eg = d.effective_group(d.keys); comb = eg * d.M + s; j = np.searchsorted(d.T_up, comb, side="right")
            hi = d.T_up[j]; lo = np.maximum(np.where(j > 0, d.T_up[np.maximum(j - 1, 0)], 0), eg * d.M); d.keys = None
        else:
            j = np.searchsorted(d.upper, s, side="right"); hi = d.upper[j]; lo = d.lower[j]
        out[c] = (hi - lo) / d.M
    return out
def ks_scaled(s, M):
    x = np.sort(s.astype(np.float64) / M); n = len(x); i = np.arange(1, n + 1); return float(max((i / n - x).max(), (x - (i - 1) / n).max()) * np.sqrt(n))
def main():
    name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 20; K = 18; W = 10; cfg = DATASETS[name]; sens = cfg["sens"]; ctx = cfg["context"]; ent = cfg["entity"]
    df = pd.read_pickle(cfg["path"]).reset_index(drop=True); n = len(df); ctxcol = list(ctx.values())[0]; rowsens = [c for c in sens if c not in ctx]; ctxsens = [c for c in sens if c in ctx]
    ents = df[ent].unique(); rg = np.random.default_rng(11); rg.shuffle(ents); half = set(ents[: len(ents) // 2]); conds, scores = ({k: v for k, v in cfg["fixed"].items()}, {}) if cfg.get("fixed") else choose_conditions(df, cfg, df[ent].isin(half).to_numpy())
    pd.DataFrame([dict(attr=a, cand=c, mi_over_H=v) for a, sc in scores.items() for c, v in sc.items()]).to_csv(f"results/g_{name}_d13_scores.csv", index=False)
    schema = {c: LAYOUT for c in sens}; KW = dict(bits=33, context=ctx, dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT, min_distinct=MIN_DISTINCT, value_order="random")
    print(name, n, "rows; secrets", sens, "conditions", {k: v[0] for k, v in conds.items()}, flush=True)
    rows = []; t2 = []; t3 = []; cost = []; t0 = time.time()
    for r in range(R):
        seed = f"seed-g-{r}".encode(); g = np.random.default_rng(50000 + r)
        ts = time.time(); st, ad = split_relation(df, schema, seed, rng_seed=r, **KW); tsplit = time.time() - ts
        sharecols = {c: ad.names[c] for c in sens}; ctxcodes = codes(st[ctxcol].to_numpy()); nctx = ctxcodes.max() + 1
        cols = {k: st[k].to_numpy() for k in st.columns if k not in sum(sharecols.values(), []) and k != "row_id"}; kind = {k: "ordinary" for k in cols}
        for c in sens:
            for s_ in sharecols[c]: cols[s_] = st[s_].to_numpy(); kind[s_] = "share_ctx" if c in ctx else "share_row"
        for j in range(K): cols[f"cover_row{j}"] = g.integers(0, COVER_HIGH, size=n); kind[f"cover_row{j}"] = "cover_row"
        for j in range(3): cols[f"cover_ctx{j}"] = g.integers(0, COVER_HIGH, size=nctx)[ctxcodes]; kind[f"cover_ctx{j}"] = "cover_ctx"
        f = features(cols, ctxcodes, n, g); rows.append(pd.DataFrame([dict(rep=r, col=k, kind=kind[k], **v) for k, v in f.items()]))
        ncols = sum(len(v) for v in sharecols.values()); packed = {"bytes_per_row_packed": PACKED_BYTES * ncols} if PIECES == 1 else {}
        cost.append(dict(rep=r, bytes_per_row_shares=SQL_BYTES * ncols, split_s_per_100k=tsplit / n * 1e5, **packed))
        # T2 table-free
        res = {}
        for tag, s_ in [("true", seed)] + [(f"w{w}", f"wrong-{r}-{w}".encode()) for w in range(W)]:
            kind_ = "true" if tag == "true" else "wrong"; sp = {}
            for c in sens:
                s, first = seedspace(st, ad, s_, c, per_context=True); sp[c] = s
                t2.append(dict(rep=r, seed=kind_, test=f"ks:{c}", value=ks_scaled(s[first] if c in ctx else s, ad.dte[c].M)))
            if len(rowsens) >= 2: t2.append(dict(rep=r, seed=kind_, test=f"rho:{rowsens[0]}|{rowsens[1]}", value=abs(spearmanr(sp[rowsens[0]], sp[rowsens[1]])[0])))
        # T3 oracle known rows
        w_ = widths(st, ad, seed, df, sens); lf = sum(np.log10(w_[c]) for c in sens)          # per-row (context width counted per row: k=1)
        rs = np.random.default_rng(r); c2 = []
        for _ in range(200):
            idx = rs.choice(n, 2, replace=False); cc = ctxcodes[idx]; s_ = sum(np.log10(w_[c][idx]).sum() for c in rowsens) + sum(np.log10(w_[c][idx][np.unique(cc, return_index=True)[1]]).sum() for c in ctxsens); c2.append(s_)
        t3.append(dict(rep=r, median_log10_far_row=float(np.median(lf)), p10=float(np.percentile(lf, 10)), p90=float(np.percentile(lf, 90)), seeds_left_30bit_k2=float(2 ** 30 * 10 ** np.median(c2))))
        print(r, round(time.time() - t0), flush=True)
    D = pd.concat(rows); D.to_csv(f"results/g_{name}_features.csv", index=False)
    T2 = pd.DataFrame(t2); T2.to_csv(f"results/g_{name}_t2_raw.csv", index=False); T3 = pd.DataFrame(t3); T3.to_csv(f"results/g_{name}_t3.csv", index=False); C = pd.DataFrame(cost); C.to_csv(f"results/g_{name}_cost.csv", index=False)
    summ = []
    for test, S in T2.groupby("test"):
        y = (S.seed == "true").astype(int).to_numpy(); v = S.value.to_numpy(); a = roc_auc_score(y, -v) if test.startswith("ks") else roc_auc_score(y, v); a = max(a, 1 - a) if not test.startswith("rho") else roc_auc_score(y, v)
        summ.append(dict(test=test, AUC=round(float(a), 3), mean_true=round(float(v[y == 1].mean()), 4), mean_wrong=round(float(v[y == 0].mean()), 4)))
    print(pd.DataFrame(summ).to_string(index=False)); pd.DataFrame(summ).to_csv(f"results/g_{name}_t2_summary.csv", index=False)
    print("T3:", T3.median(numeric_only=True).round(3).to_dict()); print("cost:", C.mean(numeric_only=True).round(3).to_dict(), flush=True)
    MK = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)}
    def cv_auc(X, y_col, mk):
        a = []
        for r in range(R):
            tr, te = X[X.rep != r], X[X.rep == r]
            if te[y_col].nunique() < 2: continue
            m = mk().fit(tr[FEATS], tr[y_col]); a.append(roc_auc_score(te[y_col], m.predict_proba(te[FEATS])[:, 1]))
        return float(np.mean(a))
    rs = np.random.default_rng(1); res = []
    for tname, (pos, neg) in {"T1 row shares vs row covers": ("share_row", "cover_row"), "T1c context shares vs context covers": ("share_ctx", "cover_ctx")}.items():
        X = D[D.kind.isin([pos, neg])].copy(); X["y"] = (X.kind == pos).astype(int)
        for fe in FEATS:
            a = roc_auc_score(X.y, X[fe]); res.append(dict(task=tname, detector=f"single: {fe}", AUC=round(max(a, 1 - a), 3)))
        for mname, mk in MK.items():
            obs = cv_auc(X, "y", mk); null = []
            for _ in range(60):
                Xp = X.copy(); Xp["y"] = Xp.groupby("rep").y.transform(lambda s: rs.permutation(s.to_numpy())); null.append(cv_auc(Xp, "y", mk))
            res.append(dict(task=tname, detector=f"{mname} LORO-CV", AUC=round(obs, 3), perm_mean=round(float(np.mean(null)), 3), perm_p05=round(float(np.percentile(null, 5)), 3), perm_p95=round(float(np.percentile(null, 95)), 3)))
    O = pd.DataFrame(res); print(O.to_string(index=False)); O.to_csv(f"results/g_{name}_stealth.csv", index=False)
if __name__ == "__main__": main()
