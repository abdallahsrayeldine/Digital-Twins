# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E14 (26 Nov 2026): the Retail-only experiments, generic over datasets (retail, tpch).
Usage: PYTHONPATH=. python3 experiments/e14.py <retail|tpch> <known|inserts|families> [reps]
 known    = E7g: table-free known-row confirmation. Per repetition (seed = rep) the entities are split in two halves; the attacker fits its own table on one half (same
            level structure and support as the design, own seed) and checks known rows of the other half under the true seed (tolerance delta around the attacker's interval of the true value);
            plus the order-free pair check on equal values of the first row-level secret.
 inserts  = E10: table fitted on the old rows and FIXED; the last fraction f of the contexts (by date) is inserted without refitting; misses counted; KS of the true-seed seed-space values vs 20 wrong seeds.
 families = E9c verifiers (eq tag and sum columns under the aux key), E1i wide-column features vs covers, and the column finder on the eq tag column (naive and informed, see e15_tag_finder.py)."""
import sys, zlib, time, warnings, numpy as np, pandas as pd
from scipy.stats import kstest, spearmanr
from sklearn.metrics import roc_auc_score
from skas import families as F, prf
from skas.prf import U64
from skas.encoders import RankDTE
from skas.relation import split_relation, _keycol, ctx_ids
from skas.attack import seedspace
from experiments.common import COND2, add_derived, locate_interval
from experiments.g_run import DATASETS, choose_conditions, MIN_SUPPORT, MIN_DISTINCT
from experiments.layout import LAYOUT, PIECES
warnings.filterwarnings("ignore")
name, mode = sys.argv[1], sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 20
if name == "retail":
    df = add_derived(pd.read_pickle("data/retail_clean.pkl")).reset_index(drop=True); SENS = ["Quantity", "Price", "Customer ID"]; SC = {"Price": 1000}; CTX = {"Customer ID": "Invoice"}; ent = "Customer ID"; conds = COND2
    ctxcol = "Invoice"; order = df.groupby("Invoice").InvoiceDate.min().sort_values().index.to_numpy(); ctxkey = df["Invoice"]; EQ, SUMC = "StockCode", None
else:
    cfg = DATASETS[name]; df = pd.read_pickle(cfg["path"]).reset_index(drop=True); SENS = cfg["sens"]; SC = {}; CTX = cfg["context"]; ent = cfg["entity"]; ctxcol = list(CTX.values())[0]
    ents = df[ent].unique(); rg = np.random.default_rng(11); rg.shuffle(ents); half = set(ents[: len(ents) // 2]); conds, _ = choose_conditions(df, cfg, df[ent].isin(half).to_numpy(), verbose=False)
    dates = pd.read_pickle("data/tpch_dates.pkl").to_numpy(); ctxkey = df[ctxcol]; order = ctxkey.groupby(ctxkey).apply(lambda s: dates[s.index[0]]).sort_values(kind="stable").index.to_numpy(); EQ, SUMC = "l_partkey", "l_extendedprice"
rowsens = [c for c in SENS if c not in CTX]
KW = dict(scale=SC, bits=33, context=CTX, dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT, min_distinct=MIN_DISTINCT, value_order="random")
def ints_of(d): return {c: np.round(d[c].to_numpy() * SC.get(c, 1)).astype(np.int64) for c in SENS}
def interval(d, eg, v):
    v = np.asarray(v).astype(np.int64)
    if hasattr(d, "effective_group"): return locate_interval(d, eg, v)
    pv = d.pos_values if d.pos_values is not None else d.values; posof = np.empty(len(pv), dtype=np.int64); posof[np.searchsorted(d.values, pv)] = np.arange(len(pv)); cv = np.minimum(np.searchsorted(d.values, v), len(d.values) - 1)
    ok = d.values[cv] == v; idx = posof[cv]; hi = d.upper[idx]; lo = np.where(idx > 0, d.upper[np.maximum(idx - 1, 0)], 0); return lo, hi, ok
def sqrtnD(s, M): u = np.sort(s.astype(np.float64) / M); return float(np.sqrt(len(u)) * kstest(u, "uniform").statistic)
if mode == "known":
    res = []; pairs_out = []
    for SPLIT in range(R):
        rng = np.random.default_rng(100 + SPLIT); es = df[ent].unique(); rng.shuffle(es); h = set(es[: len(es) // 2]); m = df[ent].isin(h).to_numpy()
        A = df[m].reset_index(drop=True); B = df[~m].reset_index(drop=True); seed = f"e14k-true-{SPLIT}".encode()
        st, ad = split_relation(B, {c: LAYOUT for c in SENS}, seed, rng_seed=SPLIT, **KW); _, ada = split_relation(A, {c: LAYOUT for c in SENS}, f"e14k-att-{SPLIT}".encode(), rng_seed=1000 + SPLIT, **KW)
        ib = ints_of(B); LO, HI, OK, S = {}, {}, {}, {}
        for c in SENS:
            d = ada.dte[c]
            if c in ad.conditions:
                need = sorted({x for lev in ad.conditions[c] for x in lev}); kf = pd.DataFrame({x: _keycol(x, ib, B) for x in need}); eg = d.effective_group(kf)
            else: eg = None
            lo, hi, ok = interval(d, eg, ib[c]); LO[c], HI[c], OK[c] = lo / d.M, hi / d.M, ok; s, _ = seedspace(st, ad, seed, c, per_context=False); S[c] = s.astype(np.float64) / ad.dte[c].M
        cinv = pd.factorize(B[ctxcol])[0]; _, first = np.unique(cinv, return_index=True); rs = np.random.default_rng(9 + SPLIT)
        for delta in [0.0, 0.02, 0.05, 0.10, 0.20]:
            acc = np.ones(len(B), bool); w = np.ones(len(B))
            for c in SENS:
                inside = (~OK[c]) | ((S[c] >= LO[c] - delta) & (S[c] <= HI[c] + delta)); acc &= inside; w *= np.where(OK[c], np.minimum(1.0, HI[c] - LO[c] + 2 * delta), 1.0)
            lw = np.log10(w); row = dict(split=SPLIT, delta=delta, per_row_power=float(acc.mean()), median_log10_far_row=float(np.median(lw)), share_rows_uninformative=float((w >= 1).mean()))
            for k in (1, 2, 3, 5):
                draws = [rs.choice(first, k, replace=False) for _ in range(300)]; lf = np.array([lw[i].sum() for i in draws]); pk = np.array([acc[i].all() for i in draws])
                row[f"k{k}_power"] = float(pk.mean()); row[f"k{k}_median_log10_far"] = float(np.median(lf)); row[f"k{k}_seeds_left_H30"] = float(2 ** 30 * 10 ** np.median(lf))
            res.append(row)
        # order-free pair check on the first row-level secret: equal value inside the same conditioning group, two different contexts
        c0 = rowsens[0]; keys = [B[x].to_numpy() for x in (ad.conditions[c0][0] if c0 in ad.conditions else ()) if x in B.columns]; gk = pd.DataFrame({"v": ib[c0], **{f"k{i}": k for i, k in enumerate(keys)}, "ix": np.arange(len(B)), "ctx": cinv})
        rs2 = np.random.default_rng(21 + SPLIT); pr = []
        for _, grp in gk.groupby([x for x in gk.columns if x not in ("ix", "ctx")]):
            if len(grp) >= 2:
                ii = grp.drop_duplicates("ctx").ix.to_numpy()
                if len(ii) >= 2: pr.append(rs2.choice(ii, 2, replace=False))
        pr = np.array(pr); i_, j_ = pr[:, 0], pr[:, 1]; wq = HI[c0] - LO[c0]; dd = np.abs(S[c0][i_] - S[c0][j_]); dd = np.minimum(dd, 1 - dd); wat = np.minimum(wq[i_], wq[j_]); use = OK[c0][i_] & OK[c0][j_]
        for f in (1, 2, 3):
            acc = dd[use] <= f * wat[use]; far = np.minimum(1.0, 2 * f * wat[use]); pairs_out.append(dict(split=SPLIT, tolerance_factor=f, pairs=int(use.sum()), power=float(acc.mean()), median_log10_far=float(np.median(np.log10(far)))))
        print(SPLIT, flush=True)
    D = pd.DataFrame(res); D.to_csv(f"results/e14_{name}_known_raw.csv", index=False); P = pd.DataFrame(pairs_out); P.to_csv(f"results/e14_{name}_pairs_raw.csv", index=False)
    S_ = D.groupby("delta").agg(["mean", "std"]).round(4); S_.to_csv(f"results/e14_{name}_known_summary.csv"); print(D.groupby("delta")[["per_row_power", "median_log10_far_row", "k5_power", "k5_seeds_left_H30", "k2_seeds_left_H30"]].mean().round(4).to_string()); print(P.groupby("tolerance_factor").mean().round(3).to_string())
elif mode == "inserts":
    FR = [0.0, 0.05, 0.10, 0.25]; NW = 20; res = []
    def draw(dte, eg, v, rng):
        lo, hi, ok = interval(dte, eg, v); s = lo + (rng.random(len(lo)) * np.maximum(hi - lo, 1)).astype(np.int64); return np.where(ok, s, -1)
    def shares(s, seed, col, rows, q=PIECES, bits=33):
        w = bits // q; m = U64((1 << w) - 1); return [((s.astype(U64) >> U64(w * j)) & m) .__add__(prf.prf64(seed, "spread", f"{col}|{j}", rows) & m) & m for j in range(q)]
    for r in range(R):
        for f in FR:
            k = int(round(len(order) * (1 - f))); old_c = set(order[:k]); is_old = ctxkey.isin(old_c).to_numpy(); old = df[is_old].reset_index(drop=True); new = df[~is_old].reset_index(drop=True); seed = f"e14i-{r}".encode(); rng = np.random.default_rng(900 + r)
            st, ad = split_relation(old, {c: LAYOUT for c in SENS}, seed, rng_seed=r, **KW); n_old = len(old); miss = {c: 0 for c in SENS}; keep = np.ones(len(new), bool)
            if len(new):
                rid_new = np.arange(n_old, n_old + len(new), dtype=U64); ints = ints_of(new); nst = new.drop(columns=SENS).copy(); nst[ad.row_id] = rid_new.astype(np.int64); known = {}
                for c in SENS:
                    d = ad.dte[c]
                    if c in ad.conditions:
                        need = sorted({x for lev in ad.conditions[c] for x in lev}); kf = pd.DataFrame({x: _keycol(x, known, new) for x in need}); eg = d.effective_group(kf)
                    else: eg = None
                    if c in ad.context:
                        cx = ctx_ids(new[ad.context[c]]); _, fi, iv = np.unique(cx, return_index=True, return_inverse=True); s = draw(d, None if eg is None else eg[fi], ints[c][fi], rng)[iv]; rows = cx
                    else: s = draw(d, eg, ints[c], rng); rows = rid_new
                    bad = s < 0; miss[c] = int(bad.sum()); keep &= ~bad; s = np.where(bad, 0, s)
                    for nme, arr in zip(ad.names[c], shares(s, seed, c, rows)): nst[nme] = arr
                    known[c] = ints[c]
                st = pd.concat([st, nst[keep]], ignore_index=True)
            row = dict(rep=r, insert_frac=f, n_old=n_old, n_new=len(new), miss_rows_any=int(len(new) - keep.sum()) if len(new) else 0, **{f"miss_{c}": miss[c] for c in SENS})
            for tag, sd in [("true", seed)] + [(f"w{i}", f"wrong-{r}-{i}".encode()) for i in range(NW)]:
                for c in SENS:
                    s, first = seedspace(st, ad, sd, c, per_context=True); row[f"D_{tag}_{c}"] = sqrtnD(s[first].astype(np.int64), ad.dte[c].M)
            res.append(row); print(r, f, {k_: round(v, 3) for k_, v in row.items() if k_.startswith("D_true") or k_.startswith("miss")}, flush=True)
    D = pd.DataFrame(res); D.to_csv(f"results/e14_{name}_inserts_raw.csv", index=False); out = []
    for f, g in D.groupby("insert_frac"):
        r_ = dict(insert_frac=f, reps=len(g), mean_rows_new=int(g.n_new.mean()), miss_rows_share=float((g.miss_rows_any / g.n_new.clip(lower=1)).mean()))
        for c in SENS:
            wc = [x for x in g.columns if x.startswith("D_w") and x.endswith("_" + c)]; wv = g[wc].to_numpy(); mu, sd = wv.mean(), wv.std(); t = g[f"D_true_{c}"]
            r_[f"{c}_true"] = round(float(t.mean()), 4); r_[f"{c}_wrong_mean"] = round(float(mu), 4); r_[f"{c}_z"] = round(float((t.mean() - mu) / sd), 2)
        out.append(r_)
    O = pd.DataFrame(out); O.to_csv(f"results/e14_{name}_inserts.csv", index=False); print(O.T.to_string())
