# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E10 (plan item D, dynamic inserts). The value table is fitted on the OLD rows and then FIXED. New rows (the last fraction f of invoices
by date, whole invoices only) are encoded without refitting: the seed-space value is drawn uniformly inside the existing interval of the
row's value in its effective group (conditioning columns as in the final design). A row whose value is not in the table of its effective group
cannot be encoded (a "miss": the table must be refitted); misses are dropped from the stored set and counted.
Measured on the combined stored relation, true seed vs 20 wrong seeds, table-free: Kolmogorov-Smirnov distance of the seed-space value from
uniform per sensitive column (E6d statistic, sqrt(n)*D) and Spearman(s_Quantity, s_Price) (E6e). Drift shows as the true-seed statistic leaving the
wrong-seed distribution (z-score). Limits not tested: new rows added to an existing invoice; updates; deletes; an attacker holding two snapshots."""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, kstest
from skas import prf
from skas.prf import U64
from skas.relation import split_relation, _keycol, ctx_ids
from skas.attack import seedspace
from experiments.common import COND2, add_derived, locate_interval
df = add_derived(pd.read_pickle("data/retail_clean.pkl")).reset_index(drop=True); SENS = ["Quantity", "Price", "Customer ID"]; SC = {"Price": 1000}
FR = [0.0, 0.05, 0.10, 0.25]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 3; NW = 20
inv_first = df.groupby("Invoice").InvoiceDate.min().sort_values(); inv_order = inv_first.index.to_numpy()
def sqrtnD(s, M): u = np.sort(s.astype(np.float64) / M); n = len(u); return float(np.sqrt(n) * kstest(u, "uniform").statistic)
def interval_draw(dte, eg, v_ints, rng):
    """uniform draw inside the existing interval of each row's value within its effective group; -1 where the value is not in the table (order-free lookup)"""
    lo, hi, ok = locate_interval(dte, eg, v_ints)
    s = lo + (rng.random(len(lo)) * np.maximum(hi - lo, 1)).astype(np.int64)
    return np.where(ok, s, -1)
def shares(s, seed, col, rows, q=3, bits=33):
    w = bits // q; m = U64((1 << w) - 1); out = []
    for j in range(q):
        sj = (s.astype(U64) >> U64(w * j)) & m; kj = prf.prf64(seed, "spread", f"{col}|{j}", rows) & m; out.append((sj + kj) & m)
    return out
res = []
for r in range(R):
    for f in FR:
        k = int(round(len(inv_order) * (1 - f))); old_inv = set(inv_order[:k]); is_old = df.Invoice.isin(old_inv).to_numpy()
        old = df[is_old].reset_index(drop=True); new = df[~is_old].reset_index(drop=True); seed = f"e10-{r}".encode(); rng = np.random.default_rng(900 + r)
        st, ad = split_relation(old, {c: "spread3" for c in SENS}, seed, rng_seed=r, scale=SC, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
        miss = {c: 0 for c in SENS}; n_old = len(old)
        if len(new):
            rid_new = np.arange(n_old, n_old + len(new), dtype=U64); ints = {c: np.round(new[c].to_numpy() * SC.get(c, 1)).astype(np.int64) for c in SENS}
            nst = new.drop(columns=SENS).copy(); nst[ad.row_id] = rid_new.astype(np.int64); keep = np.ones(len(new), bool); known = {}
            for c in SENS:
                d = ad.dte[c]; need = sorted({x for lev in ad.conditions[c] for x in lev}); kf = pd.DataFrame({x: _keycol(x, known, new) for x in need})
                eg = d.effective_group(kf)
                if c in ad.context:
                    ctx = ctx_ids(new[ad.context[c]]); _, first, inv = np.unique(ctx, return_index=True, return_inverse=True)
                    su = interval_draw(d, eg[first], ints[c][first], rng); s = su[inv]; rows = ctx
                else:
                    s = interval_draw(d, eg, ints[c], rng); rows = rid_new
                bad = s < 0; miss[c] = int(bad.sum()); keep &= ~bad; s = np.where(bad, 0, s)
                for nme, arr in zip(ad.names[c], shares(s, seed, c, rows)): nst[nme] = arr
                known[c] = ints[c]
            st = pd.concat([st, nst[keep]], ignore_index=True)
        n = len(st); row = dict(rep=r, insert_frac=f, n_old=n_old, n_new=len(new), n_total=n, **{f"miss_{c}": miss[c] for c in SENS}, miss_rows_any=int(len(new) - keep.sum()) if len(new) else 0)
        sv = {}
        for tag, sd in [("true", seed)] + [(f"w{i}", f"wrong-{r}-{i}".encode()) for i in range(NW)]:
            for c in SENS:
                s, first = seedspace(st, ad, sd, c, per_context=True); sv[(tag, c)] = s[first].astype(np.int64)
                row[f"D_{tag}_{c}"] = sqrtnD(sv[(tag, c)], ad.dte[c].M)
            row[f"rho_{tag}"] = float(spearmanr(sv[(tag, "Quantity")][:200000], sv[(tag, "Price")][:200000]).statistic)
        res.append(row); print(r, f, {k_: round(v, 3) for k_, v in row.items() if k_.startswith("D_true") or k_ == "rho_true" or k_.startswith("miss")}, flush=True)
D = pd.DataFrame(res); D.to_csv("results/e10_inserts_raw.csv", index=False)
out = []
for (f), g in D.groupby("insert_frac"):
    r_ = dict(insert_frac=f, reps=len(g), mean_rows_new=int(g.n_new.mean()), miss_rows_share=float((g.miss_rows_any / g.n_new.clip(lower=1)).mean()))
    for c in SENS + ["rho"]:
        t = g[f"D_true_{c}"] if c != "rho" else g["rho_true"]; wc = [x for x in g.columns if x.startswith("D_w" if c != "rho" else "rho_w") and (x.endswith(c) if c != "rho" else True)]
        wv = g[wc].to_numpy(); mu, sd = wv.mean(), wv.std()
        r_[f"{c}_true"] = round(float(t.mean()), 4); r_[f"{c}_wrong_mean"] = round(float(mu), 4); r_[f"{c}_wrong_sd"] = round(float(sd), 4); r_[f"{c}_z"] = round(float((t.mean() - mu) / sd), 2)
    out.append(r_)
O = pd.DataFrame(out); O.to_csv("results/e10_inserts.csv", index=False); print(O.T.to_string())
