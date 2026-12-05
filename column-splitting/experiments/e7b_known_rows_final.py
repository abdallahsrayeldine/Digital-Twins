# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E7b: known rows (D1) under the final design, oracle-table attacker (worst case). A wrong seed passes a known row only if every
unmasked seed-space value falls inside the interval of the true value, so the false-accept probability of one wrong seed for one
known row is the product of the interval widths (as a fraction of Z_M) of its Quantity, Price and Customer ID values (the chain:
Price's group depends on the decoded Quantity, which equals the true Quantity whenever the row passes). Rows of the same invoice
share the Customer ID event (counted once). Widths are computed exactly from the tables of the real encoder for ALL rows; known-row
sets are drawn from them: 50 draws per k, k = 1..5, strata: all rows / common (top third of per-row FAR) / rare (bottom third).
Two encoders: 'rank' (unconditional, D11) and 'cond' (final c4). Plausible seeds left = 2^H * FAR(k). 3 repetitions (fresh seed and table)."""
import numpy as np, pandas as pd
from skas.relation import split_relation, _keycol
from skas.attack import seedspace
from experiments.common import COND2, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); SENS = ["Quantity", "Price", "Customer ID"]; SC = {"Price": 1000}
def widths(stored, ad, seed, truth):
    """per-row interval width (fraction of Z_M) of the true value, for each sensitive column"""
    out = {}; ints = {c: np.round(truth[c].to_numpy() * SC.get(c, 1)).astype(np.int64) for c in SENS}
    for c in SENS:
        d = ad.dte[c]; s, _ = seedspace(stored, ad, seed, c, per_context=False); s = s.astype(np.int64)
        if c in ad.conditions:
            need = sorted({x for lev in ad.conditions[c] for x in lev}); d.keys = pd.DataFrame({x: _keycol(x, ints, truth) for x in need})
            eg = d.effective_group(d.keys); comb = eg * d.M + s; j = np.searchsorted(d.T_up, comb, side="right")
            hi = d.T_up[j]; lo = np.maximum(np.where(j > 0, d.T_up[np.maximum(j - 1, 0)], 0), eg * d.M); d.keys = None
        else:
            j = np.searchsorted(d.upper, s, side="right"); hi = d.upper[j]; lo = d.lower[j]
        out[c] = (hi - lo) / d.M
    return out
def main():
    global rows
    rows = []; rs = np.random.default_rng(3)
    for kind in ["rank", "cond"]:
        for rep in range(3):
            seed = f"e7b-{rep}".encode(); kw = dict(dte_kind="rank") if kind == "rank" else dict(dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
            st, ad = split_relation(df, {c: "spread3" for c in SENS}, seed, rng_seed=rep, scale=SC, bits=33, context={"Customer ID": "Invoice"}, **kw)
            w = widths(st, ad, seed, df); inv = pd.factorize(df["Invoice"])[0]
            far_row = w["Quantity"] * w["Price"] * w["Customer ID"]
            print(kind, rep, "per-row FAR quantiles (10/50/90%):", np.quantile(far_row, [.1, .5, .9]).round(6), "share with FAR_row>=0.5:", round(float((far_row >= 0.5).mean()), 3), flush=True)
            t1, t2 = np.quantile(far_row, [1 / 3, 2 / 3]); strata = {"all": np.arange(len(df)), "rare": np.where(far_row <= t1)[0], "common": np.where(far_row >= t2)[0]}
            for k in range(1, 6):
                for sname, pool in strata.items():
                    for _ in range(50):
                        idx = rs.choice(pool, k, replace=False); logfar = np.log10(w["Quantity"][idx]).sum() + np.log10(w["Price"][idx]).sum()
                        _, first = np.unique(inv[idx], return_index=True); logfar += np.log10(w["Customer ID"][idx][first]).sum()
                        rows.append(dict(encoder=kind, rep=rep, k=k, stratum=sname, log10_far=logfar))
    D = pd.DataFrame(rows); D.to_csv("results/e7b_known_rows_raw.csv", index=False)
    res = []
    for (e, sname, k), g in D.groupby(["encoder", "stratum", "k"]):
        lf = g.log10_far.to_numpy(); r = dict(encoder=e, stratum=sname, k=k, median_log10_far=round(float(np.median(lf)), 2), p10_log10_far=round(float(np.percentile(lf, 10)), 2), p90_log10_far=round(float(np.percentile(lf, 90)), 2))
        for H in (20, 30, 40): r[f"median_seeds_left_H{H}"] = float(f"{2 ** H * 10 ** np.median(lf):.3g}")
        res.append(r)
    O = pd.DataFrame(res); O.to_csv("results/e7b_known_rows.csv", index=False); print(O[O.stratum == "all"].to_string(index=False)); print(O[O.stratum != "all"].to_string(index=False))


if __name__ == '__main__':
    main()
