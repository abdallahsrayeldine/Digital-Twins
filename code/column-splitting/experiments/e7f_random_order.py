# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E7f = E7e under a secret RANDOM value order (D18), plus an order-free check on pairs of known rows with equal Quantity in the same group.
E7e (plan item B, table-free attacker): known rows when the attacker has NO value table but auxiliary data (D8). Target B = half of the
customers, auxiliary A = the other half. The attacker fits its own conditional table on A (same level structure and support as the design, its
own seed) and, for a guessed seed, unmasks the stored shares of a known row to the seed-space value s and accepts the seed if s lies inside the
attacker's interval for the row's TRUE value (widened by a tolerance delta on each side, as a fraction of Z_M) for Quantity, Price (given the
true Quantity) and Customer ID. Per row: power = share of true-seed rows accepted; false accept = product of the widened attacker interval
widths (a wrong seed's s is uniform). Values missing from the attacker's table give no information (width 1). Known rows are taken from
distinct invoices, so k known rows give power^k and FAR^k in expectation (medians over draws reported).
Plausible seeds left = 2^H * FAR(k); the oracle-table figures (E7b) are the upper bound for the attacker."""
import numpy as np, pandas as pd
from skas.relation import split_relation, _keycol
from skas.attack import seedspace
from experiments.common import COND2, add_derived, locate_interval
df = add_derived(pd.read_pickle("data/retail_clean.pkl")).reset_index(drop=True); SENS = ["Quantity", "Price", "Customer ID"]; SC = {"Price": 1000}
rng = np.random.default_rng(5); cust = df["Customer ID"].unique(); rng.shuffle(cust); h = set(cust[: len(cust) // 2])
A = df[df["Customer ID"].isin(h)].reset_index(drop=True); B = df[~df["Customer ID"].isin(h)].reset_index(drop=True)
kw = dict(scale=SC, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1, value_order="random")
seed = b"e7f-true"; st, ad = split_relation(B, {c: "spread3" for c in SENS}, seed, rng_seed=1, **kw)
_, ada = split_relation(A, {c: "spread3" for c in SENS}, b"e7f-attacker", rng_seed=2, **kw); print("fitted", flush=True)
ints = {c: np.round(B[c].to_numpy() * SC.get(c, 1)).astype(np.int64) for c in SENS}
def lookup(d, eg, v):
    lo, hi, ok = locate_interval(d, eg, v)
    return lo / d.M, hi / d.M, ok
LO, HI, OK, S = {}, {}, {}, {}
for c in SENS:
    d = ada.dte[c]; need = sorted({x for lev in ad.conditions[c] for x in lev}); kf = pd.DataFrame({x: _keycol(x, ints, B) for x in need}); eg = d.effective_group(kf)
    LO[c], HI[c], OK[c] = lookup(d, eg, ints[c]); s, _ = seedspace(st, ad, seed, c, per_context=False); S[c] = s.astype(np.float64) / ad.dte[c].M
inv = pd.factorize(B.Invoice)[0]; _, first = np.unique(inv, return_index=True)
rs = np.random.default_rng(9); res = []
for delta in [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]:
    acc = np.ones(len(B), bool); w = np.ones(len(B))
    for c in SENS:
        inside = (~OK[c]) | ((S[c] >= LO[c] - delta) & (S[c] <= HI[c] + delta)); acc &= inside
        wid = np.where(OK[c], np.minimum(1.0, HI[c] - LO[c] + 2 * delta), 1.0); w *= wid
    pw = float(acc.mean()); lw = np.log10(w); row = dict(delta=delta, per_row_power=round(pw, 4), median_log10_far_row=round(float(np.median(lw)), 2), share_rows_uninformative=round(float((w >= 1).mean()), 3))
    for k in (1, 2, 3, 5):
        draws = [rs.choice(first, k, replace=False) for _ in range(400)]; lf = np.array([lw[i].sum() for i in draws]); pk = np.array([acc[i].all() for i in draws])
        row[f"k{k}_power"] = round(float(pk.mean()), 3); row[f"k{k}_median_log10_far"] = round(float(np.median(lf)), 2)
        for H in (30, 40): row[f"k{k}_median_seeds_left_H{H}"] = float(f"{2 ** H * 10 ** np.median(lf):.3g}")
    res.append(row); print(row, flush=True)
O = pd.DataFrame(res); O.to_csv("results/e7f_random_order.csv", index=False)

# ---- order-free pair check: two known rows with equal Quantity in the same group must lie in the same interval, so |s_i - s_j| < width
pairs = []; g = B.assign(ix=np.arange(len(B)), inv=inv).groupby(["StockCode", "Quantity"])
rs2 = np.random.default_rng(21)
for _, grp in g:
    if len(grp) >= 2:
        ii = grp.drop_duplicates("inv").ix.to_numpy()
        if len(ii) >= 2: pairs.append(rs2.choice(ii, 2, replace=False))
pairs = np.array(pairs); i_, j_ = pairs[:, 0], pairs[:, 1]; wq = HI["Quantity"] - LO["Quantity"]; okq = OK["Quantity"]
d = np.abs(S["Quantity"][i_] - S["Quantity"][j_]); d = np.minimum(d, 1 - d); w_att = np.minimum(wq[i_], wq[j_]); use = okq[i_] & okq[j_]
out2 = []
for f in (1, 2, 3):
    acc = d[use] <= f * w_att[use]; far = np.minimum(1.0, 2 * f * w_att[use])
    out2.append(dict(tolerance_factor=f, pairs=int(use.sum()), power=round(float(acc.mean()), 3), median_far=float(np.median(far)), median_log10_far=round(float(np.median(np.log10(far))), 2)))
print(pd.DataFrame(out2).to_string(index=False)); pd.DataFrame(out2).to_csv("results/e7f_pair_check.csv", index=False)
