# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E9c: no-known-row seed verifiers per family (20 Nov). For each family, a test an attacker can run on the stolen
relation for a GUESSED seed, without any known row and without the secret table:
 - sum: share of decoded Amount values inside the plausible range (right seed vs wrong seeds)
 - eq : share of stored tag values that are in the set {PRF(seed,code,j): code < Cmax, j < buckets} (Cmax = 100,000, far above the domain)
 - spread (honey): the E6 marginal / table-free tests (already measured elsewhere); recorded here only as a reference to E6d/E6e.
Keyed by the same admin seed in every family, so one verifier family breaks honey for the whole relation."""
import numpy as np, pandas as pd
from skas import families as F, prf
from skas.encoders import RankDTE
U64 = np.uint64
df = pd.read_pickle("data/retail_clean.pkl").sample(200000, random_state=1).sort_index().reset_index(drop=True)
rng = np.random.default_rng(0); SEED = b"e9c"; NW = 1000
rid = np.arange(len(df), dtype=U64)
rows = []
# ---- eq family
stock = df.StockCode.astype(str).to_numpy(); dte = RankDTE(33).fit(stock) if False else None
from skas.encoders import RankDTE as R_
dte = R_(33).fit(stock)
tag, r, c2 = F.eq_split(stock, SEED, "StockId", dte, rng, 4, rid)
ut = np.unique(tag)
def eq_stat(seed, cmax=100000, buckets=4):
    codes = np.repeat(np.arange(cmax, dtype=U64), buckets); j = np.tile(np.arange(buckets, dtype=U64), cmax)
    cand = np.unique(prf.prf64(seed, "tag", "StockId", codes, j) & U64(0xFFFFFFFF))
    return float(np.isin(ut, cand).mean())
right = eq_stat(SEED); wrong = [eq_stat(b"w%d" % i) for i in range(NW)]
rows.append(dict(family="eq tag column", distinct_stored_tags=len(ut), right_seed_stat=right, wrong_seed_mean=float(np.mean(wrong)),
                 wrong_seed_max=float(np.max(wrong)), wrong_seeds=NW, test="share of stored tags in the candidate tag set (codes < 100,000)"))
# ---- sum family
amount = np.round(df.Quantity * df.Price * 1000).astype("int64").to_numpy()
c1, cc2 = F.sum_split(amount, SEED, "Amount", rng, rid=rid)
rng_amt = int(amount.max())
def sum_stat(seed):
    d = F.sum_reconstruct(c1, cc2, seed, "Amount", rid=rid); d = np.asarray(d).astype(np.uint64)
    return float((d <= U64(rng_amt)).mean())
rs = sum_stat(SEED); ws = [sum_stat(b"w%d" % i) for i in range(NW)]
rows.append(dict(family="sum columns", distinct_stored_tags=np.nan, right_seed_stat=rs, wrong_seed_mean=float(np.mean(ws)), wrong_seed_max=float(np.max(ws)),
                 wrong_seeds=NW, test="share of decoded Amount values within the plausible range"))
O = pd.DataFrame(rows); print(O.to_string(index=False)); O.to_csv("results/e9c_family_verifiers.csv", index=False)

# ---- D17: eq and sum columns keyed by an independent aux key; the attacker's guesses are for the honey seed
AUX = b"e9c-aux-independent"
tag2, _, _ = F.eq_split(stock, AUX, "StockId", dte, rng, 4, rid); ut = np.unique(tag2)
r2 = [eq_stat(SEED)] + [eq_stat(b"w%d" % i) for i in range(NW)]
c1a, c2a = F.sum_split(amount, AUX, "Amount", rng, rid=rid)
def sum_stat2(seed):
    d = np.asarray(F.sum_reconstruct(c1a, c2a, seed, "Amount", rid=rid)).astype(np.uint64); return float((d <= U64(rng_amt)).mean())
s2 = [sum_stat2(SEED)] + [sum_stat2(b"w%d" % i) for i in range(NW)]
rows2 = [dict(family="eq tag column, aux key (D17)", honey_seed_right=r2[0], honey_seed_wrong_mean=float(np.mean(r2[1:])), honey_seed_wrong_max=float(np.max(r2[1:])), aux_key_right=eq_stat(AUX)),
         dict(family="sum columns, aux key (D17)", honey_seed_right=s2[0], honey_seed_wrong_mean=float(np.mean(s2[1:])), honey_seed_wrong_max=float(np.max(s2[1:])), aux_key_right=sum_stat2(AUX))]
O2 = pd.DataFrame(rows2); print(O2.to_string(index=False)); O2.to_csv("results/e9c_family_verifiers_aux.csv", index=False)
