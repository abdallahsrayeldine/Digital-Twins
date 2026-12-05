# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E6c (D8 + D9 + D7). Wrong-seed distinguishers when the value table (DTE) is secret.
Target relation B = half of the customers; auxiliary data A = the other half (public, true values, disjoint customers).
Stored: spread3 over Quantity, Price, Customer ID (Customer ID context-keyed by Invoice), masks keyed by stored row id.
Two decoders per candidate seed:
  oracle   : decodes with the true table (what E6/E6b assumed; upper bound for the attacker)
  attacker : decodes with a table fitted on A (D8: the real table is client-side and secret)
For each repetition (fresh customer split, fresh seed): 1 true-seed decode and W wrong-seed decodes.
Statistics (attacker's best direction): marginal TV (Quantity, Price), top-100 customer frequency L1, and structural:
 inv_const (one customer per invoice), cust_country, stock_price, plus the invoices-per-customer tests
 d_cust_ratio (distinct customers per invoice vs A) and d_single_inv (share of customers with exactly one invoice vs A).
AUC with bootstrap CI over repetitions, and a label-permutation null."""
import os, sys, numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation, reconstruct_relation
from skas.encoders import DTE
from experiments.common import KIND, SUF, kw, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl"))
SENS = ["Quantity", "Price", "Customer ID"]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 40; W = 5; SCALE = {"Price": 1000}

def tv(x, y):
    a = pd.Series(x).value_counts(normalize=True); b = pd.Series(y).value_counts(normalize=True)
    return 0.5 * a.sub(b, fill_value=0).abs().sum()
def topfreq(x):
    c = np.sort(pd.Series(x).value_counts(normalize=True).to_numpy())[::-1][:100]; f = np.zeros(100); f[:len(c)] = c; return f
def invstats(d):
    ipc = d.groupby("Customer ID")["Invoice"].nunique(); ninv = d["Invoice"].nunique()
    return len(ipc) / ninv, float((ipc == 1).mean())
def stats(dec, A, Ainv):
    g = dec.groupby("Invoice")["Customer ID"].nunique(); c = dec.groupby("Customer ID")["Country"].nunique()
    s = dec.assign(Price=dec["Price"].round(3)).groupby("StockCode")["Price"].nunique(); cr, si = invstats(dec)
    return dict(tv_quantity=tv(dec["Quantity"], A["Quantity"]), tv_price=tv(dec["Price"].round(3), A["Price"].round(3)),
                freq_custid=float(np.abs(topfreq(dec["Customer ID"]) - topfreq(A["Customer ID"])).sum()),
                inv_const=float((g == 1).mean()), cust_country=float((c == 1).mean()), stock_price=float((s == 1).mean()),
                d_cust_ratio=abs(cr - Ainv[0]), d_single_inv=abs(si - Ainv[1]))
def fit_attacker(A):
    return {c: DTE(33).fit(np.round(A[c].to_numpy() * SCALE.get(c, 1)).astype(np.int64)) for c in SENS}
rows = []; t0 = time.time()
for r0 in range(R):
    r = r0 + int(os.environ.get('SEED_OFFSET', 0))
    rng = np.random.default_rng(100 + r); cust = df["Customer ID"].unique(); rng.shuffle(cust)
    h = set(cust[: len(cust) // 2])
    A = df[df["Customer ID"].isin(h)].reset_index(drop=True); B = df[~df["Customer ID"].isin(h)].reset_index(drop=True)
    Ainv = invstats(A)
    seed = f"true-seed-{r}".encode()
    st, ad = split_relation(B, {c: "spread3" for c in SENS}, seed, rng_seed=r, scale=SCALE, bits=33, context={"Customer ID": "Invoice"}, **kw())
    adt = split_relation(A, {c: "spread3" for c in SENS}, b"attacker", rng_seed=999, scale=SCALE, bits=33, context={"Customer ID": "Invoice"}, **kw())[1].dte if KIND == "cond" else fit_attacker(A)
    ad_att = type(ad)(**{**ad.__dict__, "dte": adt})
    for kind, s_ in [("true", seed)] + [("wrong", f"wrong-{r}-{w}".encode()) for w in range(W)]:
        for dec_name, adm in [("oracle", ad), ("attacker", ad_att)]:
            rows.append(dict(rep=r0, kind=kind, decoder=dec_name, **stats(reconstruct_relation(st, adm, s_), A, Ainv)))
    if r % 2 == 0: print(r, round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv("results/e6c_raw" + SUF + ".csv", index=False)
D = pd.DataFrame(rows); D.to_csv("results/e6c_raw" + SUF + ".csv", index=False)
feats = ["tv_quantity", "tv_price", "freq_custid", "inv_const", "cust_country", "stock_price", "d_cust_ratio", "d_single_inv"]
rs = np.random.default_rng(0); out = []
def auc(sub, f):
    y = (sub.kind == "true").astype(int).to_numpy(); a = roc_auc_score(y, sub[f]); return max(a, 1 - a), a
for dec_name in ["oracle", "attacker"]:
    S = D[D.decoder == dec_name]
    for f in feats:
        a, raw = auc(S, f); sign = 1 if raw >= 0.5 else -1
        boots = []
        for _ in range(500):
            reps = rs.integers(0, R, R); sub = pd.concat([S[S.rep == k] for k in reps])
            if sub.kind.nunique() < 2: continue
            y = (sub.kind == "true").astype(int); b = roc_auc_score(y, sign * sub[f]); boots.append(b)
        y = (S.kind == "true").astype(int).to_numpy(); null = [max(roc_auc_score(rs.permutation(y), S[f]), 1 - roc_auc_score(rs.permutation(y), S[f])) for _ in range(200)]
        out.append(dict(decoder=dec_name, statistic=f, mean_true=round(S[S.kind == "true"][f].mean(), 4), mean_wrong=round(S[S.kind == "wrong"][f].mean(), 4),
                        AUC=round(a, 3), ci_lo=round(np.percentile(boots, 2.5), 3), ci_hi=round(np.percentile(boots, 97.5), 3), perm_p95=round(np.percentile(null, 95), 3)))
O = pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv("results/e6c_attacker_dte" + SUF + ".csv", index=False)
