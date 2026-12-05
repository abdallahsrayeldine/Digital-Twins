# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E6e: table-free JOINT tests (same unmasking as E6d, no value table). For a guessed seed:
  rho_qp  : Spearman correlation of s_Quantity and s_Price within a row (null 0 +- 1/sqrt(n))
  adj_cty : invoices sorted by s_Customer; share of adjacent invoices with the same Country (plaintext) minus the same share in random order
  adj_stk : rows sorted by s_Price; share of adjacent rows with the same StockCode (plaintext) minus the same share in random order
True vs wrong seeds; AUC with the sign in the attacker's favour; fresh seeds each repetition."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation
from skas.attack import seedspace
from experiments.common import KIND, SUF, kw, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); SENS = ["Quantity", "Price", "Customer ID"]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 40; W = 5
def adj_share(order_key, label, rng):
    o = np.argsort(order_key, kind="stable"); l = label[o]; a = (l[1:] == l[:-1]).mean()
    p = rng.permutation(len(label)); lp = label[p]; return a - (lp[1:] == lp[:-1]).mean()
def run(stored, ad, seed, rng, inv_country, stock):
    sq, _ = seedspace(stored, ad, seed, "Quantity"); sp, _ = seedspace(stored, ad, seed, "Price")
    sc, first = seedspace(stored, ad, seed, "Customer ID")
    return dict(rho_qp=spearmanr(sq, sp)[0], adj_cty=adj_share(sc[first], inv_country[first], rng), adj_stk=adj_share(sp, stock, rng))
rows = []; rng = np.random.default_rng(7)
for r0 in range(R):
    r = r0 + int(os.environ.get('SEED_OFFSET', 0))
    g = np.random.default_rng(100 + r); cust = df["Customer ID"].unique(); g.shuffle(cust); h = set(cust[: len(cust) // 2])
    B = df[~df["Customer ID"].isin(h)].reset_index(drop=True); seed = f"true-seed-{r}".encode()
    st, ad = split_relation(B, {c: "spread3" for c in SENS}, seed, rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"}, **kw())
    ctry = pd.factorize(st["Country"])[0]; stock = pd.factorize(st["StockCode"])[0]
    for kind, s_ in [("true", seed)] + [("wrong", f"wrong-{r}-{w}".encode()) for w in range(W)]:
        rows.append(dict(rep=r0, kind=kind, **run(st, ad, s_, rng, ctry, stock)))
    print(r, flush=True) if r % 10 == 0 else None
D = pd.DataFrame(rows); D.to_csv("results/e6e_joint_raw" + SUF + ".csv", index=False); res = []
for f in ["rho_qp", "adj_cty", "adj_stk"]:
    y = (D.kind == "true").astype(int); a = roc_auc_score(y, D[f]); a2 = roc_auc_score(y, -D[f])
    # two-sided: |value| as the statistic
    a3 = roc_auc_score(y, D[f].abs())
    res.append(dict(statistic=f, mean_true=round(D[D.kind == "true"][f].mean(), 5), mean_wrong=round(D[D.kind == "wrong"][f].mean(), 5), sd_wrong=round(D[D.kind == "wrong"][f].std(), 5), AUC_abs=round(a3, 3)))
O = pd.DataFrame(res); print(O.to_string(index=False)); O.to_csv("results/e6e_joint" + SUF + ".csv", index=False)
