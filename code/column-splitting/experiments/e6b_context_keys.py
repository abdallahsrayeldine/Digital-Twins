# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E6b (context-keyed Customer ID, context = Invoice). Same as E6 otherwise.
E6: can an attacker tell a wrong-seed decode (honey) from the true decode?
Target relation B = half of the customers, auxiliary data A = the other half (true values, public).
Stored with spread3 over Quantity, Price, Customer ID. For each of R repetitions (fresh customer split,
fresh seed): 1 decode with the true seed, W decodes with wrong seeds. The DTE (public value distribution) is
assumed known to the decoder.  Statistics per decoded relation:
  tv_quantity, tv_price : total variation distance of the decoded column from the auxiliary column (marginal test)
  freq_custid           : L1 distance between the sorted top-100 relative frequencies of Customer ID and A's
  inv_const             : fraction of invoices whose rows all carry the same Customer ID (structural)
  cust_country          : fraction of customers whose rows all carry the same Country (structural)
  stock_price           : fraction of StockCodes that have a single Price (structural)
AUC = how well the statistic separates true decodes from wrong-seed decodes (0.5 = indistinguishable; the
direction is chosen in the attacker's favour)."""
import numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from skas.relation import split_relation, reconstruct_relation
df = pd.read_pickle("data/retail_clean.pkl")
SENS = ["Quantity", "Price", "Customer ID"]; R, W = 10, 8

def tv(x, y):
    a = pd.Series(x).value_counts(normalize=True); b = pd.Series(y).value_counts(normalize=True)
    return 0.5 * a.sub(b, fill_value=0).abs().sum()
def topfreq(x):
    c = np.sort(pd.Series(x).value_counts(normalize=True).to_numpy())[::-1][:100]; f = np.zeros(100); f[:len(c)] = c; return f

def stats(dec, A):
    g = dec.groupby("Invoice")["Customer ID"].nunique()
    c = dec.groupby("Customer ID")["Country"].nunique()
    s = dec.assign(Price=dec["Price"].round(3)).groupby("StockCode")["Price"].nunique()
    return dict(tv_quantity=tv(dec["Quantity"], A["Quantity"]), tv_price=tv(dec["Price"].round(3), A["Price"].round(3)),
                freq_custid=float(np.abs(topfreq(dec["Customer ID"]) - topfreq(A["Customer ID"])).sum()),
                inv_const=float((g == 1).mean()), cust_country=float((c == 1).mean()), stock_price=float((s == 1).mean()))
rows = []; t0 = time.time()
for r in range(R):
    rng = np.random.default_rng(100 + r); cust = df["Customer ID"].unique(); rng.shuffle(cust)
    A = df[df["Customer ID"].isin(cust[: len(cust) // 2])].reset_index(drop=True); B = df[~df["Customer ID"].isin(cust[: len(cust) // 2])].reset_index(drop=True)
    seed = f"true-seed-{r}".encode()
    st, ad = split_relation(B, {c: "spread3" for c in SENS}, seed, rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"})
    rows.append(dict(rep=r, kind="true", **stats(reconstruct_relation(st, ad, seed), A)))
    for w in range(W):
        rows.append(dict(rep=r, kind="wrong", **stats(reconstruct_relation(st, ad, f"wrong-{r}-{w}".encode()), A)))
    print(r, round(time.time() - t0), flush=True)
D = pd.DataFrame(rows); D.to_csv("results/e6b_context_raw.csv", index=False)
out = []
for f in ["tv_quantity", "tv_price", "freq_custid", "inv_const", "cust_country", "stock_price"]:
    y = (D.kind == "true").astype(int); a = roc_auc_score(y, D[f])
    out.append(dict(statistic=f, mean_true=round(D[D.kind == "true"][f].mean(), 4), mean_wrong=round(D[D.kind == "wrong"][f].mean(), 4), AUC=round(max(a, 1 - a), 3)))
O = pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv("results/e6b_context.csv", index=False)
