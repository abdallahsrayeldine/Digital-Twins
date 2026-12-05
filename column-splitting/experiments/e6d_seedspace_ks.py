# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E6d: table-free seed verification. For a guessed seed, unmask the stored shares to the seed-space value s in Z_M (no value
table needed) and test s/M against Uniform(0,1) with the Kolmogorov-Smirnov distance D. The true encoder draws s inside
interval widths proportional to the exact counts, so the empirical CDF of s is stratified (D tiny); a wrong seed gives iid
uniform s (D ~ 0.87/sqrt(n)). Context-keyed column: one draw per invoice (unique contexts used)."""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from skas import prf
from skas.prf import U64
from skas.relation import split_relation, ctx_ids
from experiments.common import KIND, SUF, kw, add_derived
df = add_derived(pd.read_pickle("data/retail_clean.pkl")); SENS = ["Quantity", "Price", "Customer ID"]; R = int(sys.argv[1]) if len(sys.argv) > 1 else 40; W = 5
def seedspace(stored, ad, seed, col):
    names = ad.names[col]; q = len(names); w = ad.dte[col].bits // q; m = U64((1 << w) - 1)
    rid = stored[ad.row_id].to_numpy().astype(U64)
    rows = ctx_ids(stored[ad.context[col]]) if col in ad.context else rid
    s = np.zeros(len(stored), dtype=U64)
    for j, nme in enumerate(names):
        kj = prf.prf64(seed, "spread", f"{col}|{j}", rows) & m
        s |= ((stored[nme].to_numpy(dtype=U64) - kj) & m) << U64(w * j)
    if col in ad.context:
        _, first = np.unique(rows, return_index=True); s = s[first]
    return s
def ks(s, M):
    x = np.sort(s.astype(np.float64) / M); n = len(x); i = np.arange(1, n + 1)
    return max((i / n - x).max(), (x - (i - 1) / n).max()), n
def main():
    global out
    out = []
    for r0 in range(R):
        r = r0 + int(os.environ.get('SEED_OFFSET', 0))
        rng = np.random.default_rng(100 + r); cust = df["Customer ID"].unique(); rng.shuffle(cust); h = set(cust[: len(cust) // 2])
        B = df[~df["Customer ID"].isin(h)].reset_index(drop=True); seed = f"true-seed-{r}".encode()
        st, ad = split_relation(B, {c: "spread3" for c in SENS}, seed, rng_seed=r, scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"}, **kw())
        for kind, s_ in [("true", seed)] + [("wrong", f"wrong-{r}-{w}".encode()) for w in range(W)]:
            for c in SENS:
                d, n = ks(seedspace(st, ad, s_, c), ad.dte[c].M)
                out.append(dict(rep=r0, kind=kind, col=c, D=d, n=n, D_scaled=d * np.sqrt(n)))
    D = pd.DataFrame(out); D.to_csv("results/e6d_seedspace_ks_raw" + SUF + ".csv", index=False); res = []
    for c in SENS:
        S = D[D.col == c]; y = (S.kind == "true").astype(int); a = roc_auc_score(y, -S.D_scaled)
        res.append(dict(col=c, n=int(S.n.iloc[0]), sqrtn_D_true=round(S[S.kind == "true"].D_scaled.mean(), 4), sqrtn_D_wrong=round(S[S.kind == "wrong"].D_scaled.mean(), 4), AUC_small_D_is_true=round(a, 3)))
    O = pd.DataFrame(res); print(O.to_string(index=False)); O.to_csv("results/e6d_seedspace_ks" + SUF + ".csv", index=False)


if __name__ == '__main__':
    main()
