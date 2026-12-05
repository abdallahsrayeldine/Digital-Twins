# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E12 baseline (26 Nov 2026): one stored column per sensitive attribute instead of spread-3 shares.
B1 = deterministic keyed permutation of the value domain (format-preserving in the sense that the stored value is again a domain value);
B2 = value code plus a PRF mask modulo the domain size D (row-keyed). Same K covers as SKAS, domain-matched (cover j drawn uniformly over the domain of attribute j mod 3).
Attacker: column finder with auxiliary data (the other half of the customers): signature = (log distinct count, sorted top-100 frequency fractions); for each attribute the stored
column closest to its auxiliary signature is the guess; a hit is a guess that is one of the 3 protected columns (chance 3/(3+K)) and a right hit is the guess equal to that attribute's own column.
Wrong-key analysis (B2): total variation distance between the auxiliary marginal and the marginal of values decoded under the true key / 200 wrong keys.
Known rows: a wrong key passes one known row of B2 with probability prod 1/D over the three attributes (analytic). Bytes per row: ceil(log2 D / 8) per attribute.
Usage: PYTHONPATH=. python3 experiments/e12_baseline.py [reps]"""
import sys, numpy as np, pandas as pd
from skas import prf
from skas.prf import U64
R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
df = pd.read_pickle("data/retail_g.pkl").reset_index(drop=True); ATT = ["Quantity", "Price", "Customer ID"]; n = len(df)
def sig(x):
    c = np.unique(x, return_counts=True)[1]; f = np.sort(c)[::-1] / c.sum(); t = np.zeros(100); t[:min(100, len(f))] = f[:100]; return np.log(len(c)), t
def dist(a, b): return abs(a[0] - b[0]) + np.abs(a[1] - b[1]).sum()
res = []; tv = []
for r in range(R):
    rng = np.random.default_rng(700 + r); es = df["Customer ID"].unique(); rng.shuffle(es); half = set(es[: len(es) // 2]); m = df["Customer ID"].isin(half).to_numpy(); A = df[~m]; B = df[m].reset_index(drop=True)
    key = f"e12-{r}".encode(); rid = np.arange(len(B), dtype=U64); dom = {c: np.unique(df[c]) for c in ATT}; D = {c: len(dom[c]) for c in ATT}
    code = {c: np.searchsorted(dom[c], B[c].to_numpy()) for c in ATT}
    mask = {c: (prf.prf64(key, "b2", c, rid) % U64(D[c])).astype(np.int64) for c in ATT}
    perm = {c: np.argsort(prf.prf64(key, "b1", c, np.arange(D[c], dtype=U64))) for c in ATT}
    for K in (9, 18, 36):
        for variant in ("B1", "B2"):
            cols = {}
            for c in ATT: cols[c] = perm[c][code[c]] if variant == "B1" else (code[c] + mask[c]) % D[c]
            for j in range(K): c = ATT[j % 3]; cols[f"cover{j}"] = rng.integers(0, D[c], size=len(B))
            S = {k: sig(v) for k, v in cols.items()}; anyhit = rghit = 0
            for c in ATT:
                s0 = sig(np.searchsorted(dom[c], A[c].to_numpy())); g = min(S, key=lambda k: dist(S[k], s0)); anyhit += g in ATT; rghit += g == c
            res.append(dict(rep=r, K=K, variant=variant, hit_any_share=anyhit / 3, hit_right=rghit / 3, chance_any=3 / (3 + K)))
    # wrong-key TV (B2): decoded marginal vs aux marginal; true key vs 200 wrong keys
    for c in ATT:
        if c == "Customer ID": continue
        pa = np.bincount(np.searchsorted(dom[c], A[c].to_numpy()), minlength=D[c]) / len(A); stored = (code[c] + mask[c]) % D[c]
        for kk in range(201):
            if kk == 0: dec = code[c]
            else: dec = (stored - (prf.prf64(f"wrong-{r}-{kk}".encode(), "b2", c, rid) % U64(D[c])).astype(np.int64)) % D[c]
            pb = np.bincount(dec, minlength=D[c]) / len(dec); tv.append(dict(rep=r, attr=c, key="true" if kk == 0 else "wrong", tv=0.5 * np.abs(pa - pb).sum()))
    print(r, flush=True)
Rr = pd.DataFrame(res); Rr.to_csv("results/e12_baseline_raw.csv", index=False); T = pd.DataFrame(tv); T.to_csv("results/e12_tv_raw.csv", index=False)
s = Rr.groupby(["variant", "K"])[["hit_any_share", "hit_right", "chance_any"]].mean().round(3); print(s.to_string()); s.to_csv("results/e12_baseline_summary.csv")
tt = T.groupby(["attr", "key"]).tv.mean().round(3); print(tt.to_string()); tt.to_csv("results/e12_tv_summary.csv")
best = T[T.key == "wrong"].groupby(["rep", "attr"]).tv.min().reset_index().merge(T[T.key == "true"][["rep", "attr", "tv"]], on=["rep", "attr"], suffixes=("_wrongmin", "_true")); print("wrong key as close as true:", (best.tv_wrongmin <= best.tv_true).mean())
Dd = {c: len(np.unique(df[c])) for c in ATT}; far = -sum(np.log10(Dd[c]) for c in ATT); by = sum(int(np.ceil(np.log2(Dd[c]) / 8)) for c in ATT)
print("domain sizes", Dd, "log10 FAR per known row", round(far, 2), "bytes per row", by)
pd.DataFrame([dict(D=str(Dd), log10_far_one_row=far, bytes_per_row=by)]).to_csv("results/e12_known_cost.csv", index=False)
