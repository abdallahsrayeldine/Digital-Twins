# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E9b: variant B' (per-piece sums). Stored per row: tag t_i (secret relabelling of the piece id, in the clear) and
e_i = f(u_i) + k_i mod 2^64 with k_i a row-id-keyed PRF mask. Server: per-tag sums over a row-id range.
Measured: exactness, what the tag reveals, client work and storage, and the no-known-row verifier (small-value test)."""
import time, numpy as np, pandas as pd
from skas import prf
M64 = np.uint64
df = pd.read_pickle("data/retail_clean.pkl").sample(200000, random_state=1).sort_index().reset_index(drop=True)
u = np.round(df.Quantity * df.Price * 1000).astype("int64").to_numpy(); n = len(u)
SEED, WRONG = b"e9b", b"e9b-wrong"
P = 8
br = np.unique(np.quantile(u, np.linspace(0, 1, P + 1)).astype(np.int64)); br[0] -= 1; br[-1] += 1; P = len(br) - 1
slope = np.arange(1, P + 1, dtype=np.int64); off = np.zeros(P, dtype=np.int64)
for p in range(1, P): off[p] = off[p - 1] + slope[p - 1] * (br[p] - br[p - 1])
piece = np.clip(np.searchsorted(br, u, side="right") - 1, 0, P - 1)
f = slope[piece] * (u - br[piece]) + off[piece]
perm = np.random.default_rng(7).permutation(P)         # secret relabelling (in the real scheme keyed by the seed)
tag = perm[piece].astype(np.uint8)
rid = np.arange(n, dtype=np.uint64)
k = prf.mask(SEED, "Amount", n, 64, rid)
e = f.astype(np.uint64) + k                              # uint64 wraps mod 2^64
lo, hi = 1000, 150000
# ---- server: per-tag sums
t0 = time.time()
S = {t: int(e[lo:hi][tag[lo:hi] == t].sum(dtype=np.uint64)) for t in range(P)}; cnt = {t: int((tag[lo:hi] == t).sum()) for t in range(P)}
t_server = time.time() - t0
# ---- client: needs the mask sum over the rows of each tag in the range (no telescoping possible for a subset)
t0 = time.time()
km = prf.mask(SEED, "Amount", hi - lo, 64, rid[lo:hi]); t_client = time.time() - t0
inv = np.argsort(perm)                                    # tag -> piece
total = 0
for t in range(P):
    p = int(inv[t]); sel = tag[lo:hi] == t
    ms = int(km[sel].sum(dtype=np.uint64)); Ft = (S[t] - ms) % (1 << 64)         # = sum f(u) over rows in the piece
    total += (Ft - int(off[p]) * cnt[t]) // int(slope[p]) + int(br[p]) * cnt[t]
exact = bool(total == int(u[lo:hi].sum()))
# ---- what the tag reveals
pt = np.bincount(tag, minlength=P) / n; H = float(-(pt[pt > 0] * np.log2(pt[pt > 0])).sum())
qb = pd.qcut(df.Quantity.rank(method="first"), 8, labels=False).to_numpy()
ct = pd.crosstab(piece, qb).to_numpy() / n; pi, pj = ct.sum(1, keepdims=True), ct.sum(0, keepdims=True)
mi = float(np.nansum(ct * np.log2(ct / (pi * pj + 1e-300) + 1e-300)))
# ---- no-known-row verifier: right seed decodes e to a small number, wrong seed to a uniform 64-bit number
fmax = int(f.max())
dec_r = e - k; dec_w = e - prf.mask(WRONG, "Amount", n, 64, rid)
ok_r = float((dec_r <= np.uint64(fmax)).mean()); ok_w = float((dec_w <= np.uint64(fmax)).mean())
bits_needed = int(np.ceil(np.log2(float(f[:200000].max()) * n + 1)))
res = dict(pieces=P, exact_sum=exact, tag_entropy_bits=round(H, 3), tag_vs_quantity_octile_MI_bits=round(mi, 3),
           stored_bytes_per_row_A=8, stored_bytes_per_row_Bprime=9, server_secs=round(t_server, 4),
           client_prf_calls_A=2, client_prf_calls_Bprime=hi - lo, client_secs_Bprime=round(t_client, 4),
           right_seed_small_share=ok_r, wrong_seed_small_share=ok_w, per_row_false_accept_bound=fmax / 2.0**64,
           min_modulus_bits_for_full_sum=bits_needed, per_row_false_accept_at_min_modulus=fmax / 2.0**bits_needed)
R = pd.DataFrame([res]); print(R.T.to_string()); R.to_csv("results/e9b_per_piece_sum.csv", index=False)
