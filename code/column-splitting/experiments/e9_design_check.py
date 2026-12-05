# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E9 design check (sum family). Question: can one stored form give (i) exact server-side range sums, (ii) honey behaviour under a
wrong seed, (iii) small uniform chunks that look like the other share columns? Checked on Quantity and Amount = Quantity*Price (thousandths).
Variant A: unencoded 64-bit shares with telescoping masks (families.sum_split). Variant B: piecewise-linear encoder f (monotone, P pieces,
slope/offset per piece) applied before masking; the server sums masked shares."""
import numpy as np, pandas as pd
from skas import families as F
df = pd.read_pickle("data/retail_clean.pkl").sample(200000, random_state=1).sort_index().reset_index(drop=True)
amount = np.round(df.Quantity * df.Price * 1000).astype("int64").to_numpy(); n = len(amount); SEED = b"e9"; WRONG = b"e9-wrong"; rng = np.random.default_rng(0)
out = []
# ---- Variant A
c1, c2 = F.sum_split(amount, SEED, "Amount", rng)
lo, hi = 1000, 150000; ans = F.server_range_sum(c1, c2, lo, hi); right = F.sum_query(ans, SEED, "Amount", lo, hi); wrong = F.sum_query(ans, WRONG, "Amount", lo, hi)
dec_wrong = F.sum_reconstruct(c1, c2, WRONG, "Amount")
out.append(dict(variant="A unencoded", exact_range_sum=bool(right == amount[lo:hi].sum()), wrong_seed_range_sum_vs_true=f"{wrong / amount[lo:hi].sum():.3g}x",
                wrong_seed_row_values_share_in_true_range=round(float(((dec_wrong >= amount.min()) & (dec_wrong <= amount.max())).mean()), 6),
                stored_distinct_per_column=int(len(np.unique(c1))), chunk_bits=64))
# ---- Variant B: piecewise-linear encoder with P pieces on quantile breaks
P = 8; br = np.quantile(amount, np.linspace(0, 1, P + 1)); br[0] -= 1; br[-1] += 1; br = np.unique(br.astype(np.int64)); P = len(br) - 1
slope = np.arange(1, P + 1)                      # distinct integer slope per piece (invertible, monotone)
off = np.zeros(P, dtype=np.int64)
for p in range(1, P): off[p] = off[p - 1] + slope[p - 1] * (br[p] - br[p - 1]) - slope[p] * 0   # continuity at breaks
piece = np.searchsorted(br, amount, side="right") - 1; piece = np.clip(piece, 0, P - 1)
enc = slope[piece] * (amount - br[piece]) + off[piece]
S_true = enc[lo:hi].sum(); S_naive = None
# the server cannot form sum f(u_i) from sum u_i: show the gap between f(sum u) (what a linear map would give) and sum f(u)
fsum = slope[np.clip(np.searchsorted(br, amount[lo:hi].sum(), side="right") - 1, 0, P - 1)] * 0
lin_pred = int(slope.mean() * amount[lo:hi].sum())
out.append(dict(variant="B piecewise-linear", exact_range_sum="only with piece ids in the clear (per-piece sums), otherwise no",
                sum_f_of_values=int(S_true), f_of_sum_if_linear_guess=lin_pred, relative_error_of_linear_guess=f"{abs(lin_pred - S_true) / S_true:.3g}",
                pieces=P, chunk_bits=64))
# counterexample with two values in different pieces
u1, u2 = int(br[1]) - 1, int(br[-2]) + 1
f = lambda u: int(slope[np.clip(np.searchsorted(br, u, side="right") - 1, 0, P - 1)] * (u - br[np.clip(np.searchsorted(br, u, side="right") - 1, 0, P - 1)]) + off[np.clip(np.searchsorted(br, u, side="right") - 1, 0, P - 1)])
out.append(dict(variant="B counterexample", values=f"{u1}, {u2}", f_u1_plus_f_u2=f(u1) + f(u2), f_of_sum=f(u1 + u2), equal=(f(u1) + f(u2) == f(u1 + u2))))
O = pd.DataFrame(out); print(O.T.to_string()); O.to_csv("results/e9_design_check.csv", index=False)
