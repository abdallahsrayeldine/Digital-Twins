# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E8 (plan item F): cost of the final design on the full cleaned relation (805,549 lines). Measured: stored bytes per row (columns at their natural
widths: 11-bit chunks as uint16, 33-bit values as uint64, tag as uint32, 64-bit as uint64, row_id as int64) with and without the covers;
client-side table sizes (arrays that must be kept with the seed, D8); split and reconstruct time per 100k rows (fitting included in split);
server-side query cost for a sum over a row-id range and an equality lookup, against the same query on the plaintext column.
Timings come from one machine with other jobs possibly running (2 cores): quote as indicative, not as a benchmark."""
import time, numpy as np, pandas as pd
from skas import prf, families as F
from skas.relation import split_relation, reconstruct_relation
from experiments.common import COND2, add_derived
from experiments.layout import LAYOUT, PIECES, PIECE_BITS, SQL_BYTES
df = add_derived(pd.read_pickle("data/retail_clean.pkl")).reset_index(drop=True); n = len(df); df["Amount"] = np.round(df.Quantity * df.Price * 1000).astype("int64"); df["StockId"] = pd.factorize(df.StockCode)[0].astype("int64")
SPREAD = ["Quantity", "Price", "Customer ID"]; schema = {**{c: LAYOUT for c in SPREAD}, "StockId": "eq", "Amount": "sum"}
kw = dict(scale={"Price": 1000}, bits=33, context={"Customer ID": "Invoice"}, dte_kind="rank", conditions=COND2, min_support=5, min_distinct=1)
t0 = time.perf_counter(); st, ad = split_relation(df, schema, b"e8-honey", rng_seed=1, aux_seed=b"e8-aux", **kw); t_split = time.perf_counter() - t0
t0 = time.perf_counter(); back = reconstruct_relation(st, ad, b"e8-honey", aux_seed=b"e8-aux"); t_rec = time.perf_counter() - t0
ok = bool((back.sort_values("row_id").Amount.to_numpy() == df.Amount.to_numpy()).all())
rows = []
def rec(item, bytes_per_row, note=""): rows.append(dict(item=item, bytes_per_row=bytes_per_row, note=note))
# plaintext original columns (natural widths): Quantity int32, Price float64, Customer ID int32, StockId int32, Amount int64
plain = 4 + 8 + 4 + 4 + 8; rec("plaintext columns replaced (Quantity, Price, Customer ID, StockId, Amount)", plain, "int32, float64, int32, int32, int64")
spread_b = len(SPREAD) * PIECES * SQL_BYTES; rec(f"spread shares: Quantity, Price, Customer ID ({PIECES} column(s) x {PIECE_BITS} bits, {SQL_BYTES} bytes each)", spread_b)
eq_b = 4 + 8 + 8; rec("eq family: tag (uint32) + 2 shares (33-bit in uint64)", eq_b); sum_b = 16; rec("sum family: 2 x uint64", sum_b)
core = spread_b + eq_b + sum_b + 8; rec("row_id (int64)", 8)
covers = (18 + 3) * SQL_BYTES + 2 * 8 + 2 * 8; rec(f"covers: 18 row + 3 context ({SQL_BYTES} bytes each) + 2 wide 33-bit + 2 wide 64-bit", covers)
rec("TOTAL with split, without covers", core, f"{core / plain:.2f}x the replaced plaintext"); rec("TOTAL with split and all covers", core + covers, f"{(core + covers) / plain:.2f}x the replaced plaintext")
# client-side table sizes
for c in SPREAD:
    d = ad.dte[c]; sz = sum(getattr(d, a).nbytes for a in ("T_up", "T_val", "values") if hasattr(d, a)); lv = sum(int(getattr(x, "memory_usage", lambda deep=True: 0)(deep=True)) for x in d.level_index if x is not None)
    rows.append(dict(item=f"client table {c}", bytes_per_row=np.nan, note=f"{len(d.T_up):,} intervals in {d.n_groups:,} groups; arrays {sz / 1e6:.1f} MB; group indexes {lv / 1e6:.1f} MB; distinct values {len(d.values):,}"))
# timing per 100k rows
rows.append(dict(item="split time per 100k rows (fit + encode + mask)", bytes_per_row=np.nan, note=f"{t_split / (n / 1e5):.1f} s (total {t_split:.0f} s for {n:,} rows)"))
rows.append(dict(item="reconstruct time per 100k rows (all five attributes)", bytes_per_row=np.nan, note=f"{t_rec / (n / 1e5):.1f} s (total {t_rec:.0f} s); roundtrip exact: {ok}"))
# server-side queries
rid = np.arange(n, dtype=np.uint64); amt = df.Amount.to_numpy(); lo, hi = 1000, 101000; c1, c2 = st[ad.names["Amount"][0]].to_numpy(dtype=np.uint64), st[ad.names["Amount"][1]].to_numpy(dtype=np.uint64)
def timeit(fn, reps=50):
    t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps * 1000
rows.append(dict(item="sum over 100k rows: server on masked shares vs plaintext", bytes_per_row=np.nan, note=f"server {timeit(lambda: (c1[lo:hi].sum(dtype=np.uint64), c2[lo:hi].sum(dtype=np.uint64))):.2f} ms vs plaintext {timeit(lambda: amt[lo:hi].sum()):.2f} ms; client: 2 PRF calls"))
tag = st[ad.names["StockId"][0]].to_numpy(); code = int(np.searchsorted(ad.dte["StockId"].values, 5))
tags = np.array(sorted(F.eq_tags_for_value(5, b"e8-aux", "StockId", ad.dte["StockId"])), dtype=tag.dtype)
rows.append(dict(item="equality lookup (full scan): tag column vs plaintext", bytes_per_row=np.nan, note=f"server {timeit(lambda: np.isin(tag, tags).sum(), 10):.2f} ms (4 tags per value) vs plaintext {timeit(lambda: (df.StockId.to_numpy() == 5).sum(), 10):.2f} ms"))
O = pd.DataFrame(rows); pd.set_option("display.max_colwidth", 200); print(O.to_string(index=False)); O.to_csv("results/e8_cost.csv", index=False)
