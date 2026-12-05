# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""First look at E1: do stored share columns look different from ordinary columns?
Statistic: Kolmogorov-Smirnov distance of the min-max scaled column from Uniform(0,1).
Real business columns are far from uniform; random shares are not.
"""
import numpy as np, pandas as pd
from scipy import stats
from skas.relation import split_relation
df = pd.read_pickle("data/retail_clean.pkl")
st, ad = split_relation(df, {"Quantity": "so", "Price": "so", "Customer ID": "so"}, b"admin-seed-E1", scale={"Price": 1000})
num = pd.DataFrame({
    "InvoiceNo(real)": pd.to_numeric(st["Invoice"].astype(str).str.extract(r"(\d+)")[0]),
    "InvoiceDate(real)": st["InvoiceDate"].astype("int64"),
})
shares = [n for col in ad.names for n in ad.names[col]]
for n in shares: num[n + "(share)"] = st[n].astype("float64")
rows = []
for c in num:
    x = num[c].to_numpy(float); x = (x - x.min()) / (x.max() - x.min())
    rows.append({"column": c, "ks_from_uniform": stats.kstest(x[:200000], "uniform").statistic})
out = pd.DataFrame(rows).sort_values("ks_from_uniform"); print(out.to_string(index=False))
out.to_csv("results/e1_quick_uniformity.csv", index=False)
