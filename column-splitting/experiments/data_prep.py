# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Load and clean Online Retail II (writes data/retail_clean.pkl and data/retail_g.pkl) and print the row, customer and invoice counts."""
import sys
import pandas as pd

RAW = "data/online_retail_II.xlsx"


def load_clean(path=RAW):
    x = pd.ExcelFile(path)
    df = pd.concat([x.parse(s) for s in x.sheet_names], ignore_index=True)
    raw_rows = len(df)
    df = df.dropna(subset=["Customer ID"])
    df = df[~df["Invoice"].astype(str).str.startswith("C")]     # cancellations
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df["Customer ID"] = df["Customer ID"].astype("int64")
    df = df.reset_index(drop=True)
    stats = {"raw_rows": raw_rows, "clean_rows": len(df),
             "customers": int(df["Customer ID"].nunique()),
             "invoices": int(df["Invoice"].nunique()),
             "distinct_prices": int(df["Price"].nunique()),
             "distinct_quantities": int(df["Quantity"].nunique())}
    return df, stats


if __name__ == "__main__":
    df, st = load_clean()
    print(st)
    df.to_pickle("data/retail_clean.pkl")
    # table used by the generic battery (g_run.py): prices in thousandths as integers, plus the invoice-size bucket
    from experiments.common import add_derived
    g = add_derived(df).reset_index(drop=True); g["Price"] = (g["Price"] * 1000).round().astype("int64")
    g.to_pickle("data/retail_g.pkl")
