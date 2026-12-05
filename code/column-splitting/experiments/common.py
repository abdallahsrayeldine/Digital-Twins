# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Shared settings for the E6 family. DTE_KIND = exact | rank | cond (D12 chained conditional encoder)."""
import os, numpy as np, pandas as pd
KIND = os.environ.get("DTE_KIND", "exact"); MS = int(os.environ.get("MIN_SUPPORT", 30)); MD = int(os.environ.get("MIN_DISTINCT", 2))
TAG = os.environ.get("TAG", "")
SUF = ("" if KIND == "exact" else "_" + KIND) + (f"_{TAG}" if TAG else "")
COND = {"Quantity": [("StockCode",), ()], "Price": [("StockCode", "Quantity"), ("StockCode",), ()],
        "Customer ID": [("Country", "inv_size"), ("Country",), ()]}
COND2 = {"Quantity": [("StockCode",), ()],
         "Price": [("StockCode", "Quantity"), ("StockCode", "Quantity:q4"), ("StockCode", "Quantity:log2"), ("StockCode", "Quantity:lg3"), ("StockCode",), ("Quantity:q4",), ("Quantity:log2",), ("Quantity:lg3",), ()],
         "Customer ID": [("Country", "inv_size"), ("Country",), ()]}
if os.environ.get("COND_SET") == "2": COND = COND2
def add_derived(df):
    df = df.copy(); df["inv_size"] = np.minimum(np.floor(np.log2(df.groupby("Invoice")["Invoice"].transform("size"))), 7).astype(int); return df
def kw():
    """keyword arguments for split_relation"""
    vo = os.environ.get("VALUE_ORDER", "random")                       # D18: "random" = secret random value order in the table
    if KIND == "cond": return dict(dte_kind="rank", conditions=COND, min_support=MS, min_distinct=MD, value_order=vo)
    return dict(dte_kind=KIND, value_order=vo)


def locate_interval(d, eg, v):
    """Interval [lo, hi) (as Z_M positions) of value v inside effective group eg of a CondRankDTE table.
    Order-free: works for sorted and random value order (the table entries are in position order, so
    the codes inside a group are NOT ascending under D18; index through argsort of the key)."""
    import numpy as np
    code_t = np.searchsorted(d.values, d.T_val)
    gent = np.minimum((d.T_up - 1) // d.M, d.n_groups - 1)
    key_t = gent * (len(d.values) + 1) + code_t
    o = np.argsort(key_t, kind="stable"); ks = key_t[o]
    cv = np.searchsorted(d.values, v)
    pres = (cv < len(d.values)) & (d.values[np.minimum(cv, len(d.values) - 1)] == v) & (eg >= 0)
    key = eg * (len(d.values) + 1) + cv
    p = np.minimum(np.searchsorted(ks, key), len(ks) - 1); ok = pres & (ks[p] == key); j = o[p]
    hi = d.T_up[j] - eg * d.M
    lo = np.where((j > 0) & (gent[np.maximum(j - 1, 0)] == gent[j]), d.T_up[np.maximum(j - 1, 0)] - eg * d.M, 0)
    return lo, hi, ok
