# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Builds the LaTeX table rows (per-dataset summary and joint-structure tables) from results/*.csv, so that every number in the tables is generated, not typed."""
import pandas as pd, numpy as np, os
LABEL = dict(retail="Online Retail II", tpch="TPC-H", diabetes="Diabetes 130-US", olist="Olist", instacart="Instacart", rossmann="Rossmann", homecredit="Home Credit")
ORDER = ["retail", "tpch", "diabetes", "olist", "instacart", "rossmann", "homecredit"]
def fmt(x):
    if x >= 100 or x < 0.01:
        m, e = f"{x:.1e}".split("e"); return f"{float(m):.1f}\\cdot10^{{{int(e)}}}"
    return f"{x:.2g}"
def ex(n):
    s = pd.read_csv(f"results/g_{n}_stealth.csv"); s = s[s.detector.str.contains("LORO")]
    f = lambda task, key: s[(s.task.str.startswith(task)) & (s.detector.str.startswith(key))].iloc[0]
    r = lambda x: f"{x.AUC:.2f} ({x.perm_p05:.2f}--{x.perm_p95:.2f})"
    lr, gb = f("T1 ", "logistic"), f("T1 ", "gradient"); cl, cg = f("T1c", "logistic"), f("T1c", "gradient")
    k = pd.read_csv(f"results/g_{n}_t2_summary.csv"); ks = k[k.test.str.startswith("ks")].AUC.max()
    t3 = pd.read_csv(f"results/g_{n}_t3.csv"); c = pd.read_csv(f"results/g_{n}_cost.csv"); nrow = len(pd.read_pickle({"retail": "data/retail_g.pkl", "tpch": "data/tpch_li.pkl"}.get(n, f"data/{n}.pkl")))
    sl = t3.seeds_left_30bit_k2.median(); slt = fmt(sl)
    return f"{LABEL[n]} & {nrow:,} & {r(lr)} & {r(gb)} & {cl.AUC:.2f} / {cg.AUC:.2f} & {ks:.2f} & ${t3.median_log10_far_row.median():.1f}$ & ${slt}$ & {int(c.bytes_per_row_shares.iloc[0])} \\\\"

def check_fresh():
    """fail if a summary file is older than the raw/feature file it is computed from (this caught a stale TPC-H stealth file)"""
    for n in ORDER:
        for a, b in [(f"results/g_{n}_stealth.csv", f"results/g_{n}_features.csv"), (f"results/g_{n}_t2_summary.csv", f"results/g_{n}_t2_raw.csv")]:
            if os.path.exists(a) and os.path.exists(b) and os.path.getmtime(a) < os.path.getmtime(b): raise SystemExit(f"STALE: {a} is older than {b}; rerun g_run.py {n}")
check_fresh()
rows3 = [ex(n) for n in ORDER if os.path.exists(f"results/g_{n}_stealth.csv")]
open("results/table3_rows.tex", "w").write("\n".join(rows3) + "\n"); print("\n".join(rows3))
def e16(n, tag):
    f = f"results/e16_{tag}_summary.csv"
    if not os.path.exists(f): return None
    s = pd.read_csv(f).iloc[0]; r = pd.read_csv(f"results/e16_{tag}_raw.csv"); m = r.groupby("kind").chi2.median(); return s, m
rows5 = []
for n in ORDER:
    a = e16(n, n); b = e16(n, n + "_bin")
    if a is None: continue
    s, m = a; pair = s["pair"].replace("_", r"\_").replace("|", r" / ")
    bin_ = f"{b[1]['true']:.0f} / {b[1]['wrong']:.0f}" if b else "---"
    sl = s.median_seeds_left_30bit_chi2; slt = "$<10^{-9}$" if sl < 1e-9 else (f"${sl:.1g}$".replace("e+0", r"\cdot10^").replace("e+", r"\cdot10^") if sl >= 1 else f"${sl:.0e}$")
    rows5.append(f"{LABEL[n]} & {pair} & {int(s.reps)} & {m['true']:.0f} / {m['wrong']:.0f} & {s.auc_chi2:.2f} & {slt} & {bin_} \\\\")
open("results/table5_rows.tex", "w").write("\n".join(rows5) + "\n"); print("\n".join(rows5))
