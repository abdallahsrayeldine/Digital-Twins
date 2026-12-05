# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E15: why does the Column Finder pick the eq tag column on TPC-H (20/20) and not on Retail (0/40)? (user 21 Nov: 'investigate the cause first')
Same signature and distance as E1i / E14 (log distinct count + top-100 sorted frequency fractions; nearest candidate to the auxiliary-data signature of the plaintext attribute),
evaluated on both datasets with the same code. Variants:
  naive      = distance as in E1i/E14
  d_only     = only the |log distinct| term
  p_only     = only the top-100 profile term
  informed   = attacker knows the (public) design parameter b = buckets per value: expected tag signature built from the aux counts
               (distinct = b * d_aux, counts c/b repeated b times)
  b sweep    = naive and informed with b in {1,2,4,8,16}
  matched    = naive and informed, with M tag-profile-matched covers added (cover = the tag column recomputed on a row-permuted copy of the plaintext column:
               same frequency profile, independent of the data), M in {0,3,9,18}
Usage: PYTHONPATH=. python3 experiments/e15_tag_finder.py <tpch|retail> [reps]"""
import sys, warnings, numpy as np, pandas as pd
from scipy.stats import rankdata
from skas import families as F
from skas.encoders import RankDTE
warnings.filterwarnings("ignore")
U64 = np.uint64; name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10
if name == "retail":
    df = pd.read_pickle("data/retail_clean.pkl"); n = len(df); code = pd.factorize(df.StockCode)[0].astype("int64"); entcol = df["Customer ID"].to_numpy()
    d = df.InvoiceDate; ordc = {"Invoice": df.Invoice.to_numpy(), "InvoiceDate": d.to_numpy(), "Country": df.Country.to_numpy(), "hour": d.dt.hour.to_numpy(), "weekday": d.dt.weekday.to_numpy(), "month": d.dt.month.to_numpy(), "row_id": np.arange(n)}
else:
    from experiments.g_run import DATASETS
    cfg = DATASETS["tpch"]; df = pd.read_pickle(cfg["path"]).reset_index(drop=True); n = len(df); EQ, SUMC = "l_partkey", "l_extendedprice"; code = pd.factorize(df[EQ])[0].astype("int64"); entcol = df[cfg["entity"]].to_numpy()
    ordc = {c: df[c].to_numpy() for c in df.columns if c != EQ and c not in cfg["sens"] and c != SUMC}
rid = np.arange(n, dtype=U64)
def sigc(c, T=100):
    c = np.sort(np.asarray(c, dtype=float))[::-1]; f = np.zeros(T); k = min(T, len(c)); f[:k] = c[:k] / c.sum(); return np.log(len(c)), f
def sig(x): return sigc(pd.Series(x).value_counts().to_numpy())
def expected(Ahat_counts, b): return sigc(np.repeat(np.asarray(Ahat_counts, dtype=float) / b, b))
dists = dict(naive=lambda x, y: abs(x[0] - y[0]) + np.abs(x[1] - y[1]).sum(), d_only=lambda x, y: abs(x[0] - y[0]), p_only=lambda x, y: np.abs(x[1] - y[1]).sum())
out = []; detail = []
for r in range(R):
    g = np.random.default_rng(70000 + r); ee = pd.unique(entcol); g.shuffle(ee); mask = np.isin(entcol, ee[: len(ee) // 2]); Ah = code[mask]; aux_counts = pd.Series(Ah).value_counts().to_numpy()
    base = {k: sig(v) for k, v in ordc.items()}
    for j in range(18): base[f"cover_row{j}"] = sig(g.integers(0, 2048, size=n))
    for b in [1, 2, 4, 8, 16]:
        dte = RankDTE(33).fit(code); tag, _, _ = F.eq_split(code, f"seed-e15-{r}".encode(), "EqId", dte, np.random.default_rng(r), b, rid)
        for M in ([0, 3, 9, 18] if b == 4 else [0]):
            cand = dict(base); cand["TAG"] = sig(tag)
            for j in range(M):
                perm = np.random.default_rng(900 + 31 * r + j).permutation(code); dte2 = RankDTE(33).fit(perm); t2, _, _ = F.eq_split(perm, f"cov-e15-{r}-{j}".encode(), "EqId", dte2, np.random.default_rng(500 + j), b, rid); cand[f"matched{j}"] = sig(t2)
            for fname, aux_sig in [("naive", sig(Ah)), ("informed", expected(aux_counts, b))]:
                for dn, dfun in dists.items():
                    if fname == "informed" and dn != "naive": continue
                    ds = {k: float(dfun(aux_sig, v)) for k, v in cand.items()}; best = min(ds, key=ds.get)
                    rk = float(rankdata(list(ds.values()))[list(ds).index("TAG")])
                    out.append(dict(dataset=name, rep=r, b=b, M=M, finder=fname, dist=dn, hit=best == "TAG", best=best, rank_tag=rk, n_cand=len(ds), d_tag=ds["TAG"], d_best_other=min(v for k, v in ds.items() if k != "TAG")))
    print(r, flush=True)
O = pd.DataFrame(out); O.to_csv(f"results/e15_tag_finder_{name}.csv", index=False)
S = O.groupby(["finder", "dist", "b", "M"]).agg(hit=("hit", "mean"), rank_tag=("rank_tag", "mean"), n_cand=("n_cand", "first"), d_tag=("d_tag", "mean"), d_other=("d_best_other", "mean")).round(3)
S["chance"] = (1 / S.n_cand).round(3); print(S.to_string())
