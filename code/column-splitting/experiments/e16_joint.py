# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E16: how strong is the joint-structure cue between two row-level secrets, seen by a table-free attacker?
Per repetition (fresh seed): seed-space values of the true seed and W wrong seeds; statistics: signed Spearman, |Spearman|, and a 16x16 binned chi-square test of independence.
p-values under independence: |rho|*sqrt(n-1) against the half-normal; chi-square against chi2(225). 'seeds left at 30 bits' = 2^30 * p (a seed passes the attacker's test when p is at most the true seed's p)
Usage: PYTHONPATH=. python3 experiments/e16_joint.py <dataset> [reps] [wrong seeds]"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr, chi2, norm
from skas.relation import split_relation
from skas.attack import seedspace
from experiments.g_run import DATASETS, choose_conditions, MIN_SUPPORT, MIN_DISTINCT
from experiments.layout import LAYOUT
name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10; W = int(sys.argv[3]) if len(sys.argv) > 3 else 20
cfg = DATASETS[name]; sens = cfg["sens"]; ctx = cfg["context"]; ent = cfg["entity"]; df = pd.read_pickle(cfg["path"]).reset_index(drop=True); n = len(df)
rowsens = [c for c in sens if c not in ctx]; a, b = rowsens[0], rowsens[1]
ents = df[ent].unique(); rg = np.random.default_rng(11); rg.shuffle(ents); half = set(ents[: len(ents) // 2])
conds = cfg["fixed"] if cfg.get("fixed") else choose_conditions(df, cfg, df[ent].isin(half).to_numpy(), verbose=False)[0]
MODE = sys.argv[4] if len(sys.argv) > 4 else "rule"      # "bin" = post hoc ablation: condition the second row-level secret on the first one in quarter-octave buckets (suffix :q4), with back-off
if MODE == "bin":
    conds = dict(conds); conds[b] = [(a + ":q4",)] + [x for x in conds.get(b, [()]) ]
TAG = name if MODE == "rule" else name + "_bin"
schema = {c: LAYOUT for c in sens}; KW = dict(bits=33, context=ctx, dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT, min_distinct=MIN_DISTINCT, value_order="random")
def stats(sa, sb, M):
    r = spearmanr(sa, sb)[0]; qa = np.minimum((sa.astype(np.float64) / M * 16).astype(int), 15); qb = np.minimum((sb.astype(np.float64) / M * 16).astype(int), 15)
    T = np.zeros((16, 16)); np.add.at(T, (qa, qb), 1); E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum(); x2 = float(((T - E) ** 2 / np.maximum(E, 1e-9)).sum())
    return r, x2
rows = []
for r in range(R):
    seed = f"e16-{name}-{r}".encode(); st, ad = split_relation(df, schema, seed, rng_seed=r, **KW); M = ad.dte[a].M
    for tag, sd in [("true", seed)] + [(f"w{w}", f"e16wrong-{r}-{w}".encode()) for w in range(W)]:
        sa, _ = seedspace(st, ad, sd, a, per_context=True); sb, _ = seedspace(st, ad, sd, b, per_context=True); rho, x2 = stats(sa, sb, M)
        rows.append(dict(rep=r, kind="true" if tag == "true" else "wrong", rho=rho, abs_rho=abs(rho), p_rho=float(2 * norm.sf(abs(rho) * np.sqrt(n - 1))), chi2=x2, p_chi2=float(chi2.sf(x2, 225))))
    print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"results/e16_{TAG}_raw.csv", index=False)
from sklearn.metrics import roc_auc_score
y = (D.kind == "true").astype(int); out = dict(dataset=TAG, n=n, pair=f"{a}|{b}", reps=R)
for k in ["rho", "abs_rho", "chi2"]: out[f"auc_{k}"] = round(float(roc_auc_score(y, D[k])), 3)
T = D[D.kind == "true"]; out["true_abs_rho_mean"] = round(float(T.abs_rho.mean()), 4); out["wrong_abs_rho_mean"] = round(float(D[D.kind == "wrong"].abs_rho.mean()), 4)
out["median_p_rho_true"] = float(T.p_rho.median()); out["median_p_chi2_true"] = float(T.p_chi2.median())
out["median_seeds_left_30bit_rho"] = float(2 ** 30 * T.p_rho.median()); out["median_seeds_left_30bit_chi2"] = float(2 ** 30 * T.p_chi2.median())
out["share_reps_lt1_seed_rho"] = float((2 ** 30 * T.p_rho < 1).mean()); out["share_reps_lt1_seed_chi2"] = float((2 ** 30 * T.p_chi2 < 1).mean())
pd.DataFrame([out]).to_csv(f"results/e16_{TAG}_summary.csv", index=False); print(pd.Series(out).to_string())
