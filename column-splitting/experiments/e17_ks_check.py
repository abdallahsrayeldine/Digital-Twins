# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E17: fresh-seed repetition of the table-free KS tests (true vs wrong seeds), per secret attribute (one value per context for context-keyed attributes).
Purpose: check whether the Diabetes diag_1 KS deviation of the first battery (AUC 0.31, p=0.005) reproduces on a new seed base (Proposition 2 predicts equal distributions).
Usage: PYTHONPATH=. python3 experiments/e17_ks_check.py <dataset> [reps] [wrong seeds] [seed base]"""
import sys, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from skas.relation import split_relation
from skas.attack import seedspace
from experiments.g_run import DATASETS, choose_conditions, MIN_SUPPORT, MIN_DISTINCT, ks_scaled
from experiments.layout import LAYOUT
name = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 20; W = int(sys.argv[3]) if len(sys.argv) > 3 else 10; base = int(sys.argv[4]) if len(sys.argv) > 4 else 9000
cfg = DATASETS[name]; sens = cfg["sens"]; ctx = cfg["context"]; ent = cfg["entity"]; df = pd.read_pickle(cfg["path"]).reset_index(drop=True)
ents = df[ent].unique(); rg = np.random.default_rng(11); rg.shuffle(ents); half = set(ents[: len(ents) // 2])
conds = cfg["fixed"] if cfg.get("fixed") else choose_conditions(df, cfg, df[ent].isin(half).to_numpy(), verbose=False)[0]
KW = dict(bits=33, context=ctx, dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT, min_distinct=MIN_DISTINCT, value_order="random"); rows = []
for r in range(R):
    seed = f"e17-{name}-{base + r}".encode(); st, ad = split_relation(df, {c: LAYOUT for c in sens}, seed, rng_seed=base + r, **KW)
    for tag, sd in [("true", seed)] + [(f"w{w}", f"e17w-{base + r}-{w}".encode()) for w in range(W)]:
        for c in sens:
            s, first = seedspace(st, ad, sd, c, per_context=True); rows.append(dict(rep=r, kind="true" if tag == "true" else "wrong", attr=c, ks=ks_scaled(s[first] if c in ctx else s, ad.dte[c].M)))
    print(r, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"results/e17_{name}_raw.csv", index=False); out = []
for c, g in D.groupby("attr"):
    t = g[g.kind == "true"].ks.to_numpy(); w = g[g.kind == "wrong"].ks.to_numpy(); auc = float((t[:, None] > w[None, :]).mean()); out.append(dict(dataset=name, attr=c, auc_true_larger=round(auc, 3), mean_true=round(t.mean(), 3), mean_wrong=round(w.mean(), 3), p=float(mannwhitneyu(t, w).pvalue)))
O = pd.DataFrame(out); O.to_csv(f"results/e17_{name}_summary.csv", index=False); print(O.to_string(index=False))
