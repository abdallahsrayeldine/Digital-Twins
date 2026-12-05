# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E18: can a thief WITHOUT the value table confirm a guessed seed from ONE split attribute and one readable column?

For every row-level split attribute and every readable column: chi-square test of independence between the
seed-space value (16 equal bins) and the column (its 15 most frequent values and "other"), for the true seed and
for W wrong seeds. Encoder conditions are those of the main battery (fixed for Retail, the decision rule otherwise).
A column "confirms" when the true seed scores above every wrong seed in every repetition.
Usage: PYTHONPATH=. python experiments/e18_readable_column.py <dataset> [reps] [wrong seeds]
"""
import sys
import numpy as np
import pandas as pd
from skas.relation import split_relation
from skas.attack import seedspace
from experiments.g_run import DATASETS, choose_conditions, MIN_SUPPORT, MIN_DISTINCT
from experiments.layout import LAYOUT


def categories(col):
    k = pd.factorize(col.astype(str))[0]
    top = pd.Series(k).value_counts().index[:15]
    m = np.full(k.max() + 1, 15)
    for i, v in enumerate(top):
        m[v] = i
    return pd.factorize(m[k])[0]


def chi_square(s, size, x):
    q = np.minimum((s.astype(np.float64) / size * 16).astype(int), 15)
    t = np.zeros((16, x.max() + 1))
    np.add.at(t, (q, x), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(((t - e) ** 2 / np.maximum(e, 1e-9)).sum())


def main():
    name = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    wrong = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    cfg = DATASETS[name]
    sens, ctx, ent = cfg["sens"], cfg["context"], cfg["entity"]
    df = pd.read_pickle(cfg["path"]).reset_index(drop=True)
    n = len(df)
    ents = df[ent].unique()
    np.random.default_rng(11).shuffle(ents)
    half = set(ents[: len(ents) // 2])
    conds = cfg["fixed"] if cfg.get("fixed") else choose_conditions(df, cfg, df[ent].isin(half).to_numpy(), verbose=False)[0]
    readable = [c for c in df.columns if c not in sens and 1 < df[c].nunique() < n // 20]
    cats = {c: categories(df[c]) for c in readable}
    rows = []
    for r in range(reps):
        seed = f"e18-{name}-{r}".encode()
        stored, admin = split_relation(df, {c: LAYOUT for c in sens}, seed, rng_seed=100 + r, bits=33, context=ctx,
                                       dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT,
                                       min_distinct=MIN_DISTINCT, value_order="random")
        for a in (c for c in sens if c not in ctx):
            size = admin.dte[a].M
            s = seedspace(stored, admin, seed, a, per_context=True)[0]
            true = {c: chi_square(s, size, cats[c]) for c in readable}
            others = [seedspace(stored, admin, f"e18wrong-{r}-{w}".encode(), a, per_context=True)[0] for w in range(wrong)]
            for c in readable:
                v = np.array([chi_square(o, size, cats[c]) for o in others])
                conditioned = any(c in str(k) for k in conds.get(a, []))
                rows.append(dict(dataset=name, rep=r, secret=a, readable=c, in_conditions=conditioned, true=true[c],
                                 wrong_median=float(np.median(v)), wrong_max=float(v.max()),
                                 wrong_ge_true=int((v >= true[c]).sum())))
        print("rep", r, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"results/e18_{name}_raw.csv", index=False)
    out = []
    for a, g in d.groupby("secret", sort=False):
        per = g.groupby("readable").agg(wrong_ge_true=("wrong_ge_true", "sum"), true=("true", "mean"),
                                        wrong_max=("wrong_max", "mean"))
        conf = per[per.wrong_ge_true == 0]
        ratio = (per.true / per.wrong_max)
        best = ratio.idxmax()
        out.append(dict(dataset=name, secret=a, reps=reps, wrong_seeds=wrong, readable_columns=len(per),
                        confirming_columns=len(conf), strongest_column=best, true_chi2=round(per.true[best], 1),
                        wrong_max_chi2=round(per.wrong_max[best], 1)))
    summary = pd.DataFrame(out)
    summary.to_csv(f"results/e18_{name}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
