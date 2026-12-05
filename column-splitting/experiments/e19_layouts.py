# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""E19: three share columns against ONE masked column carrying the SAME secret value table.

Both layouts use the same encoder, conditions, key and non-PRF randomness, so they differ only in how the
33-bit seed-space value is stored: three masked 11-bit chunks (spread3) or one masked 33-bit column (spread1).

Part "attack": a thief without the value table who does NOT know which stored column belongs to which attribute.
For a guessed seed and a row-level secret, every stored column (except the row id), among them K=18+3 cover
columns of the layout's own width, is unmasked as that secret's TOP piece (chunk 2 of 3, or the single column).
Its top four bits (16 bins) are tested against every readable column (15 most frequent values and "other").
The score of a seed is the largest standardised chi-square over all (stored column, readable column) pairs.
A repetition "confirms" when the true seed scores above all wrong seeds.

Part "hide": the column finder of e12 (auxiliary marginal signatures from the other half of the entities), the
detectors of the main battery (row shares against row covers; protected-and-cover columns against ordinary
columns), and bytes and split time.

Usage: PYTHONPATH=. python experiments/e19_layouts.py <dataset> attack [reps] [wrong seeds]
       PYTHONPATH=. python experiments/e19_layouts.py <dataset> hide [reps]
       PYTHONPATH=. python experiments/e19_layouts.py <dataset> finder [reps]     (the column finder of "hide" alone)
"""
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from skas import prf
from skas.prf import U64
from skas.relation import split_relation, reconstruct_relation, ctx_ids
from skas.attack import seedspace
from experiments.g_run import DATASETS, choose_conditions, features, codes, FEATS, MIN_SUPPORT, MIN_DISTINCT
from experiments.e18_readable_column import categories

LAYOUTS = ("spread3", "spread1")
K_ROW, K_CTX = 18, 3


def load(name):
    cfg = DATASETS[name]
    df = pd.read_pickle(cfg["path"]).reset_index(drop=True)
    ents = df[cfg["entity"]].unique()
    np.random.default_rng(11).shuffle(ents)
    half = set(ents[: len(ents) // 2])
    aux = df[cfg["entity"]].isin(half).to_numpy()
    conds = cfg["fixed"] if cfg.get("fixed") else choose_conditions(df, cfg, aux, verbose=False)[0]
    return cfg, df, aux, conds


def split(df, cfg, conds, layout, seed, rng_seed):
    return split_relation(df, {c: layout for c in cfg["sens"]}, seed, rng_seed=rng_seed, bits=33,
                          context=cfg["context"], dte_kind="rank", conditions=conds, min_support=MIN_SUPPORT,
                          min_distinct=MIN_DISTINCT, value_order="random")


def width(layout):
    return 33 // int(layout[6:])


def covers(stored, cfg, layout, rng):
    """cover columns with the same width as the layout's stored columns"""
    n, hi = len(stored), 1 << width(layout)
    ctxcodes = codes(stored[list(cfg["context"].values())[0]].to_numpy())
    out = {f"cover_row{j}": rng.integers(0, hi, size=n) for j in range(K_ROW)}
    for j in range(K_CTX):
        out[f"cover_ctx{j}"] = rng.integers(0, hi, size=ctxcodes.max() + 1)[ctxcodes]
    return out, ctxcodes


def as_u64(x):
    x = np.asarray(x)
    if x.dtype.kind not in "iu":
        x = codes(x)
    return x.astype(np.int64).view(U64)


def wh_score(table):
    """chi-square of independence, standardised (Wilson-Hilferty) so that columns with different df compare"""
    t = table[table.sum(1) > 0][:, table.sum(0) > 0]
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    x2 = float(((t - e) ** 2 / e).sum())
    dof = (t.shape[0] - 1) * (t.shape[1] - 1)
    if dof == 0:
        return 0.0
    return float(((x2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / np.sqrt(2 / (9 * dof)))


def attack(name, reps, wrong):
    cfg, df, aux, conds = load(name)
    n = len(df)
    sens, ctx = cfg["sens"], cfg["context"]
    readable = [c for c in df.columns if c not in sens and 1 < df[c].nunique() < n // 20]
    cats = {c: categories(df[c]) for c in readable}
    ncat = {c: int(v.max()) + 1 for c, v in cats.items()}
    rows, checks = [], []
    t0 = time.time()
    for r in range(reps):
        seed = f"e18-{name}-{r}".encode()                  # same key and randomness as e18
        made = {lay: split(df, cfg, conds, lay, seed, 100 + r) for lay in LAYOUTS}
        for a in sens:
            s3 = seedspace(*made["spread3"], seed, a, per_context=False)[0]
            s1 = seedspace(*made["spread1"], seed, a, per_context=False)[0]
            checks.append(dict(dataset=name, rep=r, attr=a, same_seedspace=bool(np.array_equal(s3, s1))))
        for lay in LAYOUTS:
            stored, admin = made[lay]
            back = reconstruct_relation(stored, admin, seed)
            checks.append(dict(dataset=name, rep=r, attr=f"rejoin:{lay}",
                               same_seedspace=all(np.array_equal(back[c].to_numpy(), df[c].to_numpy()) for c in sens)))
            w = width(lay)
            top = int(lay[6:]) - 1
            cov, _ = covers(stored, cfg, lay, np.random.default_rng(900 + r))
            cand = {c: as_u64(stored[c]) for c in stored.columns if c != admin.row_id}
            cand.update({c: as_u64(v) for c, v in cov.items()})
            rid = stored[admin.row_id].to_numpy().astype(U64)
            for a in (c for c in sens if c not in ctx):
                right = admin.names[a][top]
                seeds = [("true", seed)] + [(f"w{i}", f"e19wrong-{r}-{i}".encode()) for i in range(wrong)]
                for tag, sd in seeds:
                    k = prf.prf64(sd, "spread", f"{a}|{top}", rid) & U64((1 << w) - 1)
                    best = (-np.inf, "", "")
                    at_right = -np.inf
                    for m, v in cand.items():
                        q = (((v - k) & U64((1 << w) - 1)) >> U64(w - 4)).astype(np.int64)
                        for c in readable:
                            if c == m:
                                continue
                            t = np.bincount(q * ncat[c] + cats[c], minlength=16 * ncat[c]).reshape(16, ncat[c])
                            z = wh_score(t.astype(float))
                            if z > best[0]:
                                best = (z, m, c)
                            if m == right and z > at_right:
                                at_right = z
                    rows.append(dict(dataset=name, rep=r, layout=lay, secret=a, seed=tag, candidates=len(cand),
                                     readable=len(readable), score=best[0], best_column=best[1],
                                     best_readable=best[2], best_is_true_column=best[1] == right,
                                     score_at_true_column=at_right))
                print(r, lay, a, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"results/e19_{name}_attack_raw.csv", index=False)
    pd.DataFrame(checks).to_csv(f"results/e19_{name}_identity.csv", index=False)
    out = []
    for (lay, a), g in d.groupby(["layout", "secret"], sort=False):
        conf = found = 0
        margins = []
        for r, h in g.groupby("rep"):
            t = h[h.seed == "true"].iloc[0]
            top_wrong = h[h.seed != "true"].score.max()
            conf += bool(t.score > top_wrong)
            found += bool(t.score > top_wrong and t.best_is_true_column)
            margins.append(t.score - top_wrong)
        T = g[g.seed == "true"]
        out.append(dict(dataset=name, layout=lay, secret=a, reps=g.rep.nunique(), wrong_seeds=wrong,
                        candidates=int(g.candidates.iloc[0]), reps_confirmed=conf, reps_confirmed_and_column_found=found,
                        true_score_mean=round(float(T.score.mean()), 1),
                        wrong_score_max=round(float(g[g.seed != "true"].score.max()), 1),
                        best_readable=T.best_readable.mode().iloc[0]))
    s = pd.DataFrame(out)
    s.to_csv(f"results/e19_{name}_attack_summary.csv", index=False)
    print(s.to_string(index=False))
    print("identity checks all true:", all(c["same_seedspace"] for c in checks))


def signature(x):
    c = np.unique(x, return_counts=True)[1]
    f = np.sort(c)[::-1] / c.sum()
    t = np.zeros(100)
    t[: min(100, len(f))] = f[:100]
    return np.log(len(c)), t


def find_columns(name, r, lay, cfg, admin, cols, kind, mine, target, aux_sig):
    """e12 column finder over protected and cover columns. Candidates are visited in random order, because
    uniform 33-bit columns often have identical signatures and a tie must not favour the stored columns."""
    names = [c for c in cols if kind[c] != "ordinary"]
    names = [names[i] for i in np.random.default_rng(70000 + r).permutation(len(names))]
    hidden = {c: signature(cols[c][target]) for c in names}
    out = []
    for a in cfg["sens"]:
        sg = aux_sig[a]
        guess = min(hidden, key=lambda c: abs(hidden[c][0] - sg[0]) + np.abs(hidden[c][1] - sg[1]).sum())
        suffix = "_ctx" if a in cfg["context"] else "_row"
        same = sum(kind[c].endswith(suffix) for c in names)
        out.append(dict(dataset=name, rep=r, layout=lay, attr=a, level=suffix[1:], hit=mine.get(guess) == a,
                        chance=len(admin.names[a]) / len(names), chance_within_level=len(admin.names[a]) / same))
    return out


def stored_columns(df, cfg, aux_conds, lay, r, name):
    ts = time.time()
    stored, admin = split(df, cfg, aux_conds, lay, f"e19h-{name}-{r}".encode(), 300 + r)
    tsplit = time.time() - ts
    rng = np.random.default_rng(60000 + r)
    cov, ctxcodes = covers(stored, cfg, lay, rng)
    mine = {nm: a for a in cfg["sens"] for nm in admin.names[a]}
    cols, kind = {}, {}
    for c in stored.columns:
        if c == admin.row_id:
            continue
        cols[c] = stored[c].to_numpy()
        kind[c] = ("share_ctx" if mine[c] in cfg["context"] else "share_row") if c in mine else "ordinary"
    for c, v in cov.items():
        cols[c] = v
        kind[c] = "cover_ctx" if c.startswith("cover_ctx") else "cover_row"
    return stored, admin, cols, kind, mine, ctxcodes, rng, tsplit


def write_finder(name, finder):
    F = pd.DataFrame(finder)
    F.to_csv(f"results/e19_{name}_finder_raw.csv", index=False)
    s = F.groupby(["dataset", "layout", "level"])[["hit", "chance", "chance_within_level"]].mean().round(3)
    s.to_csv(f"results/e19_{name}_finder_summary.csv")
    print(s.to_string())


def finder_only(name, reps):
    cfg, df, aux, conds = load(name)
    aux_sig = {a: signature(df[a].to_numpy()[aux]) for a in cfg["sens"]}
    finder = []
    for r in range(reps):
        for lay in LAYOUTS:
            stored, admin, cols, kind, mine, _, _, _ = stored_columns(df, cfg, conds, lay, r, name)
            finder += find_columns(name, r, lay, cfg, admin, cols, kind, mine, ~aux, aux_sig)
        print(r, flush=True)
    write_finder(name, finder)


def hide(name, reps):
    cfg, df, aux, conds = load(name)
    sens, ctx = cfg["sens"], cfg["context"]
    target = ~aux
    aux_sig = {a: signature(df[a].to_numpy()[aux]) for a in sens}
    finder, cost, feats = [], [], []
    t0 = time.time()
    for r in range(reps):
        for lay in LAYOUTS:
            stored, admin, cols, kind, mine, ctxcodes, rng, tsplit = stored_columns(df, cfg, conds, lay, r, name)
            finder += find_columns(name, r, lay, cfg, admin, cols, kind, mine, target, aux_sig)
            f = features(cols, ctxcodes, len(stored), rng)
            feats += [dict(rep=r, layout=lay, col=c, kind=kind[c], **v) for c, v in f.items()]
            bits = 33 * len(sens)
            cost.append(dict(dataset=name, rep=r, layout=lay, protected_columns=len(mine), bits_per_row=bits,
                             bytes_per_row_whole_byte_columns=sum((width(lay) + 7) // 8 for _ in mine),
                             split_s_per_100k=tsplit / len(df) * 1e5))
            print(r, lay, round(time.time() - t0), flush=True)
    D = pd.DataFrame(feats)
    D.to_csv(f"results/e19_{name}_features.csv", index=False)
    C = pd.DataFrame(cost)
    C.to_csv(f"results/e19_{name}_cost.csv", index=False)
    models = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=0)}

    def cv(X, mk):
        a = []
        for r in range(reps):
            tr, te = X[X.rep != r], X[X.rep == r]
            if te.y.nunique() < 2:
                continue
            m = mk().fit(tr[FEATS], tr.y)
            a.append(roc_auc_score(te.y, m.predict_proba(te[FEATS])[:, 1]))
        return float(np.mean(a))

    res = []
    tasks = {"row shares vs row covers": (["share_row"], ["cover_row"]),
             "shares and covers vs ordinary columns": (["share_row", "share_ctx", "cover_row", "cover_ctx"], ["ordinary"])}
    for lay in LAYOUTS:
        for task, (pos, neg) in tasks.items():
            X = D[(D.layout == lay) & D.kind.isin(pos + neg)].copy()
            X["y"] = X.kind.isin(pos).astype(int)
            rs = np.random.default_rng(1)
            for mname, mk in models.items():
                obs = cv(X, mk)
                null = []
                for _ in range(60):
                    Xp = X.copy()
                    Xp["y"] = Xp.groupby("rep").y.transform(lambda s: rs.permutation(s.to_numpy()))
                    null.append(cv(Xp, mk))
                res.append(dict(dataset=name, layout=lay, task=task, detector=mname, AUC=round(obs, 3),
                                perm_p05=round(float(np.percentile(null, 5)), 3),
                                perm_p95=round(float(np.percentile(null, 95)), 3),
                                perm_p_value=round((1 + sum(v >= obs for v in null)) / 61, 3)))
                print(res[-1], flush=True)
    S = pd.DataFrame(res)
    S.to_csv(f"results/e19_{name}_stealth.csv", index=False)
    write_finder(name, finder)
    print(C.groupby("layout")[["protected_columns", "bytes_per_row_whole_byte_columns", "split_s_per_100k"]].mean().round(2).to_string())


if __name__ == "__main__":
    ds, part = sys.argv[1], sys.argv[2]
    R = int(sys.argv[3]) if len(sys.argv) > 3 else (3 if part == "attack" else 10)
    if part == "attack":
        attack(ds, R, int(sys.argv[4]) if len(sys.argv) > 4 else 20)
    elif part == "finder":
        finder_only(ds, R)
    else:
        hide(ds, R)
