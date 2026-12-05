# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Demonstration of column protection on ONE synthetic patient's longitudinal record.

Each secret attribute is stored as one masked column under a secret seed and a secret value table (--layout spread1,
the default). --layout spread3 runs the earlier layout with three share columns per attribute.

It shows what works and what does not. Row (identifier) splitting is not implemented here.

Usage:  PYTHONPATH=. python3 demo/run_demo.py [--visits 2000] [--wrong-seeds 200] [--secure] [--layout spread1|spread3]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthetic_patient import generate  # noqa: E402
from skas.attack import seedspace  # noqa: E402
from skas.relation import NAME_POOL, reconstruct_relation, split_relation  # noqa: E402

SECRET = ["dx_code", "hba1c_x10", "systolic_bp"]
OUT = os.path.join("demo", "out")


def uniform_p(x, size, bins):
    obs = np.bincount((x.astype(np.float64) / size * bins).astype(int).clip(0, bins - 1), minlength=bins)
    exp = len(x) / bins
    return float(chi2.sf(((obs - exp) ** 2 / exp).sum(), bins - 1))


def joint_stat(a, b, size, bins=8):
    """Chi-square statistic of independence between two columns of unmasked seed-space values."""
    qa = (a.astype(np.float64) / size * bins).astype(int).clip(0, bins - 1)
    qb = (b.astype(np.float64) / size * bins).astype(int).clip(0, bins - 1)
    t = np.zeros((bins, bins))
    np.add.at(t, (qa, qb), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(((t - e) ** 2 / np.maximum(e, 1e-9)).sum())


def single_stat(a, size, bins=16):
    obs = np.bincount((a.astype(np.float64) / size * bins).astype(int).clip(0, bins - 1), minlength=bins)
    exp = len(a) / bins
    return float(((obs - exp) ** 2 / exp).sum())


def column_stat(a, size, labels, bins=8):
    """Chi-square statistic of independence between unmasked seed-space values and a readable column's labels."""
    qa = (a.astype(np.float64) / size * bins).astype(int).clip(0, bins - 1)
    t = np.zeros((bins, int(labels.max()) + 1))
    np.add.at(t, (qa, labels), 1)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(((t - e) ** 2 / np.maximum(e, 1e-9)).sum())


def visit_periods(df, parts=8):
    """Which of `parts` equally filled stretches of the record each entry falls in, from the readable visit date."""
    order = np.argsort(np.argsort(df.visit_date.to_numpy(), kind="stable"), kind="stable")
    return (order * parts // len(df)).astype(int)


def split(df, seed, test_mode, layout="spread1"):
    schema = {c: layout for c in SECRET}
    return split_relation(df, schema, seed, rng_seed=1 if test_mode else None, bits=33, dte_kind="rank",
                          value_order="random")


def rank_of_true(stored, admin, seed, wrong, fn):
    true = fn(seed)
    others = np.array([fn(w) for w in wrong])
    return true, int((others >= true).sum()), float(np.median(others))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visits", type=int, default=2000)
    ap.add_argument("--wrong-seeds", type=int, default=200)
    ap.add_argument("--covers", type=int, default=9)
    ap.add_argument("--layout", choices=("spread1", "spread3"), default="spread1",
                    help="stored columns per secret attribute: one masked column (default) or three share columns")
    ap.add_argument("--secure", action="store_true",
                    help="fresh random secret and operating-system randomness (default: fixed, reproducible TEST MODE)")
    args = ap.parse_args()
    test_mode = not args.secure
    seed = b"demo test-mode secret, not for use" if test_mode else os.urandom(32)
    os.makedirs(OUT, exist_ok=True)
    print("MODE:", "reproducible test mode (fixed secret; not secure)" if test_mode else "fresh secret")

    df = generate(n=args.visits, dependence=0.9)
    print(f"\n[1] Synthetic patient: {len(df)} entries, {df.visit_date.min():%Y} to {df.visit_date.max():%Y}")
    print(df.head(5).to_string(index=False))

    pieces = int(args.layout[6:])
    high, nbytes = 2 ** (33 // pieces), (2 if pieces == 3 else 8)      # stored range; bytes of the smallest SQL integer
    stored, admin = split(df, seed, test_mode, args.layout)
    shares = [c for col in SECRET for c in admin.names[col]]
    rng = np.random.default_rng(99 if test_mode else None)
    free = [n for n in NAME_POOL if n not in shares]
    covers = free[: min(args.covers, len(free))]
    for name in covers:
        stored[name] = rng.integers(0, high, size=len(stored)).astype(np.uint64)
    hidden = list(shares) + covers
    rng.shuffle(hidden)
    host = stored[["row_id", "visit_date", "site"] + hidden]
    host.to_csv(os.path.join(OUT, "host_view.csv"), index=False)
    print(f"\n[2] What the host stores: {len(shares)} masked columns ({pieces} per secret attribute) and "
          f"{len(covers)} cover columns, unlabelled")
    print(host.iloc[:5, :9].to_string(index=False), "\n    ... (full table: demo/out/host_view.csv)")
    print("    Readable and left in the clear: row_id, visit_date, site. Masked and cover columns stand out from these.")

    back = reconstruct_relation(stored.drop(columns=covers), admin, seed).sort_values("row_id")
    exact = all((back[c].to_numpy() == df[c].to_numpy()).all() for c in SECRET)
    print(f"\n[3] Key holder restores the record exactly: {exact}")
    assert exact

    wrong_seed = b"a wrong guess"
    bad = reconstruct_relation(stored.drop(columns=covers), admin, wrong_seed).sort_values("row_id")
    p = df.dx_code.value_counts(normalize=True)
    same = float((bad.dx_code.to_numpy() == df.dx_code.to_numpy()).mean())
    print("\n[4] A wrong secret (thief also holding the value table) decodes plausible, false entries")
    print(bad[["row_id"] + SECRET].head(5).to_string(index=False))
    print(f"    diagnosis code correct by chance on {same:.1%} of entries (independent guessing: {float((p ** 2).sum()):.1%})")

    ps = [uniform_p(stored[c].to_numpy(), high, 32) for c in shares]
    pc = [uniform_p(stored[c].to_numpy(), high, 32) for c in covers]
    print("\n[5] Sanity check, single columns against uniform (not the paper's detector battery)")
    print(f"    smallest p over {len(ps)} masked columns: {min(ps):.3f}; over {len(pc)} covers: {min(pc):.3f}")

    wrong = [f"wrong-{i}".encode() for i in range(args.wrong_seeds)]
    size = admin.dte["dx_code"].M

    def sp(col):
        return lambda s: seedspace(stored, admin, s, col)[0]

    print(f"\n[6] Thief WITHOUT the value table tests {args.wrong_seeds} wrong secrets, looking at one attribute on its own")
    for col in SECRET:
        t, worse, med = rank_of_true(stored, admin, seed, wrong, lambda s: single_stat(sp(col)(s), size))
        verdict = "not singled out by this test" if worse > 0.01 * len(wrong) else "SINGLED OUT"
        print(f"    one attribute alone, {col:12s}: true secret {t:6.1f}, typical wrong {med:6.1f}, "
              f"{worse}/{len(wrong)} wrong secrets as high -> {verdict}")

    period = visit_periods(df)
    shuffled = np.random.default_rng(4).permutation(period)
    print("\n[7] KNOWN FAILURE: ONE protected attribute and the readable visit date, still without the value table")
    print("    (as in [8], the thief is given which stored columns hold the attribute)")
    for label, labels in (("visit period", period), ("shuffled period (control)", shuffled)):
        t, worse, med = rank_of_true(stored, admin, seed, wrong,
                                     lambda s: column_stat(sp("dx_code")(s), size, labels))
        verdict = "TRUE SECRET SINGLED OUT" if worse == 0 else "true secret hidden among wrong ones"
        print(f"    dx_code against {label:26s}: true {t:7.1f}, typical wrong {med:5.1f}, "
              f"{worse}/{len(wrong)} wrong secrets as high -> {verdict}")

    print("\n[8] KNOWN FAILURE: the thief knows which columns hold two DEPENDENT attributes")
    for dep in (0.9, 0.0):
        d = generate(n=args.visits, dependence=dep)
        st, ad = split(d, seed, test_mode, args.layout)

        def js(s, st=st, ad=ad):
            return joint_stat(seedspace(st, ad, s, "dx_code")[0], seedspace(st, ad, s, "hba1c_x10")[0], size)

        t, worse, med = rank_of_true(st, ad, seed, wrong, js)
        verdict = "TRUE SECRET SINGLED OUT" if worse == 0 else "true secret hidden among wrong ones"
        print(f"    dependence {dep:.1f}: true statistic {t:8.1f}, typical wrong {med:6.1f}, "
              f"{worse}/{len(wrong)} wrong secrets as high -> {verdict}")

    more = generate(n=args.visits // 10, dependence=0.9, data_seed=8, start="2024-01-01", years=2,
                    first_id=len(df))
    first_ever = np.random.default_rng(3).random(len(more)) < 0.05
    more.loc[first_ever, "dx_code"] = 6            # a diagnosis this patient never had before
    unseen = np.zeros(len(more), dtype=bool)
    for col in SECRET:
        unseen |= ~np.isin(more[col].to_numpy(), admin.dte[col].values)
    print(f"\n[9] Two more years ({len(more)} entries, including a first-ever diagnosis on {int(first_ever.sum())}): "
          f"{int(unseen.sum())} hold a value missing from the value table; they cannot be added without refitting it")

    n_values = sum(len(admin.dte[c].values) for c in SECRET)
    print(f"\n[10] Storage per entry for the three protected attributes: {len(shares) * nbytes} bytes as {nbytes * 8}-bit integers, "
          f"{len(hidden) * nbytes} with covers, against {len(SECRET) * 2} bytes for the plain values as 16-bit integers")
    print(f"    The person also keeps the secret and a value table over {n_values} distinct values.")
    print("    Under a strong key, a plain keyed mask without a value table hides values as well and needs no table.")


if __name__ == "__main__":
    main()
