# SPDX-FileCopyrightText: 2026 The SKAS authors
# SPDX-License-Identifier: Apache-2.0
"""Compare a fresh re-run with the saved result files and print a Markdown report.

Usage: python tools/compare_results.py <saved results dir> <new results dir>

Some randomness comes from the operating system by design, so not every number repeats to the digit.
Timing columns are ignored.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

TIMING = ("secs", "_s_per", "seconds", "time")


def compare(old, new):
    try:
        a, b = pd.read_csv(old), pd.read_csv(new)
    except pd.errors.EmptyDataError:
        same = old.read_bytes() == new.read_bytes()
        return ("identical", "both empty") if same else ("shape differs", "one file is empty")
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return "shape differs", f"saved {a.shape}, new {b.shape}"
    worst, where, text_diff = 0.0, "", []
    for c in a.columns:
        if any(t in c.lower() for t in TIMING):
            continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
            both_nan = np.isnan(x) & np.isnan(y)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.abs(x - y) / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-12)
            rel[both_nan | (x == y)] = 0.0
            rel = np.nan_to_num(rel, nan=1.0)
            if rel.size and rel.max() > worst:
                i = int(rel.argmax())
                worst, where = float(rel.max()), f"`{c}` row {i}: saved {x[i]:.6g}, new {y[i]:.6g}"
        elif not a[c].astype(str).equals(b[c].astype(str)):
            text_diff.append(c)
    if text_diff:
        return "text differs", ", ".join(text_diff)
    if worst <= 1e-9:
        return "identical", ""
    if worst <= 0.02:
        return "within 2%", where
    return "differs", where


def main(saved, new):
    saved, new = pathlib.Path(saved), pathlib.Path(new)
    rows = []
    for f in sorted(new.glob("*.csv")):
        ref = saved / f.name
        rows.append((f.name, *(compare(ref, f) if ref.exists() else ("no saved file", ""))))
    count = pd.Series([r[1] for r in rows]).value_counts()
    print("# Re-run against saved results\n")
    print(f"{len(rows)} files rewritten: " + ", ".join(f"{n} {k}" for k, n in count.items()) + ".\n")
    print("Largest relative difference per file (timing columns ignored):\n")
    print("| File | Status | Largest difference |\n|---|---|---|")
    for r in rows:
        print(f"| `{r[0]}` | {r[1]} | {r[2]} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
