# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Compare a regenerated summary.json with the saved one and print a Markdown report. Running times are ignored.

Usage: python tools/compare_tables.py results/tables/summary.json build/tables/summary.json
"""
import json
import sys

FIELDS = ["n_ok", "n", "util", "prec", "ops", "comp", "lb", "fails"]


def close(x, y, tol=1e-9):
    if x is None or y is None:
        return x is None and y is None
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def main(saved, new):
    a, b = json.load(open(saved)), json.load(open(new))
    checked, diffs, missing = 0, [], []
    for block in ("real", "synthetic"):
        for key, old in a[block].items():
            cur = b[block].get(key)
            if cur is None or cur.get("n", 0) == 0:
                missing.append(f"{block} {key}")
                continue
            for f in FIELDS:
                if f in old:
                    checked += 1
                    if not close(old[f], cur.get(f)):
                        diffs.append((block, key, f, old[f], cur.get(f)))
    print("# Regenerated results against saved results\n")
    print(f"{checked} values compared (running times ignored), {len(diffs)} differ, "
          f"{len(missing)} saved configurations were not run.\n")
    if diffs:
        print("| Block | Configuration | Field | Saved | Regenerated |\n|---|---|---|---|---|")
        for d in diffs:
            print("| " + " | ".join(str(v).replace("|", " / ") for v in d) + " |")
    if missing:
        print("\nNot run: " + "; ".join(m.replace("|", " / ") for m in missing))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
