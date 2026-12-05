<!--
SPDX-FileCopyrightText: 2026 The vertex-splitting authors
SPDX-License-Identifier: Apache-2.0
-->
# What was re-run for this release

Date: 5 December 2026. Machine: cloud container, 2 CPU cores, Linux. Python 3.13 with the versions pinned in `code/requirements.txt`.

## Full regeneration

All runs behind the saved tables were regenerated: both splitting heuristics on the four networks (k = 2, 3, 5) and on the 99 synthetic random
graphs (k = 5), and the Liu and Terzi baseline with seeds 0 to 4 on both. The per-run records are in `results/raw/` (one JSON file per run or graph).
No run failed.

The tables rebuilt from these records were compared with `results/tables/summary.json`: **297 values compared, none differs** (running times ignored).

The regeneration used the authors' working copy of the code, with the third-party baseline file present. The released code differs from that copy only in
licence headers, in making the baseline optional, and in the `--no-real` option.

## Running times differ

Times depend on the machine, which also ran other experiments during this regeneration. For example, on Erdős at k = 5 the slowest Liu and Terzi
configuration took 273 s on average (saved: 238 s), and the Lexicographic heuristic on Polblogs at k = 5 took 240 s (saved: 202 s).

## Reading one large value

On Polblogs the original network is disconnected, so its algebraic connectivity is 0. When the baseline returns a connected graph, the relative error of
that measure becomes about 8 × 10⁹ and dominates the average in `summary.json`. The tables mark such entries with a dagger and exclude the overflow.

## Clean-copy test

In a fresh clone, `bash reproduce.sh synthetic` installed the pinned packages, passed the tests, ran the example and rebuilt the splitting results on the
99 synthetic graphs: 30 values compared with the saved tables, none differs. The 39 saved configurations on real networks or with the baseline were
not part of that run.

The network download in the full command (`tools/fetch_datasets.py`) was **not tested**: the regeneration above read the authors' local copies of the
four networks. Run the full command once on a machine with access to the source before relying on it.

## What this repository alone can rebuild

Without the baseline file (see `README.md`), the splitting results and their table columns can be rebuilt; the baseline columns rest on the saved files.
The four networks are not redistributed and must be downloaded.
