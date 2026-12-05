<!--
SPDX-FileCopyrightText: 2026 The vertex-splitting authors
SPDX-License-Identifier: Apache-2.0
-->
# Network anonymization by vertex splitting

Splitting protects data by turning one data element into two or more. This folder holds the **network** case: a graph is made *k-degree anonymous*
by splitting vertices and dividing their links between the copies. No edge is added or removed.

This is research code. k-degree anonymity protects only against an attacker who knows a vertex's degree; it says nothing about attackers with richer
background knowledge, and it is not a privacy guarantee for health or any other personal data.

## Quick start

```bash
bash reproduce.sh demo
```

It creates a virtual environment, installs the pinned versions, runs the tests and anonymises one synthetic random graph.

| Command | Data | What it does |
|---|---|---|
| `bash reproduce.sh demo` | synthetic | tests and example, a few minutes |
| `bash reproduce.sh synthetic` | 99 synthetic random graphs | both splitting heuristics on the synthetic experiments, compared with the saved tables |
| `bash reproduce.sh` | synthetic plus four KONECT networks, downloaded by `tools/fetch_datasets.py` | all tables, compared with the saved ones in `build/comparison.md` |

Requirements: Linux (the baseline runner uses `fork`) with `bash` and Python 3.13. `code/requirements.txt` pins every version. No paid software.

## Layout

| Path | Content |
|---|---|
| `code/Lexicographic_Heuristic.py` | beam search on the degree list, then realisation on the graph |
| `code/Greedy_Heuristic.py` | greedy baseline using binary splits |
| `code/runners.py`, `code/eval_utils.py` | common entry points and evaluation rules |
| `code/Real_Data_Experiment.py`, `code/Synthetic_Data_Experiment.py` | interactive benchmark scripts and the utility measures |
| `code/experiments/` | `run_all.py` (every run, one JSON file each), `make_tables.py`, `make_figures.py`, `reference_search.py` |
| `code/tests/` | correctness tests |
| `results/tables/` | saved result tables and `summary.json` |
| `results/raw/` | one JSON record per run, regenerated for this release (see `docs/RERUN.md`) |
| `docs/` | re-run record and archiving steps |

## The Liu–Terzi baseline is not included

The comparison with Liu and Terzi's edge-modification method (SIGMOD 2008, <https://doi.org/10.1145/1376616.1376629>) used the Python implementation at
<https://github.com/blextar/graph-k-degree-anonymity> (commit `fe84e27`). That repository states no licence, so its code is **not** redistributed here and the
comparison columns for this baseline cannot be rebuilt from this code alone.

If its terms allow your use: save its `kdegree.py` as `code/Liu_Terzi.py` and rename the function `graph_anonymiser` to `liu_terzi`. The experiment scripts then
include it automatically. The saved tables in `results/tables/` include its results.

## Reading the results

The saved tables compare the three methods on four real networks (k = 2, 3, 5) and 99 random graphs (k = 5). The Lexicographic heuristic usually needs
fewer splits than Greedy but is much slower on the larger networks, and neither splitting method is best on every utility measure.
Running times depend on the machine.

## Related code

Splitting also applies to tables, where it splits columns: [`../column-splitting/`](../column-splitting/README.md).

## Licence

Code: Apache License 2.0 ([`../LICENSE`](../LICENSE)). Saved result files: CC0 1.0 (see `REUSE.toml`). The networks are not redistributed; see `SOURCES.md`.
