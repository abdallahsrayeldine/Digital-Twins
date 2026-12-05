<!--
SPDX-FileCopyrightText: 2026 Abdallah Srayeldine and co-authors
SPDX-License-Identifier: Apache-2.0
-->
# Split to Protect

Splitting protects data by turning one data element into two or more, so that each piece says less than the whole while the key holder can rejoin them.
This code covers two forms of that idea:

| Form | What is split | State | Folder |
|---|---|---|---|
| Column splitting | a sensitive value in a table, into one stored masked column and a secret seed and value table kept by the owner (an earlier three-column layout is included) | prototype, tested on public and synthetic tables, with known failures | [`column-splitting/`](column-splitting/README.md) |
| Vertex splitting | a vertex of a network, into copies that divide its links | heuristics tested on public and synthetic networks, for degree anonymity only | [`vertex-splitting/`](vertex-splitting/README.md) |
| Row splitting | a patient identifier, into several identities that each hold part of a history | **proposed only: not implemented and not tested** | none |

Viewing tables and patient relations as a bipartite graph, where column and row splits are both vertex splits, is a modelling proposal. The two codebases
here are separate: results for one form do not carry over to the other.

This is research code. **It is not safe for real patient data.**

## One command

```bash
bash reproduce.sh demo
```

It runs the tests and demos of both parts, each in its own virtual environment with pinned versions. The column demo uses one invented patient; the network
demo uses one synthetic random graph.

| Command | Column splitting | Vertex splitting |
|---|---|---|
| `bash reproduce.sh demo` | tests and single-patient demo | tests and synthetic example |
| `bash reproduce.sh` | main experiments on three datasets that download without an account (about three hours on 2 cores) | all tables, downloading four networks (more than an hour) |
| `bash reproduce.sh all` | all seven datasets (four Kaggle files placed by hand) | as above |

Requirements: Linux (tested; macOS has not been tried), `bash`, Python 3.13 and network access for packages and datasets.

## Licence

Code: Apache License 2.0 (`LICENSE`). Saved results and synthetic sample data: CC0 1.0, with the exceptions listed in each part's `REUSE.toml`.
Datasets are not redistributed; see each part's `SOURCES.md`.
