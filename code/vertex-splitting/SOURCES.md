<!--
SPDX-FileCopyrightText: 2026 The vertex-splitting authors
SPDX-License-Identifier: Apache-2.0
-->
# Data sources

No network is redistributed here. `tools/fetch_datasets.py` downloads them from KONECT (J. Kunegis, *KONECT – the Koblenz Network Collection*, 2013,
<http://konect.cc/>) and checks the edge lists against the ones used for the saved results. We found no explicit redistribution licence for these files,
which is why they are only downloaded; check the terms at the source before use.

| KONECT name | Short name | Original source named in the KONECT metadata or readme |
|---|---|---|
| `dimacs10-football` | Football | Girvan and Newman, PNAS 99, 2002; via the DIMACS10 clustering archive |
| `dimacs10-polbooks` | Polbooks | via the DIMACS10 clustering archive |
| `dimacs10-polblogs` | Polblogs | via the DIMACS10 clustering archive |
| `pajek-erdos` | Erdős | Pajek data collection, <http://vlado.fmf.uni-lj.si/pub/networks/data/Erdos/Erdos02.net> |

Synthetic graphs are Erdős–Rényi G(n, p) graphs generated with NetworkX from fixed seeds (`code/experiments/run_all.py`).
