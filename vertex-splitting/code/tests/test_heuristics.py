# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Quick checks: both splitting heuristics reach k-degree anonymity and keep every edge."""
import contextlib
import io
import os
import sys
from collections import Counter

import networkx as nx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import runners  # noqa: E402


@pytest.mark.parametrize("algo", [runners.run_lexicographic, runners.run_greedy_splitting])
@pytest.mark.parametrize("k", [2, 3])
def test_anonymous_and_edge_preserving(algo, k):
    G = nx.gnp_random_graph(60, 0.08, seed=11)
    G.remove_nodes_from(list(nx.isolates(G)))
    G = nx.convert_node_labels_to_integers(G)
    with contextlib.redirect_stdout(io.StringIO()):
        r = algo(G, k)
    assert r["success"]
    H = r["graph"]
    assert all(c >= k for c in Counter(d for _, d in H.degree()).values())
    assert H.number_of_edges() == G.number_of_edges()
    assert H.number_of_nodes() == G.number_of_nodes() + r["metadata"]["splits"]


def test_missing_baseline_is_reported_not_crashing():
    if runners.kd is not None:
        pytest.skip("baseline installed")
    r = runners.run_liu_terzi(nx.path_graph(6), 2)
    assert not r["success"] and "not installed" in r["metadata"]["error"]
