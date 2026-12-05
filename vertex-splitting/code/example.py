# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""One small worked example: anonymise a synthetic random graph by splitting vertices.

Usage: python code/example.py
"""
import contextlib
import io
from collections import Counter

import networkx as nx

import runners


def classes(G):
    return dict(sorted(Counter(d for _, d in G.degree()).items()))


def main(k=5):
    G = nx.gnp_random_graph(100, 0.04, seed=4)
    G.remove_nodes_from(list(nx.isolates(G)))
    G = nx.convert_node_labels_to_integers(G)
    print(f"Synthetic graph: {G.number_of_nodes()} vertices, {G.number_of_edges()} edges, k = {k}")
    print("vertices per degree before:", classes(G))
    for name, algo in (("Lexicographic", runners.run_lexicographic), ("Greedy", runners.run_greedy_splitting)):
        with contextlib.redirect_stdout(io.StringIO()):
            r = algo(G, k)
        H = r["graph"]
        print(f"\n{name}: {r['metadata']['splits']} splits, k-degree anonymous: {runners.is_k_anonymous(H, k)}, "
              f"edges kept: {H.number_of_edges()}")
        print("vertices per degree after: ", classes(H))
    print("\nk-degree anonymity protects only against an attacker who knows a vertex's degree.")


if __name__ == "__main__":
    main()
