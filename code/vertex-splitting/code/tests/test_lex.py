# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
import os
"""Correctness tests for the new Lexicographic heuristic (run on synthetic dev graphs only)."""
import sys, time, io, contextlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from collections import Counter
import networkx as nx
import Lexicographic_Heuristic as L
import Greedy_Heuristic as GH
import eval_utils as EU


def dev_graphs():
    gs = []
    for p in [0.01, 0.04, 0.10]:
        for i in range(6):
            G = nx.gnp_random_graph(100, p, seed=5000 + int(p * 1000) + i)
            G.remove_nodes_from(list(nx.isolates(G)))
            gs.append((f'gnp p={p} s={i}', nx.convert_node_labels_to_integers(G)))
    for i in range(2):
        gs.append((f'ba1000 s={i}', nx.barabasi_albert_graph(1000, 2, seed=7000 + i)))
        gs.append((f'plc1000 s={i}', nx.powerlaw_cluster_graph(1000, 3, 0.3, seed=8000 + i)))
    return gs


def check(G, H, history, k):
    # 1. anonymity
    mu = Counter(d for _, d in H.degree())
    assert all(c >= k for c in mu.values()), 'not anonymous'
    # 2. neighbor relation preserved: map every vertex to its origin and compare edge multisets
    origin = {x: x for x in G.nodes}
    for h in history:
        origin[h['new_vertex']] = origin[h['vertex']]
    E0 = Counter(frozenset(e) for e in G.edges())
    E1 = Counter(frozenset((origin[u], origin[v])) for u, v in H.edges())
    assert E0 == E1, 'neighbor relation changed'
    # 3. one vertex added per split
    assert H.number_of_nodes() == G.number_of_nodes() + len(history)
    # 4. copies of the same vertex are not adjacent
    for u, v in H.edges():
        assert origin[u] != origin[v]


def main():
    fails = 0
    for name, G in dev_graphs():
        for k in [2, 3, 5]:
            with contextlib.redirect_stdout(io.StringIO()):
                g = GH.greedy_heuristic(G, k)
            s = L.Lexicographic_Heuristic(k=k)
            t = time.time()
            r = s.anonymize(G)
            dt = time.time() - t
            try:
                assert r['success'], 'reported failure'
                check(G, r['graph'], r['history'], k)
                assert r['splits'] >= s.stats.lower_bound, 'below lower bound'
                if g['success']:
                    assert r['splits'] <= g['splits'], 'more splits than Greedy'
                status = 'ok'
            except AssertionError as e:
                status = f'FAIL: {e}'; fails += 1
            comps = (nx.number_connected_components(G), nx.number_connected_components(r['graph']),
                     nx.number_connected_components(g['graph']))
            print(f'{name:18s} k={k} {status:22s} lex={r["splits"]:3d} greedy={g["splits"]:3d} '
                  f'LB={s.stats.lower_bound:3d} planner={s.stats.planner:6s} '
                  f'comps G/lex/greedy={comps} t={dt:.2f}s', flush=True)
    print('FAILURES', fails)


if __name__ == '__main__':
    main()
