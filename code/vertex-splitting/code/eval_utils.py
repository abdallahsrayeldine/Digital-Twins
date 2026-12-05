# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# eval_utils.py - helpers shared by the experiment scripts
import networkx as nx


def relabel_largest_copy(H: nx.Graph, history, original_nodes):
    """Common identifier rule for split vertices: after every split, the copy with the larger
    degree (the first copy on ties) represents the split vertex. At the end, each original vertex
    that was split is renamed after its representative copy, so that the precision error compares
    the same set of original vertices for every splitting method.

    history: list of (split_vertex, copy1, copy2, deg1, deg2) in the order the splits were made.
    """
    rep_of = {}          # current vertex id -> original vertex it represents
    for (u, c1, c2, d1, d2) in history:
        root = rep_of.pop(u, u if u in original_nodes else None)
        rep = c1 if d1 >= d2 else c2
        if root is not None:
            rep_of[rep] = root
    mapping = {}
    for cur, root in rep_of.items():
        if cur != root:
            mapping[cur] = root
    # vertices whose id equals an original id that is being reassigned must not collide
    clash = set(mapping.values()) & (set(H.nodes) - set(mapping.keys()))
    if clash:
        free = max(x for x in H.nodes if isinstance(x, int)) + 1
        for x in sorted(clash):
            mapping[x] = free; free += 1
    return nx.relabel_nodes(H, mapping, copy=True)


def greedy_history_tuples(history):
    out = []
    for h in history:
        v1, v2 = h['copies']
        d1, d2 = h['new_degrees']
        out.append((h['source_vertex'], v1, v2, d1, d2))
    return out


def lex_history_tuples(history):
    # the larger copy keeps the id of the split vertex in the Lexicographic heuristic
    return [(h['vertex'], h['vertex'], h['new_vertex'], h['new_degrees'][0], h['new_degrees'][1])
            for h in history]
