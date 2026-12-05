# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# Greedy_Heuristic.py - Greedy Heuristic for k-degree anonymity via binary node splitting

from collections import defaultdict
import networkx as nx


class Graph:
    """Simple undirected graph with adjacency sets."""

    def __init__(self):
        self.adj = {}
        self.next_id = 0

    def add_vertex(self):
        v = self.next_id
        self.next_id += 1
        self.adj[v] = set()
        return v

    def add_edge(self, u, v):
        if u == v:
            raise ValueError("Self-loops are not allowed.")
        self.adj[u].add(v)
        self.adj[v].add(u)

    def remove_vertex(self, v):
        for u in list(self.adj[v]):
            self.adj[u].remove(v)
        del self.adj[v]

    def degree(self, v):
        return len(self.adj[v])

    def vertices(self):
        return self.adj.keys()

    def copy(self):
        g = Graph()
        g.next_id = self.next_id
        g.adj = {v: set(nei) for v, nei in self.adj.items()}
        return g


#  conversion 

def from_networkx(nx_graph):
    """Convert a NetworkX graph to the internal Graph format."""
    g = Graph()
    for v in nx_graph.nodes():
        while g.next_id <= v:
            g.add_vertex()
    for u, v in nx_graph.edges():
        g.add_edge(u, v)
    return g


def to_networkx(graph):
    """Convert the internal Graph format to a NetworkX graph."""
    G = nx.Graph()
    G.add_nodes_from(graph.vertices())
    for v in graph.vertices():
        for u in graph.adj[v]:
            if u > v:
                G.add_edge(v, u)
    return G


#  helpers 

def degree_buckets(graph):
    buckets = defaultdict(list)
    for v in graph.vertices():
        buckets[graph.degree(v)].append(v)
    return buckets


def degree_multiplicity_from_buckets(buckets):
    return {d: len(vs) for d, vs in buckets.items() if len(vs) > 0}


def deficient_degrees(mu, k):
    return [d for d, cnt in mu.items() if 0 < cnt < k]


def is_k_degree_anonymous(mu, k):
    return all(cnt == 0 or cnt >= k for cnt in mu.values())


#  scoring 

def create_score(d, D, x, mu, k,
                 w1=8, w2=6, w3=4, w4=1):
    score = 0
    if mu.get(d, 0) + 1 >= k:
        score += w1
    if mu.get(x, 0) + 1 >= k:
        score += w2
    if 1 <= mu.get(D, 0) - 1 < k:
        score -= w3
    if mu.get(x, 0) == 0:
        score -= w4
    return score


def destroy_score(d, a, b, mu, k,
                  w5=7, w6=3, w7=1):
    score = 0
    if mu.get(d, 0) == 1:
        score += w5
    if mu.get(a, 0) + 1 >= k:
        score += w6
    if mu.get(b, 0) + 1 >= k:
        score += w6
    if mu.get(a, 0) == 0:
        score -= w7
    if mu.get(b, 0) == 0:
        score -= w7
    return score


#  vertex split primitive 

def split_vertex_binary(graph, v, a):

    neighbors = sorted(graph.adj[v], key=lambda u: (graph.degree(u), u))
    D = len(neighbors)
    if not (1 <= a < D):
        raise ValueError("Invalid split size.")

    group1 = neighbors[:a]
    group2 = neighbors[a:]

    v1 = graph.add_vertex()
    v2 = graph.add_vertex()

    for u in group1:
        graph.adj[u].remove(v)
        graph.adj[u].add(v1)
        graph.adj[v1].add(u)

    for u in group2:
        graph.adj[u].remove(v)
        graph.adj[u].add(v2)
        graph.adj[v2].add(u)

    del graph.adj[v]
    return v1, v2


#  main algorithm 

def greedy_heuristic(G_nx, k, verbose=False):
    """
    Parameters
    ----------
    G_nx : networkx.Graph
        Input graph.
    k    : int
        Anonymity parameter.

    Returns
    -------
    dict with keys:
        "graph"   : networkx.Graph   - the anonymized graph
        "splits"  : int              - number of splits performed
        "success" : bool
        "history" : list of dicts
    """

    G = from_networkx(G_nx)
    history = []
    splits = 0

    isolates = [v for v in G.vertices() if G.degree(v) == 0]
    if 0 < len(isolates) < k:
        pad_needed = k - len(isolates)
        for _ in range(pad_needed):
            G.add_vertex()
        if verbose:
            print(f"[pre-process] padded {pad_needed} isolated vertex/vertices "
                  f"(had {len(isolates)}, now {k})")

    while True:
        buckets = degree_buckets(G)
        mu = degree_multiplicity_from_buckets(buckets)

        if is_k_degree_anonymous(mu, k):
            return {"graph": to_networkx(G), "splits": splits,
                    "success": True, "history": history}

        D_minus = deficient_degrees(mu, k)
        if not D_minus:
            return {"graph": to_networkx(G), "splits": splits,
                    "success": True, "history": history}

        best_move  = None
        best_score = float("-inf")

        for d in D_minus:
            if d == 0:
                continue
            for D_src in sorted(mu.keys()):
                if D_src <= d or mu.get(D_src, 0) <= 0:
                    continue
                x = D_src - d
                if x < 1:
                    continue
                if D_src not in buckets or not buckets[D_src]:
                    continue

                v  = buckets[D_src][0]
                sc = create_score(d, D_src, x, mu, k)
                if sc > best_score:
                    best_score = sc
                    best_move  = ("create", v, d, x, D_src)

            if d >= 2 and d in buckets and buckets[d]:
                v = buckets[d][0]
                for a in range(1, d // 2 + 1):
                    b  = d - a
                    sc = destroy_score(d, a, b, mu, k)
                    if sc > best_score:
                        best_score = sc
                        best_move  = ("destroy", v, a, b, d)

        if best_move is not None:
            kind = best_move[0]

            if kind == "create":
                _, v, target_d, x, _D_src = best_move
                D_actual = G.degree(v)
                if verbose:
                    print(f"[split {splits+1}] create deg {target_d}: "
                          f"vertex {v} (deg {D_actual}) -> ({target_d}, {x})")
                v1, v2 = split_vertex_binary(G, v, target_d)
                history.append({"type": "create",
                                "source_vertex": v,
                                "source_degree": D_actual,
                                "new_degrees": (target_d, x),
                                "copies": (v1, v2)})
            else:
                _, v, a, b, _d_orig = best_move
                D_actual = G.degree(v)
                if verbose:
                    print(f"[split {splits+1}] destroy deg {D_actual}: "
                          f"vertex {v} (deg {D_actual}) -> ({a}, {b})")
                v1, v2 = split_vertex_binary(G, v, a)
                history.append({"type": "destroy",
                                "source_vertex": v,
                                "source_degree": D_actual,
                                "new_degrees": (a, b),
                                "copies": (v1, v2)})

            splits += 1

        else:
            return {"graph": to_networkx(G), "splits": splits,
                    "success": False, "history": history}


#  utilities 

def degree_profile(G_nx):
    """Return sorted degree profile of a NetworkX graph."""
    freq = defaultdict(int)
    for _, d in G_nx.degree():
        freq[d] += 1
    return sorted(freq.items())


#  demo 

if __name__ == "__main__":

    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4)])

    print("Initial degree profile:", degree_profile(G))

    result = greedy_heuristic(G, k=2, verbose=True)

    print("\nSuccess  :", result["success"])
    print("Splits   :", result["splits"])
    print("Final degree profile:", degree_profile(result["graph"]))
    print("History:")
    for step in result["history"]:
        print(step)