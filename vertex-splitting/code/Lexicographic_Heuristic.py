# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# Lexicographic_Heuristic.py - Lexicographic Heuristic for k-degree anonymity via exclusive splits
#
# The heuristic works in two stages.
#
#   Stage A (planning). By Theorem 1 of the paper, the minimum number of exclusive splits needed
#   to make a graph k-degree anonymous equals the minimum number needed for its degree list.
#   The heuristic therefore plans the splits on the degree multiset mu, where a move (D, a)
#   replaces one occurrence of degree D by the degrees a and D - a (1 <= a <= D/2).
#   The plan is found by a beam search guided by a lexicographic objective, with a
#   diversification pool and a forced greedy step when the search stalls. Moves may come from
#   any degree class, not only from violating vertices. The search is seeded with the plan of
#   the Greedy heuristic, which acts as an upper bound: the returned plan is never longer.
#
#   Stage B (realization). The plan is applied to the graph one move at a time. For a move
#   (D, a), the heuristic chooses which vertex of degree D to split and how to divide its
#   neighbors, trying to keep the graph connected and to keep adjacent neighbors and neighbors
#   of the same community on the same copy.
#
# Both stages are heuristic: neither the number of splits nor the utility is guaranteed optimal.

import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx


# ----------------------------------------------------------------------------------------------
# Degree-multiset helpers
# ----------------------------------------------------------------------------------------------

def class_terms(deg: int, c: int, k: int) -> Tuple[int, int, int, int, int]:
    """Contribution of degree class deg with multiplicity c to (V_viol, D_def, F_frag, need, mass).
    mass is the total degree held by the class while it is deficient."""
    if 0 < c < k:
        return (c, c * (k - c), 1, min(k - c, c), deg * c)
    return (0, 0, 0, 0, 0)


def objective(mu: Dict[int, int], k: int) -> Tuple[int, int, int, int, int]:
    tot = [0, 0, 0, 0, 0]
    for deg, c in mu.items():
        if deg == 0:
            continue
        t = class_terms(deg, c, k)
        for i in range(5):
            tot[i] += t[i]
    return tuple(tot)


def lower_bound(mu: Dict[int, int], k: int) -> int:
    """Each split changes the multiplicities of at most three degree classes by one each, so the
    total shortfall 'need' drops by at most 3 per split. Hence ceil(need / 3) splits are needed."""
    need = objective(mu, k)[3]
    return (need + 2) // 3


def is_anonymous_mu(mu: Dict[int, int], k: int) -> bool:
    return all(c == 0 or c >= k for c in mu.values())


def feasible(mu: Dict[int, int], k: int) -> bool:
    """A graph can be made k-degree anonymous by exclusive splits iff the number of isolated
    vertices is 0 or at least k, and either it has no edges or 2|E| >= k."""
    iso = mu.get(0, 0)
    if 0 < iso < k:
        return False
    two_m = sum(d * c for d, c in mu.items())
    return two_m == 0 or two_m >= k


# ----------------------------------------------------------------------------------------------
# Stage A: planning on the degree multiset
# ----------------------------------------------------------------------------------------------

class _Zobrist:
    """Incremental hash of a multiset: XOR of random keys, one per (degree, multiplicity)."""
    def __init__(self, seed: int = 12345):
        self.rng = random.Random(seed)
        self.table: Dict[Tuple[int, int], int] = {}

    def key(self, d: int, c: int) -> int:
        if c == 0:
            return 0
        t = (d, c)
        if t not in self.table:
            self.table[t] = self.rng.getrandbits(64)
        return self.table[t]

    def full(self, mu: Dict[int, int]) -> int:
        h = 0
        for d, c in mu.items():
            h ^= self.key(d, c)
        return h


@dataclass
class _State:
    mu: Dict[int, int]
    plan: List[Tuple[int, int]]
    obj: Tuple[int, int, int, int, int]
    h: int
    imbalance: int = 0          # number of planned moves with a = 1 (they create pendant copies)
    damage: int = 0             # sum of a * D over planned moves (edges moved off high-degree vertices)


@dataclass
class HeuristicStats:
    planner: str = ''
    splits: int = 0
    greedy_splits: Optional[int] = None
    lower_bound: int = 0
    depth_reached: int = 0
    states_expanded: int = 0
    forced_greedy_steps: int = 0
    plan_time: float = 0.0
    realize_time: float = 0.0
    time_elapsed: float = 0.0
    disconnecting_splits: int = 0
    repairs: int = 0
    replans: int = 0
    feasible: bool = True


class Lexicographic_Heuristic:
    """
    Parameters
    ----------
    k : anonymity parameter.
    beam_width : number of states kept per depth (W).
    diversification_pool : number of additional non-improving states kept per depth (P).
    max_stall : number of depths without improvement of the best objective before a forced
        greedy step is added (S_max).
    candidate_vertices : number of vertices of the required degree examined when a move is
        realized on the graph (M).
    community_weight : weight of separating neighbors of the same community, relative to cutting
        an edge between two neighbors (beta).
    order : component order of the lexicographic objective. 'portfolio' (default) runs the beam
        search with 'need-mass' and with 'need' and keeps the shorter plan (ties: fewer pendant
        copies, then less hub damage). 'need-mass' ranks states by
        (need, mass, V_viol, D_def, F_frag); 'need' by (need, V_viol, D_def, F_frag); 'viol' by
        (V_viol, D_def, F_frag, need). need is the total shortfall sum_d min(k - mu(d), mu(d)) over
        deficient degrees d, and mass the total degree held by deficient classes.
    """

    def __init__(self, k: int, r: int = 0, beam_width: int = 20, diversification_pool: int = 20,
                 max_stall: int = 15, candidate_vertices: int = 25, community_weight: float = 0.5,
                 order: str = 'portfolio', max_iterations: Optional[int] = None, seed: int = 0,
                 centrality_samples: int = 200, tiebreak: str = 'pendant', max_repairs: int = 10):
        if r != 0:
            raise ValueError('only r = 0 (exact k-degree anonymity) is supported')
        self.k = k
        self.r = 0
        self.beam_width = beam_width
        self.diversification_pool = diversification_pool
        self.max_stall = max_stall
        self.candidate_vertices = candidate_vertices
        self.community_weight = community_weight
        self.order = order
        self.max_iterations = max_iterations
        self.seed = seed
        self.centrality_samples = centrality_samples
        self.tiebreak = tiebreak
        self.max_repairs = max_repairs
        self._forbidden = set()
        self._allow_equal = False
        self.stats = HeuristicStats()

    # -- ranking -----------------------------------------------------------------------------

    def _rank(self, st: _State):
        v, d, f, n, mass = st.obj
        tb = (st.damage, st.imbalance) if self.tiebreak == 'damage' else (st.imbalance, st.damage)
        if self.order == 'need-mass':
            return (n, mass, v, d, f) + tb
        if self.order == 'need':
            return (n, v, d, f) + tb
        return (v, d, f, n) + tb

    # -- moves -------------------------------------------------------------------------------

    def _moves(self, mu: Dict[int, int]):
        """Moves (D, a) with 1 <= a <= D/2 such that at least one of D, a, D - a is a deficient
        degree, or would become one by the move. Moves that touch no deficient class cannot
        reduce the shortfall and are skipped."""
        k = self.k
        present = [d for d, c in mu.items() if c > 0 and d >= 2]
        deficient = {d for d, c in mu.items() if 0 < c < k and d > 0}
        out = []
        for D in present:
            if D in deficient:
                for a in range(1, D // 2 + 1):
                    out.append((D, a))
                continue
            seen_a = set()
            for t in deficient:
                if t < D:
                    a = min(t, D - t)
                    if a not in seen_a:
                        seen_a.add(a); out.append((D, a))
        if self._forbidden:
            out = [m for m in out if m not in self._forbidden]
        return out

    def _apply(self, st: _State, D: int, a: int, z: _Zobrist) -> _State:
        k = self.k
        mu = st.mu
        b = D - a
        changes = Counter({D: -1})
        changes[a] += 1
        changes[b] += 1
        obj = list(st.obj)
        h = st.h
        new_mu = dict(mu)
        for deg, delta in changes.items():
            old = mu.get(deg, 0)
            new = old + delta
            to, tn = class_terms(deg, old, k), class_terms(deg, new, k)
            for i in range(5):
                obj[i] += tn[i] - to[i]
            h ^= z.key(deg, old) ^ z.key(deg, new)
            if new == 0:
                new_mu.pop(deg, None)
            else:
                new_mu[deg] = new
        return _State(new_mu, st.plan + [(D, a)], tuple(obj), h, st.imbalance + (1 if a == 1 else 0),
                      st.damage + a * D)

    # -- Greedy plan (upper bound) -----------------------------------------------------------

    @staticmethod
    def greedy_plan(G: nx.Graph, k: int) -> Optional[List[Tuple[int, int]]]:
        try:
            import Greedy_Heuristic as gh
        except ImportError:
            return None
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            res = gh.greedy_heuristic(G, k=k)
        if not res['success']:
            return None
        plan = []
        for h in res['history']:
            a, b = h['new_degrees']
            plan.append((h['source_degree'], min(a, b)))
        return plan

    def _forced_greedy_move(self, mu: Dict[int, int]) -> Optional[Tuple[int, int]]:
        """Phase III: a deterministic move for the most deficient class. Create one more vertex of
        that degree from the most frequent larger degree, or, if no larger degree exists, split one
        of its vertices in half."""
        k = self.k
        deficient = sorted((d for d, c in mu.items() if 0 < c < k and d > 0),
                           key=lambda d: (-(k - mu[d]), d))
        for t in deficient:
            sources = [D for D, c in mu.items() if D > t and c > 0]
            if sources:
                D = max(sources, key=lambda D: (mu[D], -D))
                return (D, min(t, D - t))
            if t >= 2:
                return (t, t // 2)
        return None

    def plan(self, mu0: Dict[int, int], upper: Optional[List[Tuple[int, int]]] = None):
        """Returns (plan, planner_used). With order='portfolio', two beam searches are run."""
        if self.order != 'portfolio':
            return self._plan_one(mu0, upper)
        best = None
        for order in ('need-mass', 'need'):
            self.order = order
            try:
                p, used = self._plan_one(mu0, upper)
            finally:
                self.order = 'portfolio'
            if p is None:
                continue
            key = (len(p), sum(1 for _, a in p if a == 1), sum(a * D for D, a in p))
            if best is None or key < best[0]:
                best = (key, p, used)
        if best is None:
            return None, 'none'
        return best[1], best[2]

    def _plan_one(self, mu0: Dict[int, int], upper: Optional[List[Tuple[int, int]]] = None):
        """Beam search on the degree multiset with one objective order."""
        k = self.k
        mu0 = {d: c for d, c in mu0.items() if c > 0}
        if is_anonymous_mu(mu0, k):
            return [], 'lex'
        z = _Zobrist(self.seed)
        start = _State(mu0, [], objective(mu0, k), z.full(mu0))
        ub = len(upper) if upper is not None else None
        # depth limit: never search beyond the Greedy plan; otherwise a generous cap
        two_m = sum(d * c for d, c in mu0.items())
        max_depth = ((ub if self._allow_equal else ub - 1) if ub is not None
                     else (self.max_iterations or max(10, two_m)))
        if self.max_iterations is not None:
            max_depth = min(max_depth, self.max_iterations)
        beam = [start]
        seen = {start.h}
        best_rank = self._rank(start)
        stall = 0
        for depth in range(1, max_depth + 1):
            succ: Dict[int, _State] = {}
            for st in beam:
                for (D, a) in self._moves(st.mu):
                    ns = self._apply(st, D, a, z)
                    self.stats.states_expanded += 1
                    if ns.h in seen:
                        continue
                    old = succ.get(ns.h)
                    if old is None or self._rank(ns) < self._rank(old):
                        succ[ns.h] = ns
                if stall >= self.max_stall:
                    mv = self._forced_greedy_move(st.mu)
                    if mv is not None:
                        ns = self._apply(st, mv[0], mv[1], z)
                        if ns.h not in seen:
                            succ[ns.h] = ns
                            self.stats.forced_greedy_steps += 1
            self.stats.depth_reached = depth
            if not succ:
                break
            goals = [s for s in succ.values() if s.obj[0] == 0]
            if goals:
                return min(goals, key=self._rank).plan, 'lex'
            ranked = sorted(succ.values(), key=self._rank)
            improving = [s for s in ranked if self._rank(s) < best_rank]
            new_beam = ranked[:self.beam_width]
            # diversification pool: best states that are not in the beam, taken from different
            # parents' degree classes so that the beam does not collapse onto one region
            rest = ranked[self.beam_width:]
            pool, used_moves = [], set(m[-1] for m in (s.plan for s in new_beam) if m)
            for s in rest:
                if len(pool) >= self.diversification_pool:
                    break
                if s.plan[-1] not in used_moves:
                    pool.append(s); used_moves.add(s.plan[-1])
            beam = new_beam + pool
            for s in beam:
                seen.add(s.h)
            if improving:
                best_rank = self._rank(improving[0])
                stall = 0
            else:
                stall += 1
        if upper is not None:
            return list(upper), 'greedy'
        return None, 'none'

    # -- Stage B: realization on the graph ---------------------------------------------------

    def _partition(self, H: nx.Graph, v, a: int, comm: Dict, cut_vertex: bool):
        """Split N(v) into X1 (size a) and X2 (size D - a), minimizing the number of edges between
        X1 and X2 plus beta times the number of same-community pairs separated. If v is a cut
        vertex, X1 and X2 must share a component of H - v when possible, so that the graph does
        not lose connectivity."""
        N = sorted(H.adj[v])
        D = len(N)
        Nset = set(N)
        nb = {u: (H.adj[u].keys() & Nset) for u in N}
        cu = {u: comm.get(u, -1) for u in N}
        beta = self.community_weight
        comp = None
        if cut_vertex:
            Hv = H.copy()
            Hv.remove_node(v)
            comp, csize = {}, {}
            for i, c in enumerate(nx.connected_components(Hv)):
                hit = c & Nset
                if hit:
                    csize[i] = len(c)
                for u in hit:
                    comp[u] = i
                if len(comp) == D:
                    break

        def cost(X1: set) -> float:
            cut = sum(1 for u in X1 for w in nb[u] if w not in X1)
            sep = 0
            if beta:
                c1 = Counter(cu[u] for u in X1)
                c2 = Counter(cu[u] for u in N if u not in X1)
                sep = sum(c1[c] * c2[c] for c in c1 if c != -1)
            pen = 0
            if comp is not None:
                s1 = {comp[u] for u in X1}
                s2 = {comp[u] for u in N if u not in X1}
                if not (s1 & s2):
                    # the split disconnects the graph: detach as few vertices as possible
                    side1 = 1 + sum(csize[c] for c in s1)
                    side2 = 1 + sum(csize[c] for c in s2)
                    pen = 10 ** 6 + 10 ** 3 * min(side1, side2)
            return cut + beta * sep + pen

        def reconnect(X1, c):
            # if the partition disconnects the graph but some component of H - v holds two or more
            # neighbors of v, swap one neighbor of such a component into X1 so that both copies
            # touch it; keep the cheapest such swap
            if comp is None or c < 10 ** 6:
                return X1, c
            groups = defaultdict(list)
            for u in N:
                groups[comp[u]].append(u)
            best_X, best_c = X1, c
            for cid, members in groups.items():
                in2 = [u for u in members if u not in X1]
                if len(members) < 2 or not in2:
                    continue
                if len(in2) == len(members) and len(in2) < 2:
                    continue
                for u in in2[:50] if len(in2) > 1 else []:
                    for x in list(X1)[:50]:
                        Y = (X1 - {x}) | {u}
                        cy = cost(Y)
                        if cy < best_c:
                            best_X, best_c = Y, cy
            return best_X, best_c

        if a == 1:
            best = min(N, key=lambda u: (cost({u}), u if not isinstance(u, str) else 0))
            X1 = {best}
            return reconnect(X1, cost(X1))
        # greedy growth from a few seeds, then one pass of pairwise swaps
        seeds = sorted(N, key=lambda u: (len(nb[u]), cu[u]))[:min(4, D)]
        best_X, best_c = None, None
        for s in seeds:
            X1 = {s}
            while len(X1) < a:
                cand = max((u for u in N if u not in X1),
                           key=lambda u: (len(nb[u] & X1) - len(nb[u] - X1) +
                                          beta * (sum(1 for x in X1 if cu[x] == cu[u] and cu[u] != -1)),
                                          -len(nb[u])))
                X1.add(cand)
            c = cost(X1)
            if best_c is None or c < best_c:
                best_X, best_c = X1, c
        X1 = set(best_X)
        improved = True
        passes = 0
        while improved and passes < 2 and D <= 200:
            improved = False
            passes += 1
            for x in list(X1):
                for y in N:
                    if y in X1:
                        continue
                    Y = (X1 - {x}) | {y}
                    cy = cost(Y)
                    if cy < best_c:
                        X1, best_c, improved = Y, cy, True
                        break
        return reconnect(X1, best_c)

    def realize(self, G: nx.Graph, plan: List[Tuple[int, int]], comm: Optional[Dict] = None):
        """Apply the planned moves to a copy of G. Returns (H, history). For each move, the copy
        with the larger part keeps the identifier of the split vertex."""
        H = G.copy()
        if comm is None:
            comm = {}
            try:
                for i, c in enumerate(nx.community.greedy_modularity_communities(G)):
                    for x in c:
                        comm[x] = i
            except Exception:
                comm = {}
        else:
            comm = dict(comm)
        # approximate betweenness, computed once on G; copies inherit the value of the split vertex
        if self.centrality_samples:
            ks = min(self.centrality_samples, G.number_of_nodes())
            bc = dict(nx.betweenness_centrality(G, k=ks, seed=self.seed)) if ks > 1 else {}
        else:
            bc = {}
        next_id = max((x for x in H.nodes if isinstance(x, int)), default=-1) + 1
        buckets = defaultdict(set)
        for x, d in H.degree():
            buckets[d].add(x)
        history = []
        M = self.candidate_vertices
        plan = list(plan)
        repairs = 0
        idx = 0
        while idx < len(plan):
            D, a = plan[idx]
            cands = buckets.get(D)
            if not cands:
                raise RuntimeError(f'no vertex of degree {D} available')
            cut = set(nx.articulation_points(H))
            pool = sorted(cands, key=lambda x: (x in cut, nx.triangles(H, x), bc.get(x, 0.0), x))[:M]
            best = None
            for x in pool:
                X1, c = self._partition(H, x, a, comm, x in cut)
                key = (c, x in cut, bc.get(x, 0.0), x)
                if best is None or key < best[0]:
                    best = (key, x, X1)
            _, v, X1 = best
            if best[0][0] >= 10 ** 6 and repairs < self.max_repairs:
                # every examined way of making this move disconnects the graph: forbid the move and
                # re-plan the remaining splits from the current degree list, with no more splits
                # than the plan has left
                repairs += 1
                self.stats.repairs += 1
                self._forbidden.add((D, a))
                rest = plan[idx:]
                mu_now = dict(Counter(d for _, d in H.degree()))
                self._allow_equal = True
                try:
                    new_rest, used = self.plan(mu_now, rest)
                finally:
                    self._allow_equal = False
                if used != 'greedy' and new_rest is not None and len(new_rest) <= len(rest):
                    plan = plan[:idx] + list(new_rest)
                    self.stats.replans += 1
                    continue
            N = set(H.adj[v])
            X2 = N - X1
            w = next_id; next_id += 1
            before = nx.number_connected_components(H) if v in cut else None
            H.remove_edges_from([(v, u) for u in X1])
            H.add_node(w)
            H.add_edges_from([(w, u) for u in X1])
            comm[w] = comm.get(v, -1)
            if v in bc:
                bc[w] = bc[v]
            if before is not None and nx.number_connected_components(H) > before:
                self.stats.disconnecting_splits += 1
            buckets[D].discard(v)
            buckets[len(X2)].add(v)
            buckets[len(X1)].add(w)
            history.append({'vertex': v, 'new_vertex': w, 'source_degree': D,
                            'new_degrees': (len(X2), len(X1))})
            idx += 1
        self._forbidden = set()
        self.final_plan = plan
        return H, history

    # -- full pipeline -----------------------------------------------------------------------

    def anonymize(self, G: nx.Graph, comm: Optional[Dict] = None) -> Dict:
        t0 = time.time()
        self.stats = HeuristicStats()
        mu = dict(Counter(d for _, d in G.degree()))
        self.stats.lower_bound = lower_bound(mu, self.k)
        if not feasible(mu, self.k):
            self.stats.feasible = False
            self.stats.time_elapsed = time.time() - t0
            return {'graph': G.copy(), 'success': False, 'splits': 0, 'plan': [], 'history': [],
                    'stats': self.stats}
        upper = self.greedy_plan(G, self.k)
        self.stats.greedy_splits = len(upper) if upper is not None else None
        plan, used = self.plan(mu, upper)
        if plan is None:
            # safety net: every vertex of degree >= 2 can be split down to degree 1, which gives
            # 2|E| vertices of degree 1; this is anonymous because 2|E| >= k (feasibility)
            plan, used = self._split_all_plan(mu), 'safety'
        self.stats.planner = used
        self.stats.plan_time = time.time() - t0
        t1 = time.time()
        H, history = self.realize(G, plan, comm)
        plan = self.final_plan
        self.stats.realize_time = time.time() - t1
        self.stats.splits = len(plan)
        self.stats.time_elapsed = time.time() - t0
        ok = is_anonymous_mu(dict(Counter(d for _, d in H.degree())), self.k)
        return {'graph': H, 'success': ok, 'splits': len(plan), 'plan': plan, 'history': history,
                'stats': self.stats}

    @staticmethod
    def _split_all_plan(mu: Dict[int, int]) -> List[Tuple[int, int]]:
        plan = []
        work = Counter(mu)
        stack = [d for d, c in work.items() for _ in range(c) if d >= 2]
        while stack:
            D = stack.pop()
            plan.append((D, 1))
            if D - 1 >= 2:
                stack.append(D - 1)
        return plan

    def get_statistics(self) -> Dict:
        return dict(self.stats.__dict__)
