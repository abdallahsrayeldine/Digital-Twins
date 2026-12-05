# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Reference split counts for small instances (evaluation only; not part of any algorithm).

Iterative-deepening depth-first search on the degree multiset, with the lower bound
ceil(need/3) for pruning. Moves are restricted to splits that touch a deficient degree class
(as source, or as one of the two new degrees), so the value found is the smallest number of such
splits; it is reported as a reference value, not as a proven optimum. The lower bound
ceil(need/3) is a proven bound.

  python experiments/reference_search.py --res <results dir> --time-limit 300
"""
import argparse, io, contextlib, json, os, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import Lexicographic_Heuristic as L
from run_all import load_real, synthetic, SYN_P, SYN_PER


def ida(mu, k, maxd, tl):
    t0 = time.time()

    def moves(m):
        defic = {d for d, c in m.items() if 0 < c < k}
        for D in [d for d, c in m.items() if c > 0 and d >= 2]:
            for a in range(1, D // 2 + 1):
                if D in defic or a in defic or (D - a) in defic:
                    yield D, a

    def apply(m, D, a):
        n = dict(m); n[D] -= 1
        if n[D] == 0:
            del n[D]
        n[a] = n.get(a, 0) + 1; n[D - a] = n.get(D - a, 0) + 1
        return n

    for depth in range(L.lower_bound(mu, k), maxd + 1):
        seen = {}

        def dfs(m, g):
            if time.time() - t0 > tl:
                raise TimeoutError
            if L.is_anonymous_mu(m, k):
                return True
            if g + L.lower_bound(m, k) > depth:
                return False
            key = tuple(sorted(m.items()))
            if seen.get(key, 10 ** 9) <= g:
                return False
            seen[key] = g
            return any(dfs(apply(m, D, a), g + 1) for D, a in moves(m))
        if dfs(dict(mu), 0):
            return depth
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--time-limit', type=float, default=300)
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'datasets', 'new'))
    a = ap.parse_args()
    out = os.path.join(a.res, 'reference_splits.json')
    ref = json.load(open(out)) if os.path.exists(out) else {}
    jobs = [(ds, k, load_real(ds, a.data)) for ds in ['football', 'polbooks'] for k in [2, 3, 5]]
    jobs += [(f'gnp_p{p}_i{i}', 5, synthetic(p, i)) for p in SYN_P for i in range(SYN_PER)]
    for tag, k, G in jobs:
        key = f'{tag}|{k}'
        if key in ref:
            continue
        mu = dict(Counter(d for _, d in G.degree()))
        t = time.time()
        try:
            v = ida(mu, k, 60, a.time_limit)
        except TimeoutError:
            v = None
        ref[key] = {'reference': v, 'lower_bound': L.lower_bound(mu, k), 'seconds': time.time() - t}
        json.dump(ref, open(out, 'w'), indent=1)
        print(key, ref[key], flush=True)
    print('REF DONE', flush=True)


if __name__ == '__main__':
    main()
