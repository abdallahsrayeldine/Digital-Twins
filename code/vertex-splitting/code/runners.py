# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# runners.py - common entry points for the three algorithms, used by all experiment scripts.
#
# Every runner returns {'graph', 'time', 'success', 'metadata'}. 'success' is True only if the
# output graph is k-degree anonymous. For both splitting methods, the output graph is relabeled
# with the same identifier rule (the larger copy represents the split vertex, see eval_utils),
# so that the precision error is computed on the same set of original vertices.
import io
import contextlib
import random
import sys
import threading
import time
from collections import Counter

import numpy as np
import networkx as nx

try:
    import Liu_Terzi as kd          # third-party baseline, not distributed with this repository (see README)
except ImportError:
    kd = None
import Greedy_Heuristic as sp
import Lexicographic_Heuristic as lex
import eval_utils as EU


def is_k_anonymous(G, k):
    return all(c >= k for c in Counter(d for _, d in G.degree()).values())


LT_TIME_LIMIT = 900   # seconds; the probing loop of the implementation does not always terminate


def _lt_child(G, k, noise, seed, verbose, conn):
    def work(box):
        try:
            random.seed(seed)
            np.random.seed(seed)
            if verbose:
                box['H'] = kd.liu_terzi(G, k=k, noise=noise, with_deletions=True)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    box['H'] = kd.liu_terzi(G, k=k, noise=noise, with_deletions=True)
        except BaseException as e:  # noqa: BLE001
            box['err'] = f'{type(e).__name__}: {e}'
    sys.setrecursionlimit(1_000_000)
    threading.stack_size(1 << 29)          # 512 MB: the implementation is deeply recursive
    box = {}
    start = time.time()
    t = threading.Thread(target=work, args=(box,))
    t.start(); t.join()
    conn.send((box.get('H'), box.get('err'), time.time() - start))
    conn.close()


def run_liu_terzi(G, k, noise=None, seed=0, verbose=False, time_limit=LT_TIME_LIMIT):
    """Liu and Terzi with edge additions and deletions, in a separate process with a time limit.
    Its random choices are seeded; a run that exceeds the time limit counts as a failure."""
    import multiprocessing as mp
    if kd is None:
        return {'graph': G.copy(), 'time': 0.0, 'success': False,
                'metadata': {'error': 'Liu-Terzi baseline not installed (see README)'}}
    if noise is None:
        noise = max(k, 10)
    ctx = mp.get_context('fork')
    parent, child = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_lt_child, args=(G, k, noise, seed, verbose, child))
    p.start()
    child.close()
    if parent.poll(time_limit):
        H, err, dt = parent.recv()
        p.join()
    else:
        p.kill(); p.join()
        return {'graph': G.copy(), 'time': float(time_limit), 'success': False,
                'metadata': {'error': f'timeout after {time_limit} s', 'seed': seed, 'noise': noise}}
    if H is None:
        return {'graph': G.copy(), 'time': dt, 'success': False,
                'metadata': {'error': err, 'seed': seed, 'noise': noise}}
    res = {'graph': H, 'time': dt, 'success': is_k_anonymous(H, k), 'metadata': {'noise': noise, 'seed': seed}}
    E0 = {frozenset(e) for e in G.edges()}
    E1 = {frozenset(e) for e in H.edges()}
    res['metadata']['edges_added'] = len(E1 - E0)
    res['metadata']['edges_removed'] = len(E0 - E1)
    return res


def run_greedy_splitting(G, k, verbose=False):
    try:
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            r = sp.greedy_heuristic(G, k=k, verbose=verbose)
        dt = time.time() - start
        H = EU.relabel_largest_copy(r['graph'], EU.greedy_history_tuples(r['history']), set(G.nodes))
        return {'graph': H, 'time': dt, 'success': r['success'] and is_k_anonymous(H, k),
                'metadata': {'splits': r['splits']}}
    except Exception as e:
        return {'graph': G.copy(), 'time': 0.0, 'success': False, 'metadata': {'error': str(e)}}


def run_lexicographic(G, k, verbose=False, **params):
    try:
        solver = lex.Lexicographic_Heuristic(k=k, **params)
        r = solver.anonymize(G)
        H = EU.relabel_largest_copy(r['graph'], EU.lex_history_tuples(r['history']), set(G.nodes))
        st = solver.get_statistics()
        return {'graph': H, 'time': st['time_elapsed'], 'success': r['success'] and is_k_anonymous(H, k),
                'metadata': {'splits': r['splits'], 'planner': st['planner'],
                             'greedy_splits': st['greedy_splits'], 'lower_bound': st['lower_bound'],
                             'plan_time': st['plan_time'], 'realize_time': st['realize_time'],
                             'forced_greedy_steps': st['forced_greedy_steps'],
                             'disconnecting_splits': st['disconnecting_splits']}}
    except Exception as e:
        return {'graph': G.copy(), 'time': 0.0, 'success': False, 'metadata': {'error': str(e)}}
