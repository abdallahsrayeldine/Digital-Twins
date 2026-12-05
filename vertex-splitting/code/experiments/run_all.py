# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Full evaluation used in the paper. Resumable: one JSON file per run in --out.

  python experiments/run_all.py --part splitting   # Lexicographic + Greedy, real and synthetic
  python experiments/run_all.py --part lt-real     # Liu and Terzi on the real networks (5 seeds)
  python experiments/run_all.py --part lt-syn      # Liu and Terzi on the synthetic graphs (5 seeds)
"""
import argparse, io, contextlib, json, os, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import networkx as nx
import Real_Data_Experiment as R
import runners

DATASETS = ['football', 'polbooks', 'polblogs', 'erdos']
KS = [2, 3, 5]
LT_SEEDS = [0, 1, 2, 3, 4]
SYN_P = [0.01, 0.04, 0.10]
SYN_N, SYN_PER, SYN_K = 100, 33, 5


def load_real(name, data_dir):
    with contextlib.redirect_stdout(io.StringIO()):
        return R.DatasetLoader(data_dir=data_dir).load(name)[0]


def synthetic(p, i):
    # identical to Synthetic_Data_Experiment.GnpBenchmarkRunner.generate_graph and its seeds
    G = nx.gnp_random_graph(SYN_N, p, seed=int(p * 100) + i)
    G.remove_edges_from(nx.selfloop_edges(G))
    G.remove_nodes_from(list(nx.isolates(G)))
    return nx.convert_node_labels_to_integers(G, first_label=0)


def orig_measures(tag, G, out):
    f = os.path.join(out, f'orig_{tag}.json')
    if os.path.exists(f):
        return json.load(open(f))
    m = R.UtilityMeasures.compute_all(G)
    json.dump(m, open(f, 'w'))
    return m


def record(G, res, k, orig, extra):
    H = res['graph']
    rec = dict(extra)
    rec.update({'success': bool(res['success']), 'time': res['time'], 'metadata': res['metadata'],
                'n0': G.number_of_nodes(), 'm0': G.number_of_edges(),
                'nodes_added': H.number_of_nodes() - G.number_of_nodes(),
                'components_before': nx.number_connected_components(G),
                'components_after': nx.number_connected_components(H),
                'anonymous': runners.is_k_anonymous(H, k)})
    if res['success']:
        m = R.UtilityMeasures.compute_all(H)
        rec['measures'] = m
        rec['errors'] = {x: abs(orig[x] - m[x]) / (abs(orig[x]) + 1e-10) for x in orig}
        rec['avg_error'] = float(np.mean(list(rec['errors'].values())))
        rec['precision_error'] = R.ClusteringAnalysis.precision_error(G, H)
    return rec


def run(tag, G, k, algo, seed, out, orig):
    name = f'{tag}_k{k}_{algo}' + (f'_s{seed}' if seed is not None else '') + '.json'
    f = os.path.join(out, name)
    if os.path.exists(f):
        return
    if algo == 'lex':
        res = runners.run_lexicographic(G, k)
    elif algo == 'greedy':
        res = runners.run_greedy_splitting(G, k)
    else:
        res = runners.run_liu_terzi(G, k, seed=seed)
    rec = record(G, res, k, orig, {'graph': tag, 'k': k, 'algo': algo, 'seed': seed})
    json.dump(rec, open(f, 'w'), default=float, indent=1)
    print(time.strftime('%H:%M:%S'), name, 'ok' if rec['success'] else 'FAIL',
          'time %.2f' % rec['time'], 'err', rec.get('avg_error'), 'prec', rec.get('precision_error'),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=['splitting', 'lt-real', 'lt-syn'])
    ap.add_argument('--out', default=os.path.join(HERE, '..', '..', 'results', 'raw'))
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'datasets', 'new'))
    ap.add_argument('--no-real', action='store_true', help='synthetic graphs only (no downloaded networks)')
    a = ap.parse_args()
    if a.part.startswith('lt') and runners.kd is None:
        print('SKIPPED', a.part, '- the Liu-Terzi baseline is not installed (see README)')
        return
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.part in ('splitting', 'lt-real') and not a.no_real:
        for ds in DATASETS:
            G = load_real(ds, a.data)
            orig = orig_measures(ds, G, out)
            for k in KS:
                if a.part == 'splitting':
                    run(ds, G, k, 'lex', None, out, orig)
                    run(ds, G, k, 'greedy', None, out, orig)
                else:
                    for s in LT_SEEDS:
                        run(ds, G, k, 'lt', s, out, orig)
    if a.part in ('splitting', 'lt-syn'):
        for p in SYN_P:
            for i in range(SYN_PER):
                G = synthetic(p, i)
                tag = f'gnp_p{p}_i{i}'
                orig = orig_measures(tag, G, out)
                if a.part == 'splitting':
                    run(tag, G, SYN_K, 'lex', None, out, orig)
                    run(tag, G, SYN_K, 'greedy', None, out, orig)
                else:
                    for s in LT_SEEDS:
                        run(tag, G, SYN_K, 'lt', s, out, orig)
    print('PART DONE', a.part, flush=True)


if __name__ == '__main__':
    main()
