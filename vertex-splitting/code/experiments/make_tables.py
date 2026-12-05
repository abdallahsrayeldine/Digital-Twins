# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Builds every results table of the paper from the JSON files written by run_all.py.

  python experiments/make_tables.py --res <results dir> --out <dir for .tex snippets>

Conventions
- A run is successful only if its output graph is k-degree anonymous.
- Liu and Terzi is randomized: values are means over its successful seeds; a configuration is
  reported as failed if no seed succeeds.
- Dataset averages over k use only the k values where the method succeeded; footnotes mark them.
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np

DS = ['football', 'polbooks', 'polblogs', 'erdos']
DSN = {'football': 'Football', 'polbooks': 'Polbooks', 'polblogs': 'Polblogs', 'erdos': 'Erd\\H{o}s'}
KS = [2, 3, 5]
ALG = ['lex', 'greedy', 'lt']
MEAS = ['largest_eigenvalue', 'algebraic_connectivity', 'avg_shortest_path', 'harmonic_mean_dist',
        'modularity', 'transitivity', 'subgraph_centrality']
MEASN = ['Largest eigenvalue', 'Algebraic connectivity', 'Avg.\\ shortest path',
         'Harmonic mean distance', 'Modularity', 'Transitivity', 'Subgraph centrality']
OVERFLOW = 1e3   # a relative error above this comes from an algebraic connectivity of zero


def load(res):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(res, '*_k*_*.json')):
        r = json.load(open(f))
        runs[(r['graph'], r['k'], r['algo'])].append(r)
    return runs


def ok(rs):
    return [r for r in rs if r['success'] and r['anonymous']]


def cell(runs, g, k, a, field):
    rs = ok(runs.get((g, k, a), []))
    if not rs:
        return None
    return float(np.mean([field(r) for r in rs]))


def ops(r):
    if r['algo'] == 'lt':
        return r['metadata']['edges_added'] + r['metadata']['edges_removed']
    return r['metadata']['splits']


def fmt(x, nd=3):
    if x is None:
        return '--'
    if x > OVERFLOW:
        return '$\\dagger$'
    return f'{x:.{nd}f}'


def summary(runs):
    S = {}
    for g in DS:
        for k in KS:
            for a in ALG:
                S[(g, k, a)] = {
                    'n_ok': len(ok(runs.get((g, k, a), []))), 'n': len(runs.get((g, k, a), [])),
                    'util': cell(runs, g, k, a, lambda r: r['avg_error']),
                    'prec': cell(runs, g, k, a, lambda r: r['precision_error']),
                    'ops': cell(runs, g, k, a, ops),
                    'time': cell(runs, g, k, a, lambda r: r['time']),
                    'comp': cell(runs, g, k, a, lambda r: r['components_after']),
                    'lb': cell(runs, g, k, a, lambda r: r['metadata'].get('lower_bound', 0) or 0),
                }
    return S


def avg_over_k(S, g, a, key):
    v = [S[(g, k, a)][key] for k in KS if S[(g, k, a)][key] is not None]
    ks = [k for k in KS if S[(g, k, a)][key] is not None]
    return (float(np.mean(v)) if v else None), ks


def table_avg(S, key, caption, label):
    lines = ['\\begin{table}[htb!]', '  \\centering', f'  \\caption{{{caption}}}', f'  \\label{{{label}}}',
             '  \\small', '  \\begin{tabular}{lrrr}', '    \\toprule',
             '    \\textbf{Dataset} & \\textbf{Lexicographic} & \\textbf{Greedy} & \\textbf{Liu \\& Terzi} \\\\',
             '    \\midrule']
    notes = set()
    for g in DS:
        row = [DSN[g]]
        vals = {}
        for a in ALG:
            v, ks = avg_over_k(S, g, a, key)
            vals[a] = v
        finite = {a: v for a, v in vals.items() if v is not None and v <= OVERFLOW}
        best = min(finite.values()) if finite else None
        for a in ALG:
            v, ks = avg_over_k(S, g, a, key)
            s = fmt(v)
            if v is not None and best is not None and abs(v - best) < 5e-4:
                s = f'\\textbf{{{s}}}'
            if v is not None and ks != KS:
                s += '$^{*}$'
                notes.add(f'$^{{*}}$ only $k\\in\\{{{",".join(map(str, ks))}\\}}$')
            if v is not None and v > OVERFLOW:
                notes.add('$\\dagger$ algebraic connectivity overflow')
            row.append(s)
        lines.append('    ' + ' & '.join(row) + ' \\\\')
    lines.append('    \\bottomrule')
    if notes:
        lines.append('    \\multicolumn{4}{l}{\\small ' + '; '.join(sorted(notes)) + '.}')
    lines += ['  \\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


def table_ops(S):
    lines = ['\\begin{table}[htb!]', '  \\centering',
             '  \\caption{Number of node splits per anonymity level $k$ for the Lexicographic (L) and Greedy (G) '
             'heuristics, with the lower bound LB $=\\lceil R/3\\rceil$ of Lemma~\\ref{lem:lb}. Liu and Terzi (LT): mean number '
             'of edge additions and deletions.}',
             '  \\label{tab:splits}', '  \\small', '  \\setlength{\\tabcolsep}{3pt}',
             '  \\begin{tabular}{l|rrrr|rrrr|rrrr}', '    \\toprule',
             '    & \\multicolumn{4}{c|}{$k=2$} & \\multicolumn{4}{c|}{$k=3$} & \\multicolumn{4}{c}{$k=5$} \\\\',
             '    \\textbf{Dataset} & LB & L & G & LT & LB & L & G & LT & LB & L & G & LT \\\\', '    \\midrule']
    for g in DS:
        row = [DSN[g]]
        for k in KS:
            lb = S[(g, k, 'lex')]['lb']
            row.append('--' if lb is None else f'{int(round(lb))}')
            for a in ALG:
                v = S[(g, k, a)]['ops']
                row.append('--' if v is None else (f'{int(round(v))}' if a != 'lt' else f'{v:.0f}'))
        lines.append('    ' + ' & '.join(row) + ' \\\\')
    lines += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


def table_time(S):
    lines = ['\\begin{table}[htb!]', '  \\centering',
             '  \\caption{Execution time (seconds) per run; Liu and Terzi: mean over seeds.}',
             '  \\label{tab:time}', '  \\small', '  \\begin{tabular}{llrrr}', '    \\toprule',
             '    \\textbf{Dataset} & $k$ & \\textbf{Lexicographic} & \\textbf{Greedy} & \\textbf{Liu \\& Terzi} \\\\',
             '    \\midrule']
    for i, g in enumerate(DS):
        if i:
            lines.append('    \\addlinespace')
        for k in KS:
            row = [DSN[g], str(k)] + [fmt(S[(g, k, a)]['time'], 3) for a in ALG]
            lines.append('    ' + ' & '.join(row) + ' \\\\')
    lines += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


def table_permeasure(runs, g='football', k=3):
    lines = ['\\begin{table}[htb!]', '  \\centering',
             f'  \\caption{{Per-measure utility error, {DSN[g]} network, $k={k}$.}}', '  \\label{tab:permeasure}',
             '  \\small', '  \\begin{tabular}{lrrr}', '    \\toprule',
             '    \\textbf{Measure} & \\textbf{Lexicographic} & \\textbf{Greedy} & \\textbf{Liu \\& Terzi} \\\\',
             '    \\midrule']
    for m, mn in zip(MEAS, MEASN):
        vals = [cell(runs, g, k, a, lambda r, m=m: r['errors'][m]) for a in ALG]
        best = min((v for v in vals if v is not None), default=None)
        row = [mn] + [(f'\\textbf{{{fmt(v)}}}' if v is not None and best is not None and abs(v - best) < 5e-4 else fmt(v)) for v in vals]
        lines.append('    ' + ' & '.join(row) + ' \\\\')
    lines += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


def synthetic(runs):
    rows = {}
    for p in [0.10, 0.04, 0.01]:
        for a in ALG:
            per_graph = []
            fails = 0
            n = 0
            for i in range(33):
                g = f'gnp_p{p}_i{i}'
                rs = runs.get((g, 5, a), [])
                if not rs:
                    continue
                n += 1
                o = ok(rs)
                if not o:
                    fails += 1
                    continue
                per_graph.append({'time': np.mean([r['time'] for r in o]),
                                  'util': np.mean([r['avg_error'] for r in o]),
                                  'prec': np.mean([r['precision_error'] for r in o]),
                                  'ops': np.mean([ops(r) for r in o])})
            def m(key, finite=False):
                v = [x[key] for x in per_graph if (not finite or x[key] <= OVERFLOW)]
                return (float(np.mean(v)) if v else None), len(v)
            rows[(p, a)] = {'n': n, 'fails': fails, 'time': m('time')[0], 'util': m('util')[0],
                            'util_finite': m('util', True), 'prec': m('prec')[0], 'ops': m('ops')[0]}
    return rows


def table_synthetic(rows):
    lines = ['\\begin{table}[htb!]', '\\centering',
             '\\caption{Averages over the 33 random graphs per density ($n=100$, $k=5$). Operations: splits for '
             'the splitting methods, edge additions and deletions for Liu and Terzi.}',
             '\\label{tab:graph_comparison}', '\\small', '\\setlength{\\tabcolsep}{4pt}',
             '\\begin{tabular}{llrrrrr}', '\\toprule',
             'Density & Algorithm & Fail & Time (s) & Avg error & Prec.\\ error & Operations \\\\', '\\midrule']
    name = {'lex': 'Lexicographic', 'greedy': 'Greedy', 'lt': 'Liu \\& Terzi'}
    notes = []
    for p in [0.10, 0.04, 0.01]:
        for j, a in enumerate(ALG):
            r = rows[(p, a)]
            util = r['util']
            us = fmt(util, 3)
            if util is not None and util > OVERFLOW:
                fv, fn = r['util_finite']
                us = f'{fmt(fv, 3)}$^{{\\dagger}}$'
                notes.append(f'$p={p:.2f}$: {r["n"] - r["fails"] - fn} graphs with algebraic '
                             f'connectivity overflow excluded')
            lines.append(('$p=%.2f$' % p if j == 0 else '') + f' & {name[a]} & {r["fails"]} & '
                         f'{fmt(r["time"], 3)} & {us} & {fmt(r["prec"], 3)} & {fmt(r["ops"], 2)} \\\\')
        lines.append('\\midrule' if p != 0.01 else '\\bottomrule')
    if notes:
        lines.append('\\multicolumn{7}{p{0.95\\linewidth}}{\\small $^{\\dagger}$ Liu and Terzi, ' + '; '.join(notes) + '.}\\\\')
    lines += ['\\end{tabular}', '\\end{table}']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.res)
    S = summary(runs)
    files = {
        'tab_utility.tex': table_avg(S, 'util', 'Average utility error per dataset, averaged over $k\\in\\{2,3,5\\}$. '
                                     'Lower is better.', 'tab:utility'),
        'tab_clustering.tex': table_avg(S, 'prec', 'Average precision error per dataset, averaged over '
                                        '$k\\in\\{2,3,5\\}$. Lower is better.', 'tab:clustering'),
        'tab_splits.tex': table_ops(S),
        'tab_time.tex': table_time(S),
        'tab_permeasure.tex': table_permeasure(runs),
        'tab_synthetic.tex': table_synthetic(synthetic(runs)),
    }
    for fn, txt in files.items():
        open(os.path.join(a.out, fn), 'w').write(txt + '\n')
    # machine-readable summary used to check the numbers quoted in the text
    flat = {f'{g}|{k}|{al}': v for (g, k, al), v in S.items()}
    syn = {f'{p}|{al}': v for (p, al), v in synthetic(runs).items()}
    json.dump({'real': flat, 'synthetic': syn}, open(os.path.join(a.out, 'summary.json'), 'w'),
              indent=1, default=float)
    print('wrote', ', '.join(files))


if __name__ == '__main__':
    main()
