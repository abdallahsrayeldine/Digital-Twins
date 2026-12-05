# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
"""Degree-distribution figures of the paper, computed from the dataset files.

  python experiments/make_figures.py --out <dir>
"""
import argparse, io, contextlib, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import Real_Data_Experiment as R


def load(name, data):
    with contextlib.redirect_stdout(io.StringIO()):
        return R.DatasetLoader(data_dir=data).load(name)[0]


def style(ax, title, xlabel):
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel('Fraction of nodes', fontsize=10)
    ax.grid(axis='y', color='#dddddd', linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'datasets', 'new'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    color = '#4a86b8'

    G = load('football', a.data)
    deg = Counter(d for _, d in G.degree())
    n = G.number_of_nodes()
    xs = list(range(min(deg), max(deg) + 1))
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.bar(xs, [deg.get(x, 0) / n for x in xs], color=color, width=0.8)
    ax.set_xticks(xs)
    style(ax, 'Degree distribution of the Football network', 'Node degree')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'football_degree_distribution.pdf'))
    plt.close(fig)

    G = load('erdos', a.data)
    d = np.array([x for _, x in G.degree()])
    bins = np.unique(np.round(np.logspace(0, np.log10(d.max() + 1), 16)).astype(int))
    h, edges = np.histogram(d, bins=bins)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.bar(edges[:-1], h / len(d), width=np.diff(edges) * 0.85, align='edge', color=color)
    ax.set_xscale('log')
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_xticklabels(['1', '2', '5', '10', '20', '50', '100', '200', '500'])
    style(ax, 'Degree distribution of the Erdős network', 'Node degree (log scale, logarithmic bins)')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'erdos_degree_distribution.pdf'))
    plt.close(fig)
    print('wrote figures to', a.out)


if __name__ == '__main__':
    main()
