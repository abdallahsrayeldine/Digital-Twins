# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# Synthetic_Data_Experiment.py - Benchmark on Erds-Renyi G(n,p) random graphs
#
# Generates 99 random graphs with n=100 nodes across three densities:
#   1. dense (p=0.10) - 33 graphs
#   2. intermediate (p=0.04) - 33 graphs
#   3. sparse (p=0.01) - 33 graphs
#
# Anonymizes each with k=5 using Greedy Heuristic, Liu & Terzi, and Lexicographic Heuristic.
# Accumulates and groups results by graph density type.

import networkx as nx
import numpy as np
import pandas as pd
import time
import os
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import adjusted_rand_score
import json

# Import the three algorithm modules
import Greedy_Heuristic as sp
import Lexicographic_Heuristic as dbavso
import runners

# 
# UTILITY MEASURES & CLUSTERING

ALG_CONN_TIME_LIMIT = 120  # seconds


def _alg_conn_child(G, conn):
    try:
        conn.send(('ok', float(nx.algebraic_connectivity(G))))
    except Exception as e:
        conn.send(('err', str(e)))
    conn.close()


def _algebraic_connectivity(G):
    """nx.algebraic_connectivity (default solver). Its iterative solver occasionally fails to
    converge; if it has not finished within ALG_CONN_TIME_LIMIT seconds, the second-smallest
    Laplacian eigenvalue is computed exactly with a dense eigensolver instead."""
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    parent, child = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_alg_conn_child, args=(G, child))
    p.start(); child.close()
    if parent.poll(ALG_CONN_TIME_LIMIT):
        status, val = parent.recv(); p.join()
        return val if status == 'ok' else 0.0
    p.kill(); p.join()
    if not nx.is_connected(G):
        return 0.0
    Lm = nx.laplacian_matrix(G).toarray().astype(float)
    return float(np.sort(np.linalg.eigvalsh(Lm))[1])


# 

class UtilityMeasures:
    @staticmethod
    def largest_eigenvalue_adjacency(G):
        if G.number_of_nodes() == 0: return 0.0
        try:
            A = nx.adjacency_matrix(G).todense()
            return float(np.max(np.abs(np.linalg.eigvalsh(A))))
        except: return 0.0

    @staticmethod
    def second_smallest_laplacian(G):
        if G.number_of_nodes() < 2: return 0.0
        return _algebraic_connectivity(G)
    
    @staticmethod
    def average_shortest_path(G):
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 2: return 0.0
        try: return nx.average_shortest_path_length(G)
        except: return 0.0

    @staticmethod
    def harmonic_mean_shortest_distance(G):
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        if G.number_of_nodes() < 2: return 0.0
        try:
            distances = []
            for node in G.nodes():
                lengths = nx.single_source_shortest_path_length(G, node)
                distances.extend([d for d in lengths.values() if d > 0])
            return float(stats.hmean(distances)) if distances else 0.0
        except: return 0.0

    @staticmethod
    def modularity(G):
        if G.number_of_nodes() < 2: return 0.0
        try:
            comms = nx.community.greedy_modularity_communities(G)
            return nx.community.modularity(G, comms)
        except: return 0.0

    @staticmethod
    def transitivity(G):
        try: return nx.transitivity(G)
        except: return 0.0

    @staticmethod
    def subgraph_centrality(G):
        if G.number_of_nodes() == 0: return 0.0
        try:
            sc = nx.subgraph_centrality(G)
            return float(np.mean(list(sc.values())))
        except: return 0.0

    @classmethod
    def compute_all(cls, G):
        return {
            'largest_eigenvalue': cls.largest_eigenvalue_adjacency(G),
            'algebraic_connectivity': cls.second_smallest_laplacian(G),
            'avg_shortest_path': cls.average_shortest_path(G),
            'harmonic_mean_dist': cls.harmonic_mean_shortest_distance(G),
            'modularity': cls.modularity(G),
            'transitivity': cls.transitivity(G),
            'subgraph_centrality': cls.subgraph_centrality(G)
        }

class ClusteringAnalysis:
    @staticmethod
    def precision_error(G_original, G_anonymized):
        try:
            com_orig = list(nx.community.greedy_modularity_communities(G_original))
            com_anon = list(nx.community.greedy_modularity_communities(G_anonymized))
            orig_nodes = set(G_original.nodes())
            map_orig = {n: i for i, c in enumerate(com_orig) for n in c}
            map_anon = {n: i for i, c in enumerate(com_anon) for n in c if n in orig_nodes}
            common = list(orig_nodes & set(map_anon.keys()))
            if len(common) < 2: return 1.0
            labels_orig = [map_orig[n] for n in common]
            labels_anon = [map_anon[n] for n in common]
            ari = adjusted_rand_score(labels_orig, labels_anon)
            return 1.0 - max(0.0, ari)
        except: return 1.0


# 
# ALGORITHM RUNNERS
# 

class AlgorithmRunner:
    """Thin wrappers around runners.py (shared by all experiment scripts)."""
    @staticmethod
    def run_liu_terzi(G, k, noise=None, verbose=False, seed=0):
        return runners.run_liu_terzi(G, k, noise=noise, seed=seed, verbose=verbose)

    @staticmethod
    def run_greedy_splitting(G, k, verbose=False):
        return runners.run_greedy_splitting(G, k, verbose=verbose)

    @staticmethod
    def run_dbavso(G, k, r=0, verbose=False):
        return runners.run_lexicographic(G, k, verbose=verbose)


# 
# UPDATED G(n,p) BENCHMARK RUNNER (Density Grouped)
# 

class GnpBenchmarkRunner:
    ALGORITHMS = {
        'greedy_split':  {'name': 'Greedy Heuristic',          'runner': AlgorithmRunner.run_greedy_splitting, 'color': '#ff7f0e', 'marker': 's'},
        'liu_terzi':     {'name': 'Liu & Terzi',               'runner': AlgorithmRunner.run_liu_terzi,        'color': '#1f77b4', 'marker': 'o'},
        'dbavso':        {'name': 'Lexicographic Heuristic',   'runner': AlgorithmRunner.run_dbavso,           'color': '#d62728', 'marker': 'D'},
    }

    def __init__(self, n=100, k=5, graphs_per_type=33, output_dir='./results_gnp', r_parameter=0):
        self.n = n
        self.k = k
        self.graphs_per_type = graphs_per_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.r_parameter = r_parameter
        self.results = []
        
        # Literature-backed definitions of density based on probability p
        self.density_profiles = {
            'Dense': 0.10,
            'Intermediate': 0.04,
            'Sparse':  0.01
        }

    def generate_graph(self, p_val, seed=None):
        """Generate a single G(n,p) graph using the specified probability."""
        G = nx.gnp_random_graph(self.n, p_val, seed=seed)
        G.remove_edges_from(nx.selfloop_edges(G))
        isolates = list(nx.isolates(G))
        if isolates: G.remove_nodes_from(isolates)
        G = nx.convert_node_labels_to_integers(G, first_label=0)
        return G

    def run_single(self, graph_id, G_orig, g_type, p_val, verbose=False):
        """Run the 3 algorithms on one graph and return a result dict."""
        orig_measures = UtilityMeasures.compute_all(G_orig)
        algo_results = {}

        for key, algo in self.ALGORITHMS.items():
            if key == 'liu_terzi': res = algo['runner'](G_orig, self.k, verbose=verbose)
            elif key == 'dbavso': res = algo['runner'](G_orig, self.k, self.r_parameter, verbose)
            else: res = algo['runner'](G_orig, self.k, verbose)

            if res['success']:
                measures = UtilityMeasures.compute_all(res['graph'])
                errors = {m: abs(orig_measures[m] - measures[m]) / (abs(orig_measures[m]) + 1e-10) for m in orig_measures}
                prec_err = ClusteringAnalysis.precision_error(G_orig, res['graph'])
            else:
                measures, errors, prec_err = {}, {}, 1.0

            algo_results[key] = {
                'success': res['success'],
                'time': res['time'],
                'nodes': res['graph'].number_of_nodes(),
                'edges': res['graph'].number_of_edges(),
                'measures': measures,
                'errors': errors,
                'avg_error': float(np.mean(list(errors.values()))) if errors else float('inf'),
                'precision_error': prec_err,
                'metadata': res['metadata'],
            }

        entry = {
            'graph_id': graph_id,
            'graph_type': g_type,
            'p_value': p_val,
            'k': self.self.k if hasattr(self, 'self') else self.k,
            'original': {
                'nodes': G_orig.number_of_nodes(),
                'edges': G_orig.number_of_edges(),
                'measures': orig_measures,
            },
        }
        entry.update(algo_results)
        return entry

    def run_full_benchmark(self, verbose=False):
        total_graphs = self.graphs_per_type * len(self.density_profiles)
        print("=" * 80)
        print(f"MULTI-DENSITY G(n,p) BENCHMARK | n={self.n}, k={self.k}, Total Graphs={total_graphs}")
        print("=" * 80)

        graph_counter = 0
        for g_type, p_val in self.density_profiles.items():
            print(f"\n[{g_type.upper()} GRAPHS] Generating {self.graphs_per_type} graphs with p={p_val} ...")
            
            for i in range(self.graphs_per_type):
                graph_counter += 1
                seed = int(p_val * 100) + i  # Ensuring unique seeds
                G = self.generate_graph(p_val, seed=seed)
                
                print(f" Graph {graph_counter}/{total_graphs} [{g_type}] "
                      f"(nodes={G.number_of_nodes()}, edges={G.number_of_edges()}) ")

                entry = self.run_single(graph_counter, G, g_type, p_val, verbose=verbose)
                self.results.append(entry)

                for key, algo in self.ALGORITHMS.items():
                    r = entry[key]
                    status = "OK" if r['success'] else "FAIL"
                    print(f"  {status} {algo['name']:<25} time={r['time']:.3f}s  "
                          f"avg_err={r['avg_error']:.4f}  prec_err={r['precision_error']:.4f}")

        self.generate_csvs()
        self.generate_plots()
        self.generate_comprehensive_summary()
        self.export_json()
        print(f"\n All grouped outputs saved to {self.output_dir}/")

    #  CSVs & Grouped Reports 

    def generate_csvs(self):
        rows = []
        for r in self.results:
            orig = r['original']
            for key, algo in self.ALGORITHMS.items():
                ar = r[key]
                rows.append({
                    'Graph ID': r['graph_id'],
                    'Graph Type': r['graph_type'].capitalize(),
                    'p_value': r['p_value'],
                    'k': r['k'],
                    'Algorithm': algo['name'],
                    'Success': ar['success'],
                    'Time (s)': ar['time'],
                    'Avg Error': ar['avg_error'],
                    'Precision Error': ar['precision_error'],
                    'Nodes Added': ar['nodes'] - orig['nodes'],
                    'Edges Changed': ar['edges'] - orig['edges']
                })
        pd.DataFrame(rows).to_csv(self.output_dir / 'gnp_detailed_results.csv', index=False)

    def generate_comprehensive_summary(self):
        df = pd.read_csv(self.output_dir / 'gnp_detailed_results.csv')
        df_ok = df[df['Success'] == True]

        # Grand Averages by Type
        group_avg = df_ok.groupby(['Graph Type', 'Algorithm']).agg({
            'Time (s)': 'mean', 'Avg Error': 'mean', 'Precision Error': 'mean',
            'Nodes Added': 'mean', 'Edges Changed': 'mean'
        }).reset_index()

        print("\n GRAND AVERAGES BY GRAPH DENSITY:")
        print(group_avg.to_string(index=False))
        group_avg.to_csv(self.output_dir / 'gnp_averages_by_density.csv', index=False)

    #  Grouped Plots 

    def generate_plots(self):
        sns.set_style("whitegrid")
        df = pd.read_csv(self.output_dir / 'gnp_detailed_results.csv')
        df_ok = df[df['Success'] == True]

        # 1. Error grouped by density
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(x='Graph Type', y='Avg Error', hue='Algorithm', data=df_ok, ax=ax)
        ax.set_title(f'Utility Error by Graph Density (n={self.n}, k={self.k})', fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'gnp_error_by_density.png', dpi=300)
        plt.close()

        # 2. Precision grouped by density
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(x='Graph Type', y='Precision Error', hue='Algorithm', data=df_ok, ax=ax)
        ax.set_title(f'Clustering Precision Error by Graph Density (n={self.n}, k={self.k})', fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'gnp_precision_by_density.png', dpi=300)
        plt.close()

        # 3. Time grouped by density
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(x='Graph Type', y='Time (s)', hue='Algorithm', data=df_ok, ax=ax)
        ax.set_title(f'Execution Time by Graph Density (n={self.n}, k={self.k})', fontweight='bold')
        ax.set_yscale('log') # Log scale helps if heavy graphs take vastly longer
        plt.tight_layout()
        plt.savefig(self.output_dir / 'gnp_time_by_density.png', dpi=300)
        plt.close()

    def export_json(self):
        with open(self.output_dir / 'gnp_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)

# 
# MAIN
# 

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Multi-Density Graph Anonymization Benchmark')
    parser.add_argument('--n', type=int, default=100, help='Number of nodes (default: 100)')
    parser.add_argument('--k', type=int, default=5, help='Anonymity parameter (default: 5)')
    parser.add_argument('--graphs-per-type', type=int, default=33, help='Graphs per density category (default: 33, ~100 total across 3 types)')
    parser.add_argument('--output', default='./results_gnp_density', help='Output directory')
    args = parser.parse_args()

    runner = GnpBenchmarkRunner(
        n=args.n,
        k=args.k,
        graphs_per_type=args.graphs_per_type,
        output_dir=args.output
    )
    runner.run_full_benchmark()

if __name__ == '__main__':
    main()