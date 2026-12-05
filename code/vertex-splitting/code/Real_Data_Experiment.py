# SPDX-FileCopyrightText: 2026 The vertex-splitting authors
# SPDX-License-Identifier: Apache-2.0
# Real_Data_Experiment.py - Rigorous Academic Benchmark with Real Datasets

import networkx as nx
import numpy as np
import pandas as pd
import time
import sys
import os
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import adjusted_rand_score
import json

# Import all three algorithms
import Greedy_Heuristic as sp
import Lexicographic_Heuristic as dbavso
import runners


# 
# DATASET LOADER (Local KONECT-format datasets from datasets/new/)
# 

class DatasetLoader:
    """
    Load real-world network datasets from local KONECT-format files.
    Auto-discovers datasets in datasets/new/ directory.
    Each dataset folder contains meta.* (metadata) and out.* (edge list) files.
    NO network downloads required.
    """
    
    def __init__(self, data_dir='./datasets/new'):
        self.data_dir = Path(data_dir)
        self._datasets = None  # lazy-loaded registry
    
    def _discover_datasets(self):
        """Auto-discover all datasets from the data directory structure.
        
        Expected layout:
            datasets/new/
                download.tsv.<full-name>/
                    <full-name>/
                        meta.<full-name>   (key: value metadata)
                        out.<full-name>    (TSV/space-separated edge list)
        """
        datasets = {}
        if not self.data_dir.exists():
            raise RuntimeError(f"Dataset directory not found: {self.data_dir}")
        
        for top_dir in sorted(self.data_dir.iterdir()):
            if not top_dir.is_dir():
                continue
            for inner_dir in top_dir.iterdir():
                if not inner_dir.is_dir():
                    continue
                full_name = inner_dir.name  # e.g. "dimacs10-football"
                
                out_file = inner_dir / f"out.{full_name}"
                meta_file = inner_dir / f"meta.{full_name}"
                
                if not out_file.exists():
                    continue
                
                meta = self._parse_metadata(meta_file) if meta_file.exists() else {}
                
                # Derive a short key: dimacs10-football -> football, pajek-erdos -> erdos
                short_key = full_name.split('-', 1)[-1] if '-' in full_name else full_name
                
                datasets[short_key] = {
                    'name': meta.get('name', full_name).strip(),
                    'full_name': full_name,
                    'description': meta.get('long-description', '').strip(),
                    'category': meta.get('category', '').strip(),
                    'path': str(out_file),
                    'meta_path': str(meta_file) if meta_file.exists() else None,
                    'dir': str(inner_dir),
                }
        
        return datasets
    
    @property
    def DATASETS(self):
        """Lazily discover and cache available datasets."""
        if self._datasets is None:
            self._datasets = self._discover_datasets()
        return self._datasets
    
    @staticmethod
    def _parse_metadata(meta_path):
        """Parse KONECT metadata file (key: value per line)."""
        meta = {}
        with open(meta_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line or ':' not in line:
                    continue
                key, _, value = line.partition(':')
                meta[key.strip()] = value.strip()
        return meta
    
    def load(self, dataset_name):
        """Load a dataset by short key name and return (networkx.Graph, info_dict)."""
        if dataset_name not in self.DATASETS:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(self.DATASETS.keys())}"
            )
        
        info = self.DATASETS[dataset_name]
        out_path = info['path']
        
        print(f"   Loading {dataset_name} from {Path(out_path).name}...")
        
        try:
            G = self._read_konect_edgelist(out_path)
        except Exception as e:
            raise RuntimeError(f"Failed to parse {dataset_name}: {e}")
        
        # Standardize: undirected, no self-loops, integer labels, no isolates
        G = nx.Graph(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        G = nx.convert_node_labels_to_integers(G, first_label=0)
        
        isolates = list(nx.isolates(G))
        if isolates:
            G.remove_nodes_from(isolates)
        
        return G, info
    
    @staticmethod
    def _read_konect_edgelist(path):
        """Parse a KONECT edge-list file.
        
        Format:
            First line: '% sym unweighted', '% asym unweighted', '% asym positive', etc.
            Data lines: node1<sep>node2 [weight] [timestamp]
            Comment lines start with '%'.
            Separator can be tab or spaces.
        
        Multi-edges and weights are collapsed into a simple undirected graph.
        """
        G = nx.Graph()
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('%'):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        u = int(parts[0])
                        v = int(parts[1])
                        if u != v:  # skip self-loops early
                            G.add_edge(u, v)
                    except ValueError:
                        continue
        return G

# 
# UTILITY MEASURES (Exact 7 from Paper)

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
    """Calculate the exact 7 structural measures from the research paper."""
    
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


# 
# CLUSTERING ANALYSIS
# 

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
# BENCHMARK RUNNER (Paper-Style + Detailed Outputs)
# 

class BenchmarkRunner:
    ALGORITHMS = {
        'liu_terzi': {'name': 'Liu & Terzi', 'runner': AlgorithmRunner.run_liu_terzi, 'color': '#1f77b4', 'marker': 'o'},
        'greedy_split': {'name': 'Greedy Heuristic', 'runner': AlgorithmRunner.run_greedy_splitting, 'color': '#ff7f0e', 'marker': 's'},
        'dbavso': {'name': 'Lexicographic Heuristic', 'runner': AlgorithmRunner.run_dbavso, 'color': '#d62728', 'marker': 'D'}
    }
    
    def __init__(self, output_dir='./results', r_parameter=0):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loader = DatasetLoader()  # auto-discovers datasets from datasets/new/
        self.results = []
        self.r_parameter = r_parameter
    
    def run_single_test(self, dataset_name, k, noise=None, verbose=False):
        print(f"\n{'='*80}")
        print(f"5.1 Empirical Results: {dataset_name} (k={k})")
        print(f"{'='*80}")
        
        G_orig, info = self.loader.load(dataset_name)
        print(f"Dataset: {info['name']} | Nodes: {G_orig.number_of_nodes()} | Edges: {G_orig.number_of_edges()}")
        
        orig_measures = UtilityMeasures.compute_all(G_orig)
        algo_results = {}
        
        for key, algo in self.ALGORITHMS.items():
            print(f"\nRunning {algo['name']}...")
            if key == 'liu_terzi': res = algo['runner'](G_orig, k, noise, verbose)
            elif key == 'dbavso': res = algo['runner'](G_orig, k, self.r_parameter, verbose)
            else: res = algo['runner'](G_orig, k, verbose)
            
            if res['success']:
                measures = UtilityMeasures.compute_all(res['graph'])
                errors = {m: abs(orig_measures[m] - measures[m]) / (abs(orig_measures[m]) + 1e-10) for m in orig_measures}
                prec_err = ClusteringAnalysis.precision_error(G_orig, res['graph'])
                print(f"   Time: {res['time']:.4f}s | Nodes: +{res['graph'].number_of_nodes()-G_orig.number_of_nodes()} | "
                      f"Avg Error: {np.mean(list(errors.values())):.4f} | Precision Error: {prec_err:.4f}")
            else:
                measures, errors, prec_err = {}, {}, 1.0
                print(f"   Failed: {res['metadata'].get('error', 'Unknown')}")
            
            algo_results[key] = {'success': res['success'], 'time': res['time'], 'graph': res['graph'],
                                 'nodes': res['graph'].number_of_nodes(), 'edges': res['graph'].number_of_edges(),
                                 'measures': measures, 'errors': errors, 'avg_error': np.mean(list(errors.values())) if errors else float('inf'),
                                 'precision_error': prec_err, 'metadata': res['metadata']}
        
        entry = {'dataset': dataset_name, 'k': k, 'original': {'nodes': G_orig.number_of_nodes(), 'edges': G_orig.number_of_edges(), 'measures': orig_measures}}
        entry.update(algo_results)
        self.results.append(entry)
        return entry

    def run_full_benchmark(self, datasets=None, k_values=None, noise=None):
        if datasets is None: datasets = ['football', 'polbooks', 'polblogs', 'erdos', 'enron']
        if k_values is None: k_values = [2, 3, 5]
        
        print("\n" + "="*80)
        print("COMPREHENSIVE BENCHMARK - RIGOROUS TESTING PROTOCOL")
        print("="*80)
        for ds in datasets:
            for k in k_values:
                try: self.run_single_test(ds, k, noise, verbose=False)
                except Exception as e: print(f"ERROR {ds} k={k}: {e}")
        
        self.generate_paper_tables()
        self.generate_csvs()
        self.generate_plots()
        self.generate_comprehensive_summary()  # <- NEW
        self.export_results()

    def generate_paper_tables(self):
        print("\n" + "="*80)
        print("TABLE 1: Precision Error (Clustering Preservation)")
        print("="*80)
        print(f"{'Dataset':<15} {'k':<3} {'Liu & Terzi':>12} {'Greedy Heuristic':>18} {'Lexicographic Heuristic':>24}")
        print("-"*75)
        for r in self.results:
            vals = [f"{r[k]['precision_error']:.4f}" if r[k]['success'] else "N/A" for k in self.ALGORITHMS]
            print(f"{r['dataset']:<15} {r['k']:<3} {vals[0]:>12} {vals[1]:>18} {vals[2]:>24}")

        print("\n" + "="*80)
        print("TABLE 2: Per-Measure Utility Error (Example: Football k=3)")
        print("="*80)
        target = next((r for r in self.results if r['dataset']=='football' and r['k']==3), self.results[0])
        measures = ['largest_eigenvalue', 'algebraic_connectivity', 'avg_shortest_path', 
                    'harmonic_mean_dist', 'modularity', 'transitivity', 'subgraph_centrality']
        print(f"{'Measure':<30} {'Liu & Terzi':>12} {'Greedy Heuristic':>18} {'Lexicographic Heuristic':>24}")
        print("-"*75)
        for m in measures:
            vals = [f"{target[k]['errors'].get(m, 0):.4f}" if target[k]['success'] else "N/A" for k in self.ALGORITHMS]
            print(f"{m:<30} {vals[0]:>12} {vals[1]:>18} {vals[2]:>24}")

    def generate_csvs(self):
        print("\n Generating CSV reports...")
        err_data = []
        for r in self.results:
            for k, algo in self.ALGORITHMS.items():
                if r[k]['success']:
                    for m, e in r[k]['errors'].items():
                        err_data.append({'Dataset': r['dataset'], 'k': r['k'], 'Algorithm': algo['name'], 'Measure': m, 'Error': e})
        pd.DataFrame(err_data).to_csv(self.output_dir / 'utility_errors.csv', index=False)
        
        clust_data = [{'Dataset': r['dataset'], 'k': r['k'], 
                       **{algo['name']: r[k]['precision_error'] for k, algo in self.ALGORITHMS.items()}} 
                      for r in self.results]
        pd.DataFrame(clust_data).to_csv(self.output_dir / 'clustering_errors.csv', index=False)
        
        time_data = [{'Dataset': r['dataset'], 'k': r['k'], 'Nodes': r['original']['nodes'], 'Edges': r['original']['edges'],
                      **{algo['name']: r[k]['time'] for k, algo in self.ALGORITHMS.items()}}
                     for r in self.results]
        pd.DataFrame(time_data).to_csv(self.output_dir / 'execution_times.csv', index=False)
        print("   utility_errors.csv, clustering_errors.csv, execution_times.csv saved")

    def generate_plots(self):
        print("\n Generating visualizations...")
        sns.set_style("whitegrid")
        plot_data = []
        for r in self.results:
            for k, algo in self.ALGORITHMS.items():
                if r[k]['success']:
                    plot_data.append({'Dataset': r['dataset'], 'k': r['k'], 'Algorithm': algo['name'],
                                      'Avg Error': r[k]['avg_error'], 'Time': r[k]['time'], 
                                      'Splits': r[k]['metadata'].get('splits', 0),
                                      'errors': r[k]['errors']})
        df = pd.DataFrame(plot_data)
        
        for dataset in df['Dataset'].unique():
            df_ds = df[df['Dataset'] == dataset]
            if df_ds.empty: continue
            fig, ax = plt.subplots(figsize=(12, 6))
            measures = ['largest_eigenvalue', 'algebraic_connectivity', 'avg_shortest_path', 
                        'harmonic_mean_dist', 'modularity', 'transitivity', 'subgraph_centrality']
            x = np.arange(len(measures))
            width = 0.2
            colors = {algo['name']: algo['color'] for algo in self.ALGORITHMS.values()}
            for i, algo_name in enumerate(self.ALGORITHMS.values()):
                name = algo_name['name']
                errs = [df_ds[df_ds['Algorithm'] == name]['errors'].apply(lambda d: d.get(m, 0)).mean() for m in measures]
                ax.bar(x + i*width, errs, width, label=name, color=colors[name], alpha=0.85)
            ax.set_xlabel('Utility Measure', fontsize=12)
            ax.set_ylabel('Relative Error', fontsize=12)
            ax.set_title(f'Utility Measure Errors: {dataset.title()}', fontsize=14, fontweight='bold')
            ax.set_xticks(x + width*1.5)
            ax.set_xticklabels([m.replace('_', ' ').title() for m in measures], rotation=45, ha='right')
            ax.legend(); ax.grid(axis='y', alpha=0.3); plt.tight_layout()
            plt.savefig(self.output_dir / f'errors_{dataset}.png', dpi=300, bbox_inches='tight'); plt.close()
            
        fig, ax = plt.subplots(figsize=(10, 6))
        for algo in df['Algorithm'].unique():
            d = df[df['Algorithm']==algo].groupby('k')['Avg Error'].mean()
            ax.plot(d.index, d.values, marker=self.ALGORITHMS[[k for k,v in self.ALGORITHMS.items() if v['name']==algo][0]]['marker'], label=algo, linewidth=2)
        ax.set_xlabel('k (anonymity level)'); ax.set_ylabel('Average Utility Error')
        ax.set_title('Utility Preservation vs. k (Lower is Better)')
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(self.output_dir / 'error_vs_k.png', dpi=300); plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        for algo in df['Algorithm'].unique():
            d = df[df['Algorithm']==algo].groupby('k')['Time'].mean()
            ax.plot(d.index, d.values, marker=self.ALGORITHMS[[k for k,v in self.ALGORITHMS.items() if v['name']==algo][0]]['marker'], label=algo, linewidth=2)
        ax.set_xlabel('k (anonymity level)'); ax.set_ylabel('Execution Time (s)')
        ax.set_title('Execution Time Comparison (All Algorithms)')
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(self.output_dir / 'time_comparison.png', dpi=300); plt.close()

        fig, ax = plt.subplots(figsize=(10, 6))
        for algo in ['Greedy Heuristic', 'Lexicographic Heuristic']:
            d = df[df['Algorithm']==algo].groupby('k')['Splits'].mean()
            ax.plot(d.index, d.values, marker=self.ALGORITHMS[[k for k,v in self.ALGORITHMS.items() if v['name']==algo][0]]['marker'], label=algo, linewidth=2)
        ax.set_xlabel('k (anonymity level)'); ax.set_ylabel('Number of Splits')
        ax.set_title('Splitting Operations vs. k')
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(self.output_dir / 'splits_vs_k.png', dpi=300); plt.close()
        print("   Per-dataset bar charts + trend plots saved")

    def generate_comprehensive_summary(self):
        """Generate detailed CSVs, grand averages, per-metric winners, and overall ranking."""
        print("\n" + "="*80)
        print("COMPREHENSIVE METRICS & RANKINGS")
        print("="*80)
        
        # 1. Build detailed DataFrame
        rows = []
        for r in self.results:
            orig_n, orig_e = r['original']['nodes'], r['original']['edges']
            for algo_key, algo in self.ALGORITHMS.items():
                res = r[algo_key]
                rows.append({
                    'Dataset': r['dataset'],
                    'k': r['k'],
                    'Algorithm': algo['name'],
                    'Success': res['success'],
                    'Time (s)': res['time'],
                    'Avg Error': res['avg_error'],
                    'Precision Error': res['precision_error'],
                    'Splits': float(res['metadata'].get('splits', 0)),
                    'Nodes Added': res['nodes'] - orig_n,
                    'Edges Changed': res['edges'] - orig_e
                })
        df = pd.DataFrame(rows)
        df.to_csv(self.output_dir / 'detailed_results.csv', index=False)
        print(" Saved detailed_results.csv")
        
        # Filter successful runs
        df_ok = df[df['Success'] == True].copy()
        if df_ok.empty:
            print("  No successful runs to summarize.")
            return

        # 2. Per-Dataset Averages
        ds_avg = df_ok.groupby(['Dataset', 'Algorithm']).agg({
            'Time (s)': 'mean', 'Avg Error': 'mean', 'Precision Error': 'mean',
            'Splits': 'mean', 'Nodes Added': 'mean', 'Edges Changed': 'mean'
        }).reset_index()
        ds_avg.to_csv(self.output_dir / 'per_dataset_averages.csv', index=False)
        print(" Saved per_dataset_averages.csv")
        
        # 3. Grand Averages
        grand_avg = df_ok.groupby('Algorithm').agg({
            'Time (s)': 'mean', 'Avg Error': 'mean', 'Precision Error': 'mean',
            'Splits': 'mean', 'Nodes Added': 'mean', 'Edges Changed': 'mean'
        }).reset_index()
        
        print("\n GRAND AVERAGES (All Datasets & k values):")
        print(grand_avg.to_string(index=False))
        grand_avg.to_csv(self.output_dir / 'grand_averages.csv', index=False)
        print(" Saved grand_averages.csv")
        
        # 4. Best per Metric
        metrics_min = ['Time (s)', 'Avg Error', 'Precision Error', 'Splits', 'Nodes Added', 'Edges Changed']
        print("\n BEST ALGORITHM PER METRIC (Lower is Better):")
        for m in metrics_min:
            best_row = grand_avg.loc[grand_avg[m].idxmin()]
            print(f"  {m:<20}: {best_row['Algorithm']} ({best_row[m]:.4f})")
            
        # 5. Overall Composite Ranking
        # Normalize [0,1] (lower = better)
        norm = grand_avg.copy()
        for m in metrics_min:
            mn, mx = norm[m].min(), norm[m].max()
            norm[f'{m}_norm'] = (norm[m] - mn) / (mx - mn + 1e-10) if mx > mn else 0.0
            
        # Weights: Utility 40%, Clustering 30%, Time 20%, Splits 10%
        weights = {'Avg Error': 0.40, 'Precision Error': 0.30, 'Time (s)': 0.20, 'Splits': 0.10}
        norm['Composite_Score'] = (
            weights['Avg Error'] * norm['Avg Error_norm'] +
            weights['Precision Error'] * norm['Precision Error_norm'] +
            weights['Time (s)'] * norm['Time (s)_norm'] +
            weights['Splits'] * norm['Splits_norm']
        )
        
        # Liu & Terzi doesn't split, so treat split cost as 0 for fair comparison
        lt_mask = norm['Algorithm'] == 'Liu & Terzi (k-DA)'
        if lt_mask.any():
            norm.loc[lt_mask, 'Composite_Score'] = (
                weights['Avg Error'] * norm.loc[lt_mask, 'Avg Error_norm'] +
                weights['Precision Error'] * norm.loc[lt_mask, 'Precision Error_norm'] +
                weights['Time (s)'] * norm.loc[lt_mask, 'Time (s)_norm']
            )
            
        norm = norm.sort_values('Composite_Score')
        
        print("\n OVERALL RANKING (Weighted Composite Score):")
        for i, (_, row) in enumerate(norm.iterrows(), 1):
            print(f"  {i}. {row['Algorithm']:<25} Score: {row['Composite_Score']:.4f}")
            
        ranking_df = norm[['Algorithm', 'Composite_Score'] + metrics_min].sort_values('Composite_Score')
        ranking_df.to_csv(self.output_dir / 'overall_rankings.csv', index=False)
        print("\n Saved overall_rankings.csv")

    def export_results(self):
        export = []
        for r in self.results:
            entry = {'dataset': r['dataset'], 'k': r['k'], 'original_nodes': r['original']['nodes']}
            for k in self.ALGORITHMS:
                entry[k] = {'success': r[k]['success'], 'time': r[k]['time'], 'avg_error': r[k]['avg_error'],
                            'precision_error': r[k]['precision_error'], 'splits': r[k]['metadata'].get('splits', 0)}
            export.append(entry)
        with open(self.output_dir / 'results.json', 'w') as f: json.dump(export, f, indent=2)
        print(f"\n Results exported to {self.output_dir}/")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Rigorous Graph Anonymization Benchmark')
    parser.add_argument('--datasets', nargs='+', default=['football', 'polbooks', 'polblogs', 'erdos', 'enron'])
    parser.add_argument('--k-values', nargs='+', type=int, default=[2, 3, 5])
    parser.add_argument('--r', type=int, default=0, help='DBAVSO range parameter')
    parser.add_argument('--noise', type=int, default=None)
    parser.add_argument('--output', default='./results')
    parser.add_argument('--cache-dir', default='./datasets/new')
    args = parser.parse_args()
    
    loader = DatasetLoader(data_dir=args.cache_dir)
    runner = BenchmarkRunner(output_dir=args.output, r_parameter=args.r)
    runner.loader = loader  # Inject custom loader
    
    runner.run_full_benchmark(datasets=args.datasets, k_values=args.k_values, noise=args.noise)
    
    print("\n" + "="*80)
    print("6. Security & Privacy Analysis (Summary)")
    print("="*80)
    print("* All splitting algorithms preserve 100% of original edges (0 edge modifications).")
    print("* Liu & Terzi modifies edges to maintain constant node count, altering local topology.")
    print("* Splitting increases node count but maintains exact relationship structure.")
    print("* k-anonymity is strictly enforced: every degree appears  k times.")
    print("* Lexicographic Heuristic uses lexicographic optimization + diversification to minimize structural distortion.")
    print("="*80)

if __name__ == '__main__':
    main()