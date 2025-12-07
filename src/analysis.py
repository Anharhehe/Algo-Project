import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from collections import Counter
import os
import datetime



def plot_degree_distribution(G, output_path=None):
    """
    Plot the degree distribution of the graph.
    
    Args:
        G: NetworkX graph
        output_path: Path to save the plot (optional)
    """
    degrees = [d for _, d in G.degree()]
    degree_counts = Counter(degrees)
    
    plt.figure(figsize=(10, 6))
    
    # Plot on log-log scale
    x = sorted(degree_counts.keys())
    y = [degree_counts[k] for k in x]
    
    plt.loglog(x, y, 'o-', markersize=5)
    plt.grid(True, alpha=0.3)
    plt.xlabel('Degree (log scale)')
    plt.ylabel('Count (log scale)')
    plt.title('Degree Distribution')
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Degree distribution plot saved to {output_path}")
    
    return plt

def visualize_features_pca(X, targets=None, output_path=None):
    """
    Visualize node features using PCA.
    
    Args:
        X: Feature matrix
        targets: Target values for nodes (optional)
        output_path: Path to save the plot (optional)
    """
    # Apply PCA to reduce dimensionality to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    
    if targets is not None:
        # Color points by target value
        for target_value in sorted(set(targets)):
            mask = (targets == target_value)
            plt.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                alpha=0.7, 
                label=f'Class {target_value}'
            )
        plt.legend()
    else:
        plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7)
    
    plt.title('PCA of Node Features')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.grid(True, alpha=0.3)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"PCA visualization saved to {output_path}")
    
    return plt

def analyze_targets(G):
    """
    Analyze target distribution and homophily in the graph.
    
    Args:
        G: NetworkX graph with 'ml_target' attribute for nodes
        
    Returns:
        dict: Dictionary with target analysis results
    """
    # Get nodes with targets
    nodes_with_targets = [n for n in G.nodes() if 'ml_target' in G.nodes[n]]
    
    if not nodes_with_targets:
        return {'error': 'No nodes with targets found'}
    
    # Count targets
    target_counts = Counter(G.nodes[n]['ml_target'] for n in nodes_with_targets)
    
    # Calculate homophily (tendency of nodes to connect to same-target nodes)
    same_target_edges = 0
    diff_target_edges = 0
    
    for u, v in G.edges():
        if 'ml_target' in G.nodes[u] and 'ml_target' in G.nodes[v]:
            if G.nodes[u]['ml_target'] == G.nodes[v]['ml_target']:
                same_target_edges += 1
            else:
                diff_target_edges += 1
    
    total_edges_with_targets = same_target_edges + diff_target_edges
    homophily = same_target_edges / total_edges_with_targets if total_edges_with_targets > 0 else 0
    
    results = {
        'target_counts': target_counts,
        'homophily': homophily,
        'same_target_edges': same_target_edges,
        'diff_target_edges': diff_target_edges
    }
    
    return results

def node_importance(G):
    """
    Calculate node importance metrics.
    
    Args:
        G: NetworkX graph
        
    Returns:
        tuple: (degree_centrality, betweenness_centrality, eigenvector_centrality)
    """
    # For large graphs, calculate only degree centrality
    if G.number_of_nodes() > 10000:
        degree_centrality = nx.degree_centrality(G)
        return degree_centrality, None, None
    
    # For smaller graphs, calculate more metrics
    degree_centrality = nx.degree_centrality(G)
    
    # Calculate betweenness centrality on a sample of nodes for large graphs
    if G.number_of_nodes() > 1000:
        betweenness_centrality = nx.betweenness_centrality(G, k=100)  # Approximate
    else:
        betweenness_centrality = nx.betweenness_centrality(G)
    
    try:
        eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=100)
    except:
        eigenvector_centrality = None
    
    return degree_centrality, betweenness_centrality, eigenvector_centrality