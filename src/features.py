import numpy as np
from sklearn.preprocessing import normalize
from collections import Counter

def create_feature_matrix(G, features_dict):
    """
    Create a feature matrix from the graph and features dictionary.
    
    Args:
        G: NetworkX graph
        features_dict: Dictionary mapping node IDs to feature lists
        
    Returns:
        X: Feature matrix (nodes x features)
        node_ids: List of node IDs corresponding to rows in X
    """
    # Get all nodes in the graph
    node_ids = sorted(G.nodes())
    
    # Find the maximum feature index for dimensionality
    max_feature_idx = 0
    for node_id, features in features_dict.items():
        if features:
            max_feature_idx = max(max_feature_idx, max(features))
    
    feature_dim = max_feature_idx + 1
    print(f"Creating feature matrix with {len(node_ids)} nodes and {feature_dim} features")
    
    # Create feature matrix (binary features)
    X = np.zeros((len(node_ids), feature_dim), dtype=np.float32)
    
    # Fill the feature matrix
    for i, node_id in enumerate(node_ids):
        if node_id in features_dict:
            node_features = features_dict[node_id]
            X[i, node_features] = 1.0
    
    return X, node_ids

def get_feature_statistics(X, node_ids):
    """
    Get statistics about the feature matrix.
    
    Args:
        X: Feature matrix
        node_ids: List of node IDs corresponding to rows in X
        
    Returns:
        dict: Dictionary with feature statistics
    """
    stats = {
        'num_nodes': X.shape[0],
        'num_features': X.shape[1],
        'sparsity': 1.0 - (np.count_nonzero(X) / X.size),
        'avg_features_per_node': np.count_nonzero(X, axis=1).mean(),
        'min_features_per_node': np.count_nonzero(X, axis=1).min(),
        'max_features_per_node': np.count_nonzero(X, axis=1).max(),
    }
    
    return stats

def normalize_features(X):
    """
    Normalize feature vectors to unit length (L2 norm).
    
    Args:
        X: Feature matrix
        
    Returns:
        X_norm: Normalized feature matrix
    """
    X_norm = normalize(X, norm='l2', axis=1)
    return X_norm

def get_most_common_features(X, node_ids, top_n=10):
    """
    Get the most common features across all nodes.
    
    Args:
        X: Feature matrix
        node_ids: List of node IDs corresponding to rows in X
        top_n: Number of top features to return
        
    Returns:
        list: List of (feature_idx, count) tuples for the most common features
    """
    # Sum features across nodes to get counts
    feature_counts = X.sum(axis=0)
    
    # Get indices of top features
    top_indices = np.argsort(-feature_counts)[:top_n]
    
    # Create list of (feature_idx, count) tuples
    top_features = [(int(idx), int(feature_counts[idx])) for idx in top_indices]
    
    return top_features

def get_node_feature_counts(G):
    """
    Get the count of features for each node in the graph.
    
    Args:
        G: NetworkX graph with 'features' attribute for nodes
    
    Returns:
        dict: Dictionary mapping node ID to feature count
    """
    feature_counts = {}
    
    for node in G.nodes():
        if 'features' in G.nodes[node]:
            feature_counts[node] = len(G.nodes[node]['features'])
        else:
            feature_counts[node] = 0
    
    return feature_counts