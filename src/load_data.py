import os
import json
import pandas as pd
import numpy as np
from pathlib import Path

def load_edges(data_dir):
    """
    Load edges from the musae_git_edges.csv file.
    
    Returns:
        DataFrame: A pandas DataFrame containing edge pairs (id_1, id_2)
    """
    edges_path = os.path.join(data_dir, 'musae_git_edges.csv')
    edges_df = pd.read_csv(edges_path)
    print(f"Loaded {len(edges_df)} edges from {edges_path}")
    return edges_df

def load_features(data_dir):
    """
    Load node features from the musae_git_features.json file.
    
    Returns:
        dict: A dictionary mapping node IDs to their feature vectors
    """
    features_path = os.path.join(data_dir, 'musae_git_features.json')
    with open(features_path, 'r') as f:
        features_dict = json.load(f)
    
    # Convert string keys to integers
    features_dict = {int(k): v for k, v in features_dict.items()}
    print(f"Loaded features for {len(features_dict)} nodes from {features_path}")
    return features_dict

def load_targets(data_dir):
    """
    Load node targets (labels) from the musae_git_target.csv file.
    
    Returns:
        DataFrame: A pandas DataFrame containing node IDs, names, and ML targets
    """
    targets_path = os.path.join(data_dir, 'musae_git_target.csv')
    targets_df = pd.read_csv(targets_path)
    print(f"Loaded {len(targets_df)} node targets from {targets_path}")
    return targets_df

def get_data_path():
    """
    Find the data directory relative to the current file.
    """
    # Start with the directory of this script
    current_dir = Path(__file__).parent.parent
    data_dir = current_dir / 'data'
    
    # Check if the data directory exists
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found at {data_dir}")
    
    return data_dir

def load_dataset():
    """
    Load the full Musae GitHub dataset.
    
    Returns:
        tuple: (edges_df, features_dict, targets_df)
    """
    data_dir = get_data_path()
    edges_df = load_edges(data_dir)
    features_dict = load_features(data_dir)
    targets_df = load_targets(data_dir)
    
    return edges_df, features_dict, targets_df