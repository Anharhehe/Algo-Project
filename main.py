import os
import argparse
from pathlib import Path

from src.load_data import load_dataset
from src.graph_utils import (
    create_graph_from_edges, 
    annotate_graph_with_features, 
    annotate_graph_with_targets, 
    visualize_graph, 
    show_graph, 
    depth_first_search, 
    breadth_first_search, 
    draw_dfs_tree, 
    draw_bfs_tree,
    run_gui,  # Import the GUI launcher function
    GraphApp  # Import the GraphApp class
)
from src.features import create_feature_matrix, get_feature_statistics
from src.analysis import (
    plot_degree_distribution, 
    analyze_targets, 
    node_importance
)

def main():
    parser = argparse.ArgumentParser(description='Analyze GitHub developer network')
    parser.add_argument('--visualize', action='store_true', help='Visualize the graph')
    parser.add_argument('--output-dir', type=str, default='output', help='Directory to save outputs')
    parser.add_argument('--max-nodes', type=int, default=100, help='Maximum number of nodes to visualize')
    parser.add_argument('--gui', action='store_true', help='Launch the GUI interface')
    args = parser.parse_args()
    
    # If GUI mode is selected, launch the GUI and exit
    if args.gui:
        print("Launching GUI interface...")
        run_gui()
        return
    
    # Otherwise, continue with the command-line version
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load the dataset
    print("Loading dataset...")
    edges_df, features_dict, targets_df = load_dataset()
    
    # Create the graph
    print("Creating graph from edges...")
    G = create_graph_from_edges(edges_df)
    
    # Add features and targets to the graph
    print("Adding features to graph...")
    G = annotate_graph_with_features(G, features_dict)
    
    print("Adding targets to graph...")
    G = annotate_graph_with_targets(G, targets_df)
    
  
    # Analyze targets
    print("\nAnalyzing targets...")
    target_analysis = analyze_targets(G)
    print("Target Analysis:")
    for key, value in target_analysis.items():
        print(f"  {key}: {value}")
    
    # Create feature matrix
    print("\nCreating feature matrix...")
    X, node_ids = create_feature_matrix(G, features_dict)
    feature_stats = get_feature_statistics(X, node_ids)
    print("Feature Statistics:")
    for stat, value in feature_stats.items():
        print(f"  {stat}: {value}")
    
    # Compute node importance
    print("\nComputing node importance...")
    degree_centrality, betweenness_centrality, eigenvector_centrality = node_importance(G)
    
    # Find top nodes by degree centrality
    top_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\nTop 10 nodes by degree centrality:")
    for node_id, centrality in top_nodes:
        node_name = G.nodes[node_id].get('name', 'Unknown')
        print(f"  Node {node_id} ({node_name}): {centrality:.4f}")
    
    # Visualize the graph
    if args.visualize:
        print("\nVisualizing graph...")
        viz_path = output_dir / 'graph_plot.png'
        visualize_graph(G, output_path=viz_path, max_nodes=args.max_nodes)
        
        print("\nPlotting degree distribution...")
        degree_dist_path = output_dir / 'degree_distribution.png'
        plot_degree_distribution(G, output_path=degree_dist_path)
    
    print("\nAnalysis complete.")

    show_graph(G, max_nodes=100)  # Adjust max_nodes as needed

    # Pick a starting node (make sure it exists in G)
    start_node = list(G.nodes)[0]  # Or choose a specific node ID, e.g., 31890

    # Run DFS
    visited_nodes, parent_map = depth_first_search(G, start_node, max_depth=3)


 

if __name__ == '__main__':
    main()