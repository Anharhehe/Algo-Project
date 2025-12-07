import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import datetime
import math
import threading
import time
from queue import Queue
import heapq
import json


def create_graph_from_edges(edges_df):
    """
    Create a NetworkX graph from edges DataFrame.
    
    Args:
        edges_df: DataFrame with 'id_1' and 'id_2' columns representing edges
        
    Returns:
        G: NetworkX graph
    """
    # Create an undirected graph
    G = nx.Graph()
    
    # Add edges from the DataFrame
    edge_list = list(zip(edges_df['id_1'], edges_df['id_2']))
    G.add_edges_from(edge_list)
    
    print(f"Created graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    return G

def annotate_graph_with_features(G, features_dict):
    """
    Add node features to the graph.
    
    Args:
        G: NetworkX graph
        features_dict: Dictionary mapping node IDs to feature lists
    """
    # Add features as node attributes
    for node_id, features in features_dict.items():
        if node_id in G.nodes():
            G.nodes[node_id]['features'] = features
    
    # Count how many nodes have features
    nodes_with_features = sum(1 for n in G.nodes() if 'features' in G.nodes[n])
    print(f"Added features to {nodes_with_features} out of {G.number_of_nodes()} nodes")
    
    return G

def annotate_graph_with_targets(G, targets_df):
    """
    Add target labels to the graph.
    
    Args:
        G: NetworkX graph
        targets_df: DataFrame with 'id', 'name', and 'ml_target' columns
    """
    # Create a mapping from node ID to target and name
    targets_dict = targets_df.set_index('id').to_dict('index')
    
    # Add targets as node attributes
    for node_id, attrs in targets_dict.items():
        if node_id in G.nodes():
            G.nodes[node_id]['ml_target'] = attrs['ml_target']
            G.nodes[node_id]['name'] = attrs['name']
    
    # Count how many nodes have targets
    nodes_with_targets = sum(1 for n in G.nodes() if 'ml_target' in G.nodes[n])
    print(f"Added targets to {nodes_with_targets} out of {G.number_of_nodes()} nodes")
    
    return G

def visualize_graph(G, output_path=None, max_nodes=100):
    """
    Visualize the graph using NetworkX and matplotlib.
    
    Args:
        G: NetworkX graph
        output_path: Path to save the visualization (optional)
        max_nodes: Maximum number of nodes to visualize (to avoid cluttered plots)
    """
    if G.number_of_nodes() > max_nodes:
        # Sample a subgraph if the graph is too large
        nodes = list(G.nodes())[:max_nodes]
        G_vis = G.subgraph(nodes)
        print(f"Graph is too large to visualize completely. Showing a subgraph with {max_nodes} nodes.")
    else:
        G_vis = G
    
    # Create a nice layout
    pos = nx.spring_layout(G_vis, seed=42)
    
    plt.figure(figsize=(12, 8))
    
    # Color nodes by target if available
    if any('ml_target' in G_vis.nodes[n] for n in G_vis.nodes()):
        # Define colors for the two classes
        colors = ['skyblue', 'salmon']
        
        # Create node lists by target value
        nodes_by_target = [
            [n for n in G_vis.nodes() if G_vis.nodes[n].get('ml_target', 0) == i]
            for i in [0, 1]
        ]
        
        # Draw nodes for each target value
        for i, node_list in enumerate(nodes_by_target):
            nx.draw_networkx_nodes(
                G_vis, pos, 
                nodelist=node_list,
                node_color=colors[i],
                node_size=100,
                alpha=0.8,
                label=f"Class {i}"
            )
    else:
        # Draw all nodes with the same color
        nx.draw_networkx_nodes(
            G_vis, pos,
            node_color='lightblue',
            node_size=100,
            alpha=0.8
        )
    
    # Draw edges and labels
    nx.draw_networkx_edges(G_vis, pos, width=0.5, alpha=0.5)
    
    # Add labels to some nodes (not all to avoid clutter)
    if G_vis.number_of_nodes() <= 30:
        node_labels = {n: G_vis.nodes[n].get('name', str(n)) for n in G_vis.nodes()}
        nx.draw_networkx_labels(G_vis, pos, labels=node_labels, font_size=8)
    
    plt.title("GitHub Developer Network")
    plt.legend()
    plt.axis('off')
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Graph visualization saved to {output_path}")
    
    plt.tight_layout()
    return plt

def breadth_first_search(graph, start_node, max_depth=None, max_nodes=None):
    """Perform BFS with optional depth and node limits"""
    visited = set()
    queue = []
    parent_map = {}
    
    visited.add(start_node)
    queue.append((start_node, 0))  # (node, depth)
    parent_map[start_node] = None
    
    while queue and (max_nodes is None or len(visited) < max_nodes):
        current_node, depth = queue.pop(0)
        
        if max_depth is not None and depth >= max_depth:
            continue
            
        for neighbor in graph.neighbors(current_node):
            if neighbor not in visited and (max_nodes is None or len(visited) < max_nodes):
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append((neighbor, depth + 1))
    
    return visited, parent_map

def depth_first_search(G, start_node, max_depth=None, max_nodes=None):
    """
    Perform a depth-first search on the graph with optional limits.
    
    Args:
        G: NetworkX graph
        start_node: Starting node for DFS
        max_depth: Maximum depth to explore (None for unlimited)
        max_nodes: Maximum number of nodes to visit (None for unlimited)
        
    Returns:
        visited: Set of visited nodes
        parent: Dictionary mapping each node to its parent in the DFS tree
    """
    if start_node not in G:
        raise ValueError(f"Start node {start_node} not in graph")
    
    visited = set()
    parent = {start_node: None}
    
    # Use a list to track visited count for non-recursive approach
    visited_count = [0]
    
    def dfs_recursive(node, depth):
        if max_nodes is not None and visited_count[0] >= max_nodes:
            return
            
        visited.add(node)
        visited_count[0] += 1
        parent[node] = parent.get(node, None)  # Ensure parent is recorded
        
        if max_depth is not None and depth >= max_depth:
            return
        
        for neighbor in G.neighbors(node):
            if max_nodes is not None and visited_count[0] >= max_nodes:
                break
                
            if neighbor not in visited:
                parent[neighbor] = node
                dfs_recursive(neighbor, depth + 1)
    
    dfs_recursive(start_node, 0)
    return visited, parent

def show_graph(G, max_nodes=100):
    """
    Display a subgraph of the graph G using networkx and matplotlib.

    Args:
        G (networkx.Graph): The full graph.
        max_nodes (int): Max number of nodes to display for clarity.
    """
    print(f"\nDisplaying graph with up to {max_nodes} nodes...")
    
    # Get a subgraph of the first `max_nodes` nodes
    sub_nodes = list(G.nodes)[:max_nodes]
    subgraph = G.subgraph(sub_nodes)
    
    # Draw the graph
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(subgraph, seed=42)
    nx.draw(subgraph, pos, with_labels=False, node_size=50, node_color='skyblue', edge_color='gray')
    plt.title(f"Subgraph with {len(subgraph.nodes)} nodes")
    plt.show()

def draw_dfs_tree(G, parent_map, start_node):
    dfs_tree = nx.DiGraph()
    
    for child, parent in parent_map.items():
        if parent is not None:
            dfs_tree.add_edge(parent, child)
    
    plt.figure(figsize=(10, 6))
    pos = nx.spring_layout(dfs_tree, seed=42)
    nx.draw(dfs_tree, pos, with_labels=True, node_size=300, node_color='lightgreen', arrows=True)
    plt.title(f"DFS Tree Starting from Node {start_node}")
    plt.show()

def draw_bfs_tree(G, parent_map, start_node):
    bfs_tree = nx.DiGraph()
    
    for child, parent in parent_map.items():
        if parent is not None:
            bfs_tree.add_edge(parent, child)
    
    plt.figure(figsize=(10, 6))
    pos = nx.spring_layout(bfs_tree, seed=42)
    nx.draw(bfs_tree, pos, with_labels=True, node_size=300, node_color='lightblue', arrows=True)
    plt.title(f"BFS Tree Starting from Node {start_node}")
    plt.show()

def approximate_diameter(G, samples=10):
    """
    Approximate the diameter using a sampling approach for large graphs.
    
    Args:
        G: NetworkX graph
        samples: Number of nodes to sample for approximation
        
    Returns:
        Approximate diameter value or message
    """
    import random
    
    if not G.nodes():
        return 0
        
    # Get largest connected component
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc)
    
    # If the largest component is small enough, calculate exact diameter
    if G.number_of_nodes() <= 100:
        return nx.diameter(G)
    
    # Sample a subset of nodes
    sample_size = min(samples, G.number_of_nodes())
    sample_nodes = random.sample(list(G.nodes()), sample_size)
    
    # Find the maximum shortest path length from the sampled nodes
    max_length = 0
    
    for node in sample_nodes:
        # Calculate shortest path lengths from this node to all others
        path_lengths = nx.single_source_shortest_path_length(G, node)
        # Find the maximum
        if path_lengths:
            current_max = max(path_lengths.values())
            max_length = max(max_length, current_max)
    
    # Since we're sampling, this is a lower bound on the diameter
    # Adding a small factor to account for the approximation
    approximation_factor = 1.2  # 20% increase as estimation
    
    # Return the approximated value with a note
    return f"~{int(max_length * approximation_factor)} (approximated)"

def calculate_diameter(G):
    """
    Calculate the diameter of a graph (longest shortest path)
    Handles both connected and disconnected graphs with size-based approach
    """
    if nx.is_empty(G):
        return 0
    
    n = G.number_of_nodes()
    
    # For small graphs (less than 1000 nodes), calculate exact diameter
    if n < 1000:
        if not nx.is_connected(G):
            # For disconnected graphs, find diameter of largest component
            largest_component = max(nx.connected_components(G), key=len)
            subgraph = G.subgraph(largest_component)
            return nx.diameter(subgraph)
        else:
            return nx.diameter(G)
    
    # For medium-sized graphs (1000-5000 nodes), use BFS approach on largest component
    elif n < 5000:
        if not nx.is_connected(G):
            largest_component = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest_component)
        
        # Use Floyd-Warshall algorithm for all pairs shortest paths
        # This is more efficient than eccentricity for mid-sized graphs
        all_pairs = dict(nx.all_pairs_shortest_path_length(G))
        max_length = 0
        
        for source in all_pairs:
            for target, length in all_pairs[source].items():
                if length > max_length:
                    max_length = length
                    
        return max_length
    
    # For large graphs (more than 5000 nodes), use approximation
    else:
        # Use a sampling approach for very large graphs
        # Sample size increases with graph size but caps at 30 for performance
        sample_size = min(30, max(10, int(n / 1000)))
        return approximate_diameter(G, samples=sample_size)
       
def calculate_density(G):
    """
    Calculate graph density
    """
    n = G.number_of_nodes()
    if n <= 1:
        return 0.0
    possible_edges = n * (n - 1) / 2
    return G.number_of_edges() / possible_edges

def calculate_expected_metrics(n, density):
    """
    Calculate expected metrics for a random graph with n nodes and given density
    
    Args:
        n: Number of nodes
        density: Graph density
        
    Returns:
        dict: Dictionary with expected metrics
    """
    expected = {}
    if n <= 1:
        expected['expected_edges'] = 0
        expected['expected_avg_degree'] = 0
        return expected
        
    possible_edges = n * (n - 1) / 2
    expected['expected_edges'] = int(density * possible_edges)
    expected['expected_avg_degree'] = (2 * expected['expected_edges']) / n
    return expected

def save_statistics_to_file(stats):
    """
    Save statistics to a file on the desktop
    """
    output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Stats"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"graph_stats_{timestamp}.txt")
    
    with open(filename, 'w') as f:
        f.write("Graph Statistics Report\n")
        f.write("="*30 + "\n")
        f.write(f"Generated at: {datetime.datetime.now()}\n\n")
        
        # Check if we have comparison data
        if 'nodes_to_check' in stats:
            f.write(f"Comparison Against: {stats['nodes_to_check']} nodes\n")
            f.write("="*30 + "\n\n")
        
        for key, value in stats.items():
            # Skip the nodes_to_check entry as we already displayed it
            if key != 'nodes_to_check':
                f.write(f"{key.replace('_', ' ').title()}: {value}\n")
    
    return filename

def compute_graph_statistics(self, G, nodes_to_check=None):
    """
    Compute comprehensive statistics about the graph.
    For very large graphs, skips expensive calculations to avoid hanging.
    
    Args:
        self: The calling object (or None if called as standalone function)
        G: NetworkX graph
        nodes_to_check: Optional number of nodes to compare against
        
    Returns:
        dict: Dictionary with graph statistics
    """
    print("Computing graph statistics...")
    
    # Basic statistics that are fast to compute
    degrees = list(dict(G.degree()).values())
    stats = {
        'num_nodes': G.number_of_nodes(),
        'num_edges': G.number_of_edges(),
        'density': calculate_density(G),
        'avg_degree': sum(degrees) / G.number_of_nodes() if G.number_of_nodes() > 0 else 0,
        'max_degree': max(degrees) if degrees else 0,
    }
    
    # Only compute connected components if not too large
    if G.number_of_nodes() < 50000:
        stats['num_connected_components'] = nx.number_connected_components(G)
    else:
        stats['num_connected_components'] = "Skipped (graph too large)"
    
    # Skip diameter calculation for large graphs as it's very expensive
    if G.number_of_nodes() < 1000:
        stats['diameter'] = calculate_diameter(G)
    else:
        stats['diameter'] = "Skipped (graph too large)"
    
    # Skip clustering coefficient for large graphs
    if G.number_of_nodes() < 1000:
        stats['avg_clustering'] = nx.average_clustering(G)
    else:
        stats['avg_clustering'] = "Skipped (graph too large)"
    
    # Add comparison metrics if nodes_to_check is provided
    if nodes_to_check is not None:
        stats['nodes_to_check'] = nodes_to_check
        
        # Calculate expected metrics for a random graph with nodes_to_check nodes
        expected = calculate_expected_metrics(nodes_to_check, stats['density'])
        stats.update(expected)
        
        # Calculate ratios for comparison
        if nodes_to_check > 0:
            stats['node_ratio'] = stats['num_nodes'] / nodes_to_check
        
        if expected['expected_edges'] > 0:
            stats['edge_ratio'] = stats['num_edges'] / expected['expected_edges']
            
        # Calculate diameter for the comparison graph size
        # This should work regardless of the actual graph size
        # since we're calculating for nodes_to_check nodes, not for the full graph
        avg_degree = expected['expected_avg_degree']
        if avg_degree > 1:
            stats['expected_diameter'] = f"~{int(math.log(nodes_to_check) / math.log(avg_degree))}"
        else:
            stats['expected_diameter'] = f"~{nodes_to_check}"
    
    # Save to file
    try:
        filename = save_statistics_to_file(stats)
        stats['saved_to_file'] = filename
    except Exception as e:
        print(f"Warning: Could not save statistics to file: {e}")
        stats['saved_to_file'] = f"Failed: {str(e)}"
    
    return stats

def dijkstra_shortest_path(G, source, target=None, max_nodes=None):
    """
    Implementation of Dijkstra's algorithm to find shortest paths from a source node.
    
    Args:
        G: NetworkX graph
        source: Source node
        target: Target node (if None, calculate paths to all nodes)
        max_nodes: Maximum number of nodes to explore (if None, explore all nodes)
        
    Returns:
        distances: Dictionary mapping each node to its shortest distance from source
        paths: Dictionary mapping each node to the shortest path from source
    """
    import heapq
    
    # Check if source is in the graph
    if source not in G:
        raise ValueError(f"Source node {source} not in graph")
    
    # Initialize data structures
    distances = {source: 0}  # Distance from source to node
    paths = {source: [source]}  # Path from source to node
    priority_queue = [(0, source)]  # (distance, node)
    visited = set()
    
    # Process nodes by distance
    nodes_expanded = 0
    
    while priority_queue and (max_nodes is None or nodes_expanded < max_nodes):
        # Get the node with the smallest distance
        current_distance, current_node = heapq.heappop(priority_queue)
        
        # Skip if already visited
        if current_node in visited:
            continue
        
        # Mark as visited
        visited.add(current_node)
        nodes_expanded += 1
        
        # If target reached, we can stop
        if target is not None and current_node == target:
            break
        
        # Check all neighbors
        for neighbor in G.neighbors(current_node):
            # Skip visited neighbors
            if neighbor in visited:
                continue
            
            # Calculate distance to neighbor through current node
            # Assuming all edges have weight 1 (modify if your graph has edge weights)
            distance = current_distance + 1
            
            # If we found a shorter path, update distances and paths
            if neighbor not in distances or distance < distances[neighbor]:
                distances[neighbor] = distance
                paths[neighbor] = paths[current_node] + [neighbor]
                heapq.heappush(priority_queue, (distance, neighbor))
    
    return distances, paths

def draw_shortest_path(G, path, source, target):
    """
    Draw a graph highlighting the shortest path from source to target.
    
    Args:
        G: NetworkX graph
        path: List of nodes in the path
        source: Source node
        target: Target node
    """
    # Import libraries inside function to ensure they're available
    import matplotlib.pyplot as plt
    import networkx as nx
    
    # Create a subgraph with nodes around the path for better visualization
    nodes_to_include = set(path)
    
    # Add some neighboring nodes for context
    for node in path:
        # Make sure neighbors are added safely
        try:
            neighbors = list(G.neighbors(node))[:3]  # Limit to 3 neighbors per node
            nodes_to_include.update(neighbors)
        except:
            # Skip if any issues with this node's neighbors
            continue
    
    # Create the subgraph - ensure all nodes exist in G
    nodes_to_include = [n for n in nodes_to_include if n in G]
    subgraph = G.subgraph(nodes_to_include)
    
    # Create the layout
    pos = nx.spring_layout(subgraph, seed=42)
    
    # Create a new figure
    fig = plt.figure(figsize=(10, 6))
    
    # Draw all nodes
    nx.draw_networkx_nodes(subgraph, pos, node_color='lightblue', node_size=300, alpha=0.8)
    
    # Make sure path nodes exist in the graph before highlighting
    path_in_graph = [n for n in path if n in subgraph]
    
    if path_in_graph:
        # Highlight path nodes
        nx.draw_networkx_nodes(subgraph, pos, nodelist=path_in_graph, 
                             node_color='red', node_size=400, alpha=0.8)
    
        # Highlight source and target if they're in the graph
        if source in subgraph:
            nx.draw_networkx_nodes(subgraph, pos, nodelist=[source],
                                 node_color='green', node_size=500, alpha=0.8)
            
        if target in subgraph:
            nx.draw_networkx_nodes(subgraph, pos, nodelist=[target],
                                 node_color='purple', node_size=500, alpha=0.8)
    
        # Draw all edges
        nx.draw_networkx_edges(subgraph, pos, width=1.0, alpha=0.5)
        
        # Draw path edges safely
        path_edges = []
        for i in range(len(path) - 1):
            if path[i] in subgraph and path[i+1] in subgraph:
                if subgraph.has_edge(path[i], path[i+1]):
                    path_edges.append((path[i], path[i+1]))
                    
        if path_edges:
            nx.draw_networkx_edges(subgraph, pos, edgelist=path_edges, 
                                  width=3, edge_color='red', alpha=0.8)
    
    # Draw labels if not too many nodes
    if len(subgraph) <= 30:
        nx.draw_networkx_labels(subgraph, pos, font_size=8)
    
    plt.title(f"Shortest Path from Node {source} to Node {target}")
    plt.axis('off')
    
    return fig  # Return the figure object

def bellman_ford_shortest_path(G, source, target=None, max_iterations=None):
    """
    Implementation of Bellman-Ford algorithm to find shortest paths from a source node.
    Handles negative edge weights (though in this case edges are unweighted with weight=1).
    
    Args:
        G: NetworkX graph
        source: Source node
        target: Target node (if None, calculate paths to all nodes)
        max_iterations: Maximum number of iterations to run (if None, use V-1 iterations)
        
    Returns:
        distances: Dictionary mapping each node to its shortest distance from source
        paths: Dictionary mapping each node to the shortest path from source
        negative_cycle: Boolean indicating if a negative cycle was detected
    """
    # Check if source is in the graph
    if source not in G:
        raise ValueError(f"Source node {source} not in graph")
    
    # Initialize distance and path dictionaries
    distances = {node: float('infinity') for node in G.nodes()}
    distances[source] = 0
    
    # Initialize predecessor dictionary to reconstruct paths
    predecessors = {node: None for node in G.nodes()}
    
    # If max_iterations is not specified, use V-1 iterations
    if max_iterations is None:
        max_iterations = G.number_of_nodes() - 1
    
    # Main Bellman-Ford algorithm: relax edges V-1 times
    for i in range(max_iterations):
        # Track if any distance was updated in this iteration
        updated = False
        
        # Examine each edge in the graph
        for u, v in G.edges():
            # For undirected graphs, consider edges in both directions
            edge_weight = 1  # All edges have weight 1 in this graph
            
            # Relaxation step for edge u -> v
            if distances[u] != float('infinity') and distances[u] + edge_weight < distances[v]:
                distances[v] = distances[u] + edge_weight
                predecessors[v] = u
                updated = True
            
            # Relaxation step for edge v -> u (for undirected graphs)
            if distances[v] != float('infinity') and distances[v] + edge_weight < distances[u]:
                distances[u] = distances[v] + edge_weight
                predecessors[u] = v
                updated = True
        
        # If no updates in this iteration, we've reached optimal solutions
        if not updated:
            break
    
    # Check for negative cycles
    negative_cycle = False
    for u, v in G.edges():
        edge_weight = 1
        if distances[u] != float('infinity') and distances[u] + edge_weight < distances[v]:
            negative_cycle = True
            break
        # Check the reverse direction as well for undirected graphs
        if distances[v] != float('infinity') and distances[v] + edge_weight < distances[u]:
            negative_cycle = True
            break
    
    # Reconstruct paths
    paths = {}
    for node in G.nodes():
        if distances[node] != float('infinity'):
            path = []
            current = node
            while current is not None:
                path.append(current)
                current = predecessors[current]
            path.reverse()  # Reverse to get path from source to node
            paths[node] = path
    
    # For a specific target, we can stop once we have its path
    if target is not None and target in paths:
        return {target: distances[target]}, {target: paths[target]}, negative_cycle
    
    return distances, paths, negative_cycle

def draw_bellman_ford_path(G, path, source, target):
    """
    Draw a graph highlighting the shortest path from source to target
    found by the Bellman-Ford algorithm.
    
    Args:
        G: NetworkX graph
        path: List of nodes in the path
        source: Source node
        target: Target node
    """
    # Import libraries inside function to ensure they're available
    import matplotlib.pyplot as plt
    import networkx as nx
    
    # Create a subgraph with nodes around the path for better visualization
    nodes_to_include = set(path)
    
    # Add some neighboring nodes for context
    for node in path:
        # Make sure neighbors are added safely
        try:
            neighbors = list(G.neighbors(node))[:3]  # Limit to 3 neighbors per node
            nodes_to_include.update(neighbors)
        except:
            # Skip if any issues with this node's neighbors
            continue
    
    # Create the subgraph - ensure all nodes exist in G
    nodes_to_include = [n for n in nodes_to_include if n in G]
    subgraph = G.subgraph(nodes_to_include)
    
    # Create the layout
    pos = nx.spring_layout(subgraph, seed=42)
    
    # Create a new figure
    fig = plt.figure(figsize=(10, 6))
    
    # Draw all nodes
    nx.draw_networkx_nodes(subgraph, pos, node_color='lightblue', node_size=300, alpha=0.8)
    
    # Make sure path nodes exist in the graph before highlighting
    path_in_graph = [n for n in path if n in subgraph]
    
    if path_in_graph:
        # Highlight path nodes
        nx.draw_networkx_nodes(subgraph, pos, nodelist=path_in_graph, 
                             node_color='red', node_size=400, alpha=0.8)
    
        # Highlight source and target if they're in the graph
        if source in subgraph:
            nx.draw_networkx_nodes(subgraph, pos, nodelist=[source],
                                 node_color='green', node_size=500, alpha=0.8)
            
        if target in subgraph:
            nx.draw_networkx_nodes(subgraph, pos, nodelist=[target],
                                 node_color='purple', node_size=500, alpha=0.8)
    
        # Draw all edges
        nx.draw_networkx_edges(subgraph, pos, width=1.0, alpha=0.5)
        
        # Draw path edges safely
        path_edges = []
        for i in range(len(path) - 1):
            if path[i] in subgraph and path[i+1] in subgraph:
                if subgraph.has_edge(path[i], path[i+1]):
                    path_edges.append((path[i], path[i+1]))
                    
        if path_edges:
            nx.draw_networkx_edges(subgraph, pos, edgelist=path_edges, 
                                  width=3, edge_color='red', alpha=0.8)
    
    # Draw labels if not too many nodes
    if len(subgraph) <= 30:
        nx.draw_networkx_labels(subgraph, pos, font_size=8)
    
    plt.title(f"Bellman-Ford Shortest Path from Node {source} to Node {target}")
    plt.axis('off')
    
    return fig  # Return the figure object

def save_bellman_ford_path_info(source, target, max_iterations, path, negative_cycle):
    """
    Save the Bellman-Ford path information to a file
    
    Args:
        source: Source node
        target: Target node
        max_iterations: Maximum iterations used
        path: The path found by Bellman-Ford algorithm
        negative_cycle: Whether a negative cycle was detected
    """
    import os
    import datetime
    
    try:
        # Create output directory if it doesn't exist
        output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Bellman"
        os.makedirs(output_dir, exist_ok=True)
        
        # Create the filename with timestamp to avoid overwriting
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"bellman_ford_path_{timestamp}.txt")
        
        # Write the information to file
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("Bellman-Ford Shortest Path Results\n")
            f.write("=" * 40 + "\n")
            f.write(f"Generated at: {datetime.datetime.now()}\n\n")
            f.write(f"Source Node: {source}\n")
            f.write(f"Target Node: {target}\n")
            f.write(f"Max Iterations: {max_iterations if max_iterations is not None else 'Default (V-1)'}\n")
            
            if negative_cycle:
                f.write("\nNEGATIVE CYCLE DETECTED: Results may not be optimal\n")
            
            if path:
                f.write(f"Path Length: {len(path) - 1}\n\n")
                f.write("Path:\n")
                f.write(" -> ".join(str(node) for node in path))
            else:
                f.write("\nNo path found between nodes")
        
        return filename
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error saving file: {str(e)}"

def compare_bellman_ford_dijkstra(G, source, target, max_iterations=None, max_nodes=None):
    """
    Compare results from Bellman-Ford and Dijkstra's algorithms
    
    Args:
        G: NetworkX graph
        source: Source node
        target: Target node
        max_iterations: Max iterations for Bellman-Ford
        max_nodes: Max nodes for Dijkstra's
        
    Returns:
        Dictionary with comparison results
    """
    import time
    
    results = {}
    
    # Run Bellman-Ford
    bf_start_time = time.time()
    bf_distances, bf_paths, negative_cycle = bellman_ford_shortest_path(
        G, source, target, max_iterations
    )
    bf_end_time = time.time()
    
    # Import Dijkstra's algorithm
    
    
    # Run Dijkstra
    dijkstra_start_time = time.time()
    dijkstra_distances, dijkstra_paths = dijkstra_shortest_path(
        G, source, target, max_nodes
    )
    dijkstra_end_time = time.time()
    
    # Compute results
    results['bellman_ford_time'] = bf_end_time - bf_start_time
    results['dijkstra_time'] = dijkstra_end_time - dijkstra_start_time
    
    if target in bf_paths and target in dijkstra_paths:
        results['bellman_ford_distance'] = bf_distances[target]
        results['dijkstra_distance'] = dijkstra_distances[target]
        results['bellman_ford_path'] = bf_paths[target]
        results['dijkstra_path'] = dijkstra_paths[target]
        results['same_result'] = (bf_distances[target] == dijkstra_distances[target])
    else:
        results['path_found'] = False
    
    results['negative_cycle'] = negative_cycle
    
    return results

def prim_algorithm(G, start_node=None):
    """
    Implementation of Prim's algorithm to find the minimum spanning tree.
    
    Args:
        G (networkx.Graph): The undirected graph to find MST for
        start_node: Optional starting node (defaults to first node in graph)
    
    Returns:
        mst (networkx.Graph): The minimum spanning tree
        total_weight (float): The total weight of the MST
        edges_in_mst (list): List of edges in the MST with their weights
    """
    import heapq
    import networkx as nx
    
    if not G:
        raise ValueError("Graph is empty")
    
    # If no start node specified, use the first node
    if start_node is None:
        start_node = list(G.nodes())[0]
    
    # Initialize data structures
    mst = nx.Graph()  # MST will be built here
    visited = {start_node}  # Set of visited nodes
    edges = []  # Priority queue for edges
    edges_in_mst = []  # To track edges added to MST
    
    # Add all edges from start node to the priority queue
    for neighbor, edge_data in G[start_node].items():
        # Use 'weight' attribute if it exists, otherwise default to 1
        weight = edge_data.get('weight', 1)
        heapq.heappush(edges, (weight, start_node, neighbor))
    
    total_weight = 0
    
    # Run Prim's algorithm
    while edges and len(visited) < len(G.nodes()):
        # Get edge with minimum weight
        weight, u, v = heapq.heappop(edges)
        
        # Skip if both ends are already in MST
        if v in visited:
            continue
        
        # Add node and edge to MST
        visited.add(v)
        mst.add_edge(u, v, weight=weight)
        total_weight += weight
        edges_in_mst.append((u, v, weight))
        
        # Add edges from the newly added node
        for neighbor, edge_data in G[v].items():
            if neighbor not in visited:
                # Use 'weight' attribute if it exists, otherwise default to 1
                weight = edge_data.get('weight', 1)
                heapq.heappush(edges, (weight, v, neighbor))
    
    # Check if MST includes all nodes
    if len(mst.nodes()) != len(G.nodes()):
        print(f"Warning: MST only contains {len(mst.nodes())} of {len(G.nodes())} nodes. Graph may not be connected.")
    
    return mst, total_weight, edges_in_mst

def draw_mst(G, mst, title="Minimum Spanning Tree"):
    """
    Draw the MST using matplotlib and networkx.
    
    Args:
        G (networkx.Graph): Original graph
        mst (networkx.Graph): Minimum spanning tree
        title (str): Title for the plot
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)  # Use same layout for both graphs
    
    # Draw original graph edges
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color='gray')
    
    # Draw MST edges
    nx.draw_networkx_edges(mst, pos, width=2, edge_color='red')
    
    # Draw all nodes
    nx.draw_networkx_nodes(G, pos, node_size=50, node_color='skyblue')
    
    # Highlight MST nodes
    nx.draw_networkx_nodes(mst, pos, node_size=100, node_color='red')
    
    # Add labels to nodes
    if len(mst) <= 50:  # Only add labels if small enough to be readable
        nx.draw_networkx_labels(mst, pos, font_size=8)
    
    plt.title(title)
    plt.axis('off')
    return plt.gcf()  # Return the figure

def save_mst_info(G, mst, total_weight, edges_in_mst, output_dir):
    """
    Save MST information to files.
    
    Args:
        G (networkx.Graph): Original graph
        mst (networkx.Graph): Minimum spanning tree
        total_weight (float): Total weight of the MST
        edges_in_mst (list): List of edges in the MST
        output_dir (str): Directory to save files
    """
    import os
    import datetime
    import json
    import matplotlib.pyplot as plt
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp for filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save figure
    plt.figure(figsize=(12, 8))
    fig = draw_mst(G, mst)
    fig_path = os.path.join(output_dir, f"mst_visualization_{timestamp}.png")
    plt.savefig(fig_path)
    plt.close()
    
    # Save JSON with MST information
    mst_info = {
        "original_graph": {
            "nodes": len(G.nodes()),
            "edges": len(G.edges())
        },
        "mst": {
            "nodes": len(mst.nodes()),
            "edges": len(mst.edges()),
            "total_weight": total_weight
        },
        "edges_in_mst": [{"from": u, "to": v, "weight": w} for u, v, w in edges_in_mst],
        "timestamp": timestamp
    }
    
    json_path = os.path.join(output_dir, f"mst_info_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(mst_info, f, indent=2)
    
    # Save text summary
    txt_path = os.path.join(output_dir, f"mst_summary_{timestamp}.txt")
    with open(txt_path, 'w') as f:
        f.write(f"Minimum Spanning Tree Analysis\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Original Graph: {len(G.nodes())} nodes, {len(G.edges())} edges\n")
        f.write(f"MST: {len(mst.nodes())} nodes, {len(mst.edges())} edges\n")
        f.write(f"Total MST Weight: {total_weight}\n\n")
        f.write("Edges in MST:\n")
        for i, (u, v, w) in enumerate(edges_in_mst, 1):
            f.write(f"{i}. {u} -- {v} (weight: {w})\n")
    
    return fig_path, json_path, txt_path

def kruskal_algorithm(G):
    """
    Implementation of Kruskal's algorithm to find the minimum spanning tree.
    
    Args:
        G (networkx.Graph): The undirected graph to find MST for
    
    Returns:
        mst (networkx.Graph): The minimum spanning tree
        total_weight (float): The total weight of the MST
        edges_in_mst (list): List of edges in the MST with their weights
    """
    import networkx as nx
    
    if not G:
        raise ValueError("Graph is empty")
    
    # Initialize the MST and edge list
    mst = nx.Graph()
    
    # Add all nodes from original graph to MST
    mst.add_nodes_from(G.nodes())
    
    # Initialize disjoint-set data structure for union-find operations
    parent = {node: node for node in G.nodes()}
    rank = {node: 0 for node in G.nodes()}
    
    # Function to find the parent of a node with path compression
    def find(node):
        if parent[node] != node:
            parent[node] = find(parent[node])  # Path compression
        return parent[node]
    
    # Function to unite two sets
    def union(node1, node2):
        root1 = find(node1)
        root2 = find(node2)
        
        if root1 == root2:
            return
        
        # Union by rank
        if rank[root1] < rank[root2]:
            parent[root1] = root2
        elif rank[root1] > rank[root2]:
            parent[root2] = root1
        else:
            parent[root2] = root1
            rank[root1] += 1
    
    # Get all edges with weights and sort them
    edges = []
    for u, v, data in G.edges(data=True):
        # Use 'weight' attribute if it exists, otherwise default to 1
        weight = data.get('weight', 1)
        edges.append((weight, u, v))
    
    # Sort edges by weight
    edges.sort()
    
    total_weight = 0
    edges_in_mst = []
    
    # Process edges in order of increasing weight
    for weight, u, v in edges:
        if find(u) != find(v):  # Check if adding this edge creates a cycle
            union(u, v)  # Merge the sets
            mst.add_edge(u, v, weight=weight)  # Add edge to MST
            total_weight += weight
            edges_in_mst.append((u, v, weight))
    
    # Check if MST includes all nodes
    if len(mst.edges()) != len(G.nodes()) - 1 and len(G.nodes()) > 1:
        print(f"Warning: MST has {len(mst.edges())} edges but should have {len(G.nodes())-1}. Graph may not be connected.")
    
    return mst, total_weight, edges_in_mst

def draw_mst(G, mst, title="Minimum Spanning Tree"):
    """
    Draw the MST using matplotlib and networkx.
    
    Args:
        G (networkx.Graph): Original graph
        mst (networkx.Graph): Minimum spanning tree
        title (str): Title for the plot
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)  # Use same layout for both graphs
    
    # Draw original graph edges
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color='gray')
    
    # Draw MST edges
    nx.draw_networkx_edges(mst, pos, width=2, edge_color='blue')
    
    # Draw all nodes
    nx.draw_networkx_nodes(G, pos, node_size=50, node_color='skyblue')
    
    # Highlight MST nodes
    nx.draw_networkx_nodes(mst, pos, node_size=100, node_color='blue')
    
    # Add labels to nodes
    if len(mst) <= 50:  # Only add labels if small enough to be readable
        nx.draw_networkx_labels(mst, pos, font_size=8)
    
    plt.title(title)
    plt.axis('off')
    return plt.gcf()  # Return the figure

def save_mst_info(G, mst, total_weight, edges_in_mst, output_dir):
    """
    Save MST information to files.
    
    Args:
        G (networkx.Graph): Original graph
        mst (networkx.Graph): Minimum spanning tree
        total_weight (float): Total weight of the MST
        edges_in_mst (list): List of edges in the MST
        output_dir (str): Directory to save files
    """
    import os
    import datetime
    import json
    import matplotlib.pyplot as plt
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp for filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save figure
    plt.figure(figsize=(12, 8))
    fig = draw_mst(G, mst)
    fig_path = os.path.join(output_dir, f"mst_visualization_{timestamp}.png")
    plt.savefig(fig_path)
    plt.close()
    
    # Save JSON with MST information
    mst_info = {
        "original_graph": {
            "nodes": len(G.nodes()),
            "edges": len(G.edges())
        },
        "mst": {
            "nodes": len(mst.nodes()),
            "edges": len(mst.edges()),
            "total_weight": total_weight
        },
        "edges_in_mst": [{"from": u, "to": v, "weight": w} for u, v, w in edges_in_mst],
        "timestamp": timestamp
    }
    
    json_path = os.path.join(output_dir, f"mst_info_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(mst_info, f, indent=2)
    
    # Save text summary
    txt_path = os.path.join(output_dir, f"mst_summary_{timestamp}.txt")
    with open(txt_path, 'w') as f:
        f.write(f"Minimum Spanning Tree Analysis (Kruskal's Algorithm)\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Original Graph: {len(G.nodes())} nodes, {len(G.edges())} edges\n")
        f.write(f"MST: {len(mst.nodes())} nodes, {len(mst.edges())} edges\n")
        f.write(f"Total MST Weight: {total_weight}\n\n")
        f.write("Edges in MST:\n")
        for i, (u, v, w) in enumerate(edges_in_mst, 1):
            f.write(f"{i}. {u} -- {v} (weight: {w})\n")
    
    return fig_path, json_path, txt_path

def find_all_cycles(G):
    """
    Find all simple cycles in an undirected graph using DFS.
    
    Args:
        G (networkx.Graph): The undirected graph to find cycles in
    
    Returns:
        list: List of cycles, where each cycle is a list of nodes
    """
    import networkx as nx
    
    if not G:
        raise ValueError("Graph is empty")
    
    # Convert undirected graph to directed for cycle detection
    # This creates two directed edges for each undirected edge
    DG = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        DG.add_edge(u, v, **data)
        DG.add_edge(v, u, **data)  # Add reverse edge
    
    # Use NetworkX's built-in cycle finder
    cycles = list(nx.simple_cycles(DG))
    
    # Filter out duplicates (cycles that are the same but with different starting points)
    unique_cycles = []
    seen_cycles = set()
    
    for cycle in cycles:
        # Skip self-loops and parallel edges
        if len(cycle) <= 2:
            continue
            
        # Create a canonical representation of the cycle
        # by starting with the smallest node and converting to tuple
        min_idx = cycle.index(min(cycle))
        canonical = tuple(cycle[min_idx:] + cycle[:min_idx])
        
        # Create the reverse of the canonical representation
        reverse_canonical = tuple(reversed(canonical))
        
        # Check if we've seen this cycle before
        if canonical not in seen_cycles and reverse_canonical not in seen_cycles:
            seen_cycles.add(canonical)
            unique_cycles.append(list(canonical))
    
    return unique_cycles

def draw_cycles(G, cycles, max_cycles=5, title="Detected Cycles in Graph"):
    """
    Draw the graph with highlighted cycles.
    
    Args:
        G (networkx.Graph): Original graph
        cycles (list): List of cycles, where each cycle is a list of nodes
        max_cycles (int): Maximum number of cycles to highlight
        title (str): Title for the plot
    
    Returns:
        matplotlib.figure.Figure: The figure with the graph and highlighted cycles
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    import matplotlib.cm as cm
    import numpy as np
    
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42)  # Set a seed for reproducible layout
    
    # Draw original graph edges as light gray
    nx.draw_networkx_edges(G, pos, alpha=0.2, edge_color='gray')
    
    # Draw original graph nodes
    nx.draw_networkx_nodes(G, pos, node_size=50, node_color='skyblue')
    
    # Create a colormap for cycles
    colors = cm.rainbow(np.linspace(0, 1, min(len(cycles), max_cycles)))
    
    # Draw each cycle with a different color
    for i, cycle in enumerate(cycles[:max_cycles]):
        # Create a subgraph for the cycle edges
        cycle_edges = [(cycle[j], cycle[(j+1) % len(cycle)]) for j in range(len(cycle))]
        
        # Highlight the cycle edges
        nx.draw_networkx_edges(
            G, pos, 
            edgelist=cycle_edges, 
            width=3, 
            alpha=0.8, 
            edge_color=[colors[i]]
        )
        
        # Highlight the cycle nodes
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=cycle, 
            node_size=120, 
            node_color=[colors[i]], 
            alpha=0.8
        )
    
    # Add labels to nodes if the graph is not too large
    if len(G) <= 50:
        nx.draw_networkx_labels(G, pos, font_size=8)
    
    # Add cycle information
    plt.figtext(
        0.5, 0.01, 
        f'Found {len(cycles)} cycles. Showing {min(len(cycles), max_cycles)} cycles.', 
        ha='center'
    )
    
    plt.title(title)
    plt.axis('off')
    return plt.gcf()  # Return the figure

def save_cycles_info(G, cycles, output_dir):
    """
    Save cycle detection information to files.
    
    Args:
        G (networkx.Graph): Original graph
        cycles (list): List of cycles, where each cycle is a list of nodes
        output_dir (str): Directory to save files
    
    Returns:
        tuple: (fig_path, json_path, txt_path) - Paths to the saved files
    """
    import os
    import datetime
    import json
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import matplotlib.cm as cm
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp for filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save figure with up to 10 cycles
    plt.figure(figsize=(12, 10))
    fig = draw_cycles(G, cycles, max_cycles=10)
    fig_path = os.path.join(output_dir, f"cycles_visualization_{timestamp}.png")
    plt.savefig(fig_path)
    plt.close()
    
    # Save JSON with cycle information
    cycles_info = {
        "graph_info": {
            "nodes": len(G.nodes()),
            "edges": len(G.edges())
        },
        "total_cycles": len(cycles),
        "cycles": [{"nodes": cycle, "length": len(cycle)} for cycle in cycles],
        "timestamp": timestamp
    }
    
    json_path = os.path.join(output_dir, f"cycles_info_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(cycles_info, f, indent=2)
    
    # Save text summary
    txt_path = os.path.join(output_dir, f"cycles_summary_{timestamp}.txt")
    with open(txt_path, 'w') as f:
        f.write(f"Cycle Detection Analysis\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Graph: {len(G.nodes())} nodes, {len(G.edges())} edges\n")
        f.write(f"Total cycles found: {len(cycles)}\n\n")
        
        for i, cycle in enumerate(cycles, 1):
            cycle_str = " -> ".join(str(node) for node in cycle) + " -> " + str(cycle[0])
            f.write(f"Cycle {i} (length {len(cycle)}): {cycle_str}\n")
    
    return fig_path, json_path, txt_path

def find_all_cycles(G, max_cycles=5000, max_length=None):
    """
    Find cycles in an undirected graph using a more efficient approach.
    
    Args:
        G (networkx.Graph): The undirected graph to find cycles in
        max_cycles (int): Maximum number of cycles to find before stopping
        max_length (int, optional): Maximum cycle length to consider
        
    Returns:
        list: List of cycles, where each cycle is a list of nodes
    """
    import networkx as nx
    
    if not G:
        raise ValueError("Graph is empty")
    
    # For large graphs, use a different approach
    if len(G) > 500:
        return find_cycles_basis(G, max_cycles)
    
    # For smaller graphs, use the original method but with optimizations
    # Convert undirected graph to directed for cycle detection
    DG = nx.DiGraph()
    for u, v in G.edges():
        DG.add_edge(u, v)
        DG.add_edge(v, u)  # Add reverse edge
    
    # Use NetworkX's built-in cycle finder with a limit
    try:
        if max_length:
            cycles = list(nx.simple_cycles(DG, length_bound=max_length))[:max_cycles]
        else:
            cycles = list(nx.simple_cycles(DG))[:max_cycles]
    except:
        # Fall back to the basis method if we hit problems
        return find_cycles_basis(G, max_cycles)
    
    # Filter out duplicates (cycles that are the same but with different starting points)
    unique_cycles = []
    seen_cycles = set()
    
    for cycle in cycles:
        # Skip self-loops and parallel edges
        if len(cycle) <= 2:
            continue
            
        # Create a canonical representation of the cycle
        min_idx = cycle.index(min(cycle))
        canonical = tuple(cycle[min_idx:] + cycle[:min_idx])
        reverse_canonical = tuple(reversed(canonical))
        
        # Check if we've seen this cycle before
        if canonical not in seen_cycles and reverse_canonical not in seen_cycles:
            seen_cycles.add(canonical)
            unique_cycles.append(list(canonical))
            
            # Break early if we found enough cycles
            if len(unique_cycles) >= max_cycles:
                break
    
    return unique_cycles

def find_cycles_basis(G, max_cycles=5000):
    """
    Find cycles using cycle basis - more efficient for large graphs.
    
    Args:
        G (networkx.Graph): The undirected graph to find cycles in
        max_cycles (int): Maximum number of cycles to return
        
    Returns:
        list: List of cycles, where each cycle is a list of nodes
    """
    import networkx as nx
    
    # Find a cycle basis (much faster than enumerating all simple cycles)
    try:
        # Get fundamental cycles
        cycle_basis = nx.cycle_basis(G)
        
        # Return limited number of cycles
        return cycle_basis[:max_cycles]
    except:
        # If that fails, try minimum cycle basis
        try:
            cycle_basis = nx.minimum_cycle_basis(G)
            return list(cycle_basis)[:max_cycles]
        except:
            # If everything fails, try to find some cycles manually
            return find_sample_cycles(G, max_cycles)

def find_sample_cycles(G, max_cycles=100):
    """
    Find some sample cycles in the graph using DFS.
    This is a fallback method for very large graphs.
    
    Args:
        G (networkx.Graph): The undirected graph to find cycles in
        max_cycles (int): Maximum number of cycles to find
        
    Returns:
        list: List of cycles, where each cycle is a list of nodes
    """
    import networkx as nx
    import random
    
    cycles = []
    
    # Try to find cycles starting from random nodes
    nodes = list(G.nodes())
    random.shuffle(nodes)
    
    # Take a sample of the graph if it's very large
    if len(G) > 1000:
        # Create a connected subgraph
        subgraph_nodes = set()
        start_node = random.choice(nodes)
        subgraph_nodes.add(start_node)
        
        # Add neighbors until we have a reasonable size
        front = list(G.neighbors(start_node))
        while len(subgraph_nodes) < 500 and front:
            node = front.pop(0)
            if node not in subgraph_nodes:
                subgraph_nodes.add(node)
                front.extend([n for n in G.neighbors(node) if n not in subgraph_nodes])
        
        # Create the subgraph
        G = G.subgraph(subgraph_nodes).copy()
        nodes = list(G.nodes())
    
    # Try to find cycles from some starting nodes
    for start_node in nodes[:min(100, len(nodes))]:
        if len(cycles) >= max_cycles:
            break
            
        # Try to find cycles using BFS
        for path in nx.shortest_simple_paths(G, start_node, start_node):
            if len(path) > 1:  # Valid cycle found
                # Canonicalize the cycle
                min_idx = path.index(min(path))
                cycle = path[min_idx:-1] + path[:min_idx]
                
                cycles.append(cycle)
                if len(cycles) >= max_cycles:
                    break
    
    return cycles

def measure_execution_time(algorithm_func, *args, **kwargs):
    """
    Measure execution time of an algorithm function.
    
    Args:
        algorithm_func (function): The algorithm function to measure
        *args, **kwargs: Arguments to pass to the algorithm function
        
    Returns:
        tuple: (result, execution_time_ms) - Result of the function and execution time in milliseconds
    """
    import time
    
    # Record start time
    start_time = time.time()
    
    # Execute the algorithm
    result = algorithm_func(*args, **kwargs)
    
    # Calculate execution time in milliseconds
    execution_time_ms = (time.time() - start_time) * 1000
    
    return result, execution_time_ms

def save_execution_times(execution_times, output_dir="C:\\Users\\Anhar\\Desktop\\Algo Project\\output\\Ex Times"):
    """
    Save algorithm execution times to files.
    
    Args:
        execution_times (dict): Dictionary with algorithm names as keys and execution times as values
        output_dir (str): Directory to save files
        
    Returns:
        tuple: (summary_path, json_path) - Paths to the saved files
    """
    import os
    import datetime
    import json
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp for filenames
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save JSON with execution times
    json_path = os.path.join(output_dir, f"execution_times_{timestamp}.json")
    with open(json_path, 'w') as f:
        json.dump(execution_times, f, indent=2)
    
    # Save text summary
    summary_path = os.path.join(output_dir, f"execution_times_summary_{timestamp}.txt")
    with open(summary_path, 'w') as f:
        f.write(f"Algorithm Execution Time Analysis\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Write execution times in a table format
        f.write(f"{'Algorithm':<20} {'Time (ms)':<15} {'Time (s)':<10}\n")
        f.write("-" * 45 + "\n")
        
        for algo_name, time_ms in execution_times.items():
            time_s = time_ms / 1000
            f.write(f"{algo_name:<20} {time_ms:<15.2f} {time_s:<10.4f}\n")
    
    # Create a bar chart visualization
    plt.figure(figsize=(10, 6))
    
    algorithms = list(execution_times.keys())
    times = list(execution_times.values())
    
    # Create bar chart
    plt.bar(algorithms, times, color='skyblue')
    plt.xlabel('Algorithm')
    plt.ylabel('Execution Time (ms)')
    plt.title('Algorithm Execution Times Comparison')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the figure
    chart_path = os.path.join(output_dir, f"execution_times_chart_{timestamp}.png")
    plt.savefig(chart_path)
    plt.close()
    
    return summary_path, json_path, chart_path

def measure_all_algorithms(G, start_node=None, sample_size=None):
    """
    Measure and save execution times for all graph algorithms.
    
    Args:
        G (networkx.Graph): The graph to run algorithms on
        start_node (any, optional): Starting node for traversals and path algorithms
        sample_size (int, optional): Number of nodes to sample for large graphs
        
    Returns:
        dict: Dictionary with algorithm names and execution times
    """
    import networkx as nx
    import os
    import sys
    import random
    
    # Increase recursion limit for large graphs
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(5000)  # Increase limit but not too much to avoid stack overflow
    
    # Create a smaller subgraph if the graph is too large
    try:
        if sample_size and len(G) > sample_size:
            # Sample nodes
            if start_node is None and G.nodes():
                start_node = list(G.nodes())[0]
                
            # Create a connected sample around the start node
            sampled_nodes = set([start_node])
            frontier = list(G.neighbors(start_node))
            
            while len(sampled_nodes) < sample_size and frontier:
                next_node = frontier.pop(0)
                if next_node not in sampled_nodes:
                    sampled_nodes.add(next_node)
                    frontier.extend([n for n in G.neighbors(next_node) 
                                    if n not in sampled_nodes and n not in frontier])
                    
            # If we couldn't get enough connected nodes, add random ones
            if len(sampled_nodes) < sample_size:
                remaining = sample_size - len(sampled_nodes)
                available = [n for n in G.nodes() if n not in sampled_nodes]
                if available:
                    sampled_nodes.update(random.sample(available, 
                                                    min(remaining, len(available))))
            
            # Create the subgraph
            subG = G.subgraph(sampled_nodes).copy()
            print(f"Created sample graph with {len(subG)} nodes and {subG.number_of_edges()} edges")
        else:
            subG = G
            
        # Use the first node as start_node if not provided
        if start_node is None and subG.nodes():
            start_node = list(subG.nodes())[0]
            
        # Dictionary to store execution times
        execution_times = {}
        
        # Define safe versions of algorithms that won't cause recursion errors
        
        def safe_dfs(graph, source):
            # Iterative DFS to avoid recursion issues
            visited = set()
            stack = [source]
            parent_map = {source: None}
            
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    for neighbor in graph.neighbors(node):
                        if neighbor not in visited:
                            parent_map[neighbor] = node
                            stack.append(neighbor)
            
            return visited, parent_map
        
        def safe_bfs(graph, source):
            # BFS implementation
            visited = set([source])
            queue = [source]
            parent_map = {source: None}
            
            while queue:
                node = queue.pop(0)
                for neighbor in graph.neighbors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        parent_map[neighbor] = node
                        queue.append(neighbor)
            
            return visited, parent_map
        
        # Measure BFS execution time
        _, execution_times["BFS"] = measure_execution_time(
            safe_bfs, subG, start_node
        )
        
        # Measure DFS execution time
        _, execution_times["DFS"] = measure_execution_time(
            safe_dfs, subG, start_node
        )
        
        # Make sure graph has weights for path and MST algorithms
        if not all('weight' in subG[u][v] for u, v in subG.edges()):
            # Add unit weights if missing
            for u, v in subG.edges():
                if 'weight' not in subG[u][v]:
                    subG[u][v]['weight'] = 1.0
        
        # Choose end node for path algorithms
        end_nodes = list(subG.nodes())
        end_node = end_nodes[-1] if len(end_nodes) > 1 else start_node
        
        # For path algorithms, ensure the end node is reachable
        try:
            # Find a valid end node that's reachable from start_node
            reachable = nx.descendants(subG, start_node)
            if reachable and end_node not in reachable:
                end_node = list(reachable)[0]
        except:
            # If there's an error, just use any node as end_node
            pass
        
        # Measure Dijkstra's algorithm execution time
        try:
            _, execution_times["Dijkstra"] = measure_execution_time(
                nx.dijkstra_path, subG, start_node, end_node
            )
        except Exception as e:
            execution_times["Dijkstra"] = -1  # Mark as failed
            print(f"Dijkstra failed: {str(e)}")
        
        # Measure Bellman-Ford algorithm execution time
        try:
            _, execution_times["Bellman-Ford"] = measure_execution_time(
                nx.bellman_ford_path, subG, start_node, end_node
            )
        except Exception as e:
            execution_times["Bellman-Ford"] = -1  # Mark as failed
            print(f"Bellman-Ford failed: {str(e)}")
        
        # Measure Prim's MST algorithm execution time
        try:
            _, execution_times["Prim"] = measure_execution_time(
                nx.minimum_spanning_tree, subG, algorithm='prim'
            )
        except Exception as e:
            execution_times["Prim"] = -1  # Mark as failed
            print(f"Prim's MST failed: {str(e)}")
        
        # Measure Kruskal's MST algorithm execution time
        try:
            _, execution_times["Kruskal"] = measure_execution_time(
                nx.minimum_spanning_tree, subG, algorithm='kruskal'
            )
        except Exception as e:
            execution_times["Kruskal"] = -1  # Mark as failed
            print(f"Kruskal's MST failed: {str(e)}")
            
    except Exception as e:
        print(f"Error in performance measurement: {str(e)}")
        # Return partial results if available
        if not 'execution_times' in locals():
            execution_times = {"Error": str(e)}
    
    finally:
        # Restore the original recursion limit
        sys.setrecursionlimit(old_limit)
    
    # Save the execution times
    summary_path, json_path, chart_path = save_execution_times(execution_times)
    
    print(f"Execution times saved to {os.path.dirname(summary_path)}")
    return execution_times

def bfs_with_trace(G, source, max_nodes=None):
    """
    Perform BFS traversal with detailed tracing of queue operations.
    
    Args:
        G (networkx.Graph): The graph to traverse
        source: Starting node for BFS
        max_nodes (int, optional): Maximum number of nodes to visit
        
    Returns:
        tuple: (visited, parent_map, trace) - Set of visited nodes, parent map, and trace log
    """
    from collections import deque
    
    visited = set([source])
    queue = deque([source])
    parent_map = {source: None}
    
    # Initialize trace log
    trace = []
    trace.append(f"BFS Trace starting from node {source}")
    trace.append(f"Initialize queue with starting node: Queue = {list(queue)}")
    
    step = 1
    
    while queue and (max_nodes is None or len(visited) < max_nodes):
        trace.append(f"\nStep {step}:")
        node = queue.popleft()
        trace.append(f"Dequeue node {node}: Queue = {list(queue)}")
        
        neighbors = list(G.neighbors(node))
        trace.append(f"Exploring neighbors of {node}: {neighbors}")
        
        for neighbor in neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = node
                queue.append(neighbor)
                trace.append(f"  Node {neighbor} not visited. Add to queue: Queue = {list(queue)}")
                
                # Check if we've reached the maximum number of nodes
                if max_nodes is not None and len(visited) >= max_nodes:
                    trace.append(f"\nReached maximum number of nodes ({max_nodes}). Terminating early.")
                    return visited, parent_map, trace
            else:
                trace.append(f"  Node {neighbor} already visited. Skip.")
        
        step += 1
    
    return visited, parent_map, trace

def prim_mst_with_trace(G):
    """
    Prim's algorithm for finding minimum spanning tree with detailed queue tracing.
    
    Args:
        G (networkx.Graph): The graph to find MST in
        
    Returns:
        tuple: (mst_edges, trace) - List of MST edges and trace log
    """
    import networkx as nx
    import heapq
    
    if not G.nodes():
        return [], ["Graph is empty"]
    
    # Start with an arbitrary node
    start_node = list(G.nodes())[0]
    
    # Initialize trace log
    trace = []
    trace.append(f"Prim's MST Trace starting from node {start_node}")
    
    # Initialize data structures
    mst_edges = []
    visited = {start_node}
    
    # Create a priority queue for edges
    edge_queue = []
    trace.append(f"Initialize priority queue")
    
    # Add all edges connected to start_node to the queue
    for neighbor in G.neighbors(start_node):
        weight = G[start_node][neighbor].get('weight', 1.0)
        heapq.heappush(edge_queue, (weight, start_node, neighbor))
        trace.append(f"Add edge ({start_node}, {neighbor}) with weight {weight} to queue")
    
    trace.append(f"Initial queue: {[(w, u, v) for w, u, v in edge_queue]}")
    
    step = 1
    
    while edge_queue and len(visited) < len(G):
        trace.append(f"\nStep {step}:")
        weight, u, v = heapq.heappop(edge_queue)
        trace.append(f"Pop edge ({u}, {v}) with weight {weight} from queue")
        
        if v not in visited:
            trace.append(f"Node {v} not visited. Add edge ({u}, {v}) to MST")
            visited.add(v)
            mst_edges.append((u, v, weight))
            
            # Add all edges connected to the new node
            trace.append(f"Exploring edges from new node {v}:")
            for neighbor in G.neighbors(v):
                if neighbor not in visited:
                    weight = G[v][neighbor].get('weight', 1.0)
                    heapq.heappush(edge_queue, (weight, v, neighbor))
                    trace.append(f"  Add edge ({v}, {neighbor}) with weight {weight} to queue")
                else:
                    trace.append(f"  Node {neighbor} already visited. Skip.")
            
            trace.append(f"Updated queue: {[(w, u, v) for w, u, v in edge_queue]}")
        else:
            trace.append(f"Node {v} already visited. Skip this edge.")
        
        step += 1
    
    return mst_edges, trace

def kruskal_mst_with_trace(G):
    """
    Kruskal's algorithm for finding minimum spanning tree with detailed tracing.
    
    Args:
        G (networkx.Graph): The graph to find MST in
        
    Returns:
        tuple: (mst_edges, trace) - List of MST edges and trace log
    """
    # Initialize trace log
    trace = []
    trace.append(f"Kruskal's MST Trace")
    
    # Function to find the parent of a node in the disjoint set
    def find(parent, i):
        if parent[i] != i:
            parent[i] = find(parent, parent[i])  # Path compression
        return parent[i]
    
    # Function to perform union of two sets
    def union(parent, rank, x, y):
        root_x = find(parent, x)
        root_y = find(parent, y)
        
        # Attach smaller rank tree under root of higher rank tree
        if rank[root_x] < rank[root_y]:
            parent[root_x] = root_y
            trace.append(f"  Union: Attach {root_x} under {root_y}")
        elif rank[root_x] > rank[root_y]:
            parent[root_y] = root_x
            trace.append(f"  Union: Attach {root_y} under {root_x}")
        else:
            # If ranks are same, make one as root and increment its rank
            parent[root_y] = root_x
            rank[root_x] += 1
            trace.append(f"  Union: Attach {root_y} under {root_x} and increase rank of {root_x}")
    
    # Create a list to store edges of the graph
    edges = []
    for u, v, d in G.edges(data=True):
        weight = d.get('weight', 1.0)
        edges.append((u, v, weight))
    
    # Sort edges by weight
    edges.sort(key=lambda x: x[2])
    trace.append(f"Sorted edges by weight: {[(u, v, w) for u, v, w in edges]}")
    
    # Initialize disjoint set data structures
    parent = {}
    rank = {}
    for node in G.nodes():
        parent[node] = node
        rank[node] = 0
    
    trace.append(f"Initialize disjoint sets for {len(G.nodes())} nodes")
    
    # Initialize MST
    mst_edges = []
    edge_count = 0
    step = 1
    
    # Process edges in sorted order
    for u, v, weight in edges:
        trace.append(f"\nStep {step}:")
        trace.append(f"Consider edge ({u}, {v}) with weight {weight}")
        
        root_u = find(parent, u)
        root_v = find(parent, v)
        trace.append(f"Find root of {u} = {root_u}")
        trace.append(f"Find root of {v} = {root_v}")
        
        # Check if including this edge creates a cycle
        if root_u != root_v:
            mst_edges.append((u, v, weight))
            union(parent, rank, root_u, root_v)
            trace.append(f"Edge ({u}, {v}) added to MST")
            edge_count += 1
            
            # If we have enough edges, stop
            if edge_count == len(G.nodes()) - 1:
                trace.append("MST complete. Breaking.")
                break
        else:
            trace.append(f"Edge ({u}, {v}) creates cycle. Skip.")
        
        step += 1
    
    return mst_edges, trace

def dijkstra_with_trace(G, source, target=None, max_nodes=None):
    """
    Dijkstra's algorithm with detailed tracing of priority queue operations.
    
    Args:
        G (networkx.Graph): The graph to find shortest paths in
        source: Starting node for path finding
        target: Target node (optional - if None, find all paths)
        max_nodes (int, optional): Maximum number of nodes to process
        
    Returns:
        tuple: (distances, paths, trace) - Dictionary with shortest distances, dictionary with paths, and trace log
    """
    import heapq
    
    # Initialize trace log
    trace = []
    trace.append(f"Dijkstra's Shortest Path Trace from node {source}")
    
    # Initialize data structures
    distances = {source: 0}  # Dictionary to store shortest distances
    paths = {source: [source]}  # Dictionary to store paths
    priority_queue = [(0, source)]  # Priority queue as a list of (distance, node) tuples
    visited = set()
    
    trace.append(f"Initialize priority queue with starting node: Queue = {priority_queue}")
    
    step = 1
    
    while priority_queue and (max_nodes is None or len(visited) < max_nodes):
        trace.append(f"\nStep {step}:")
        current_distance, current_node = heapq.heappop(priority_queue)
        trace.append(f"Pop node {current_node} with distance {current_distance} from queue")
        
        # If we already processed this node or found a shorter path, skip
        if current_node in visited:
            trace.append(f"Node {current_node} already visited. Skip.")
            continue
        
        # If target is reached, we're done
        if target is not None and current_node == target:
            trace.append(f"Target node {target} reached. Algorithm terminated.")
            break
        
        # Mark node as visited
        visited.add(current_node)
        trace.append(f"Mark node {current_node} as visited")
        
        # Explore neighbors
        neighbors = list(G.neighbors(current_node))
        trace.append(f"Exploring neighbors of {current_node}: {neighbors}")
        
        for neighbor in neighbors:
            if neighbor in visited:
                trace.append(f"  Node {neighbor} already visited. Skip.")
                continue
                
            weight = G[current_node][neighbor].get('weight', 1.0)
            distance = current_distance + weight
            
            # If we've found a shorter path, update
            if neighbor not in distances or distance < distances[neighbor]:
                trace.append(f"  Found shorter path to {neighbor} with distance {distance}")
                distances[neighbor] = distance
                paths[neighbor] = paths[current_node] + [neighbor]
                heapq.heappush(priority_queue, (distance, neighbor))
                trace.append(f"  Update queue: {priority_queue}")
            else:
                trace.append(f"  No shorter path to {neighbor} found")
        
        step += 1
    
    if max_nodes is not None and len(visited) >= max_nodes:
        trace.append(f"\nReached maximum number of nodes ({max_nodes}). Terminating early.")
    
    return distances, paths, trace

def bellman_ford_with_trace(G, source, max_iterations=None):
    """
    Bellman-Ford algorithm with detailed tracing.
    
    Args:
        G (networkx.Graph): The graph to find shortest paths in
        source: Starting node for path finding
        max_iterations (int, optional): Maximum number of iterations to perform
        
    Returns:
        tuple: (distances, predecessors, trace) - Dictionary with shortest distances, predecessors, and trace log
    """
    # Initialize trace log
    trace = []
    trace.append(f"Bellman-Ford Shortest Path Trace from node {source}")
    
    # Initialize distances and predecessors
    distances = {node: float('inf') for node in G.nodes()}
    distances[source] = 0
    predecessors = {node: None for node in G.nodes()}
    
    trace.append(f"Initialize distances: {distances}")
    
    # Convert the graph to a list of edges with weights
    edges = []
    for u, v, data in G.edges(data=True):
        weight = data.get('weight', 1.0)
        # For undirected graphs, add edges in both directions
        edges.append((u, v, weight))
        edges.append((v, u, weight))  # For undirected graph
    
    trace.append(f"Extracted {len(edges)} directed edges from the graph")
    
    # Determine how many iterations to perform
    if max_iterations is None or max_iterations > len(G.nodes()) - 1:
        iterations = len(G.nodes()) - 1
    else:
        iterations = max_iterations
        trace.append(f"Limiting to {max_iterations} iterations for optimization")
    
    # Relax edges up to iterations times
    for i in range(iterations):
        trace.append(f"\nIteration {i+1}:")
        updated = False
        
        # Sample edges if there are too many
        if len(edges) > 1000:
            import random
            sample_size = min(1000, len(edges))
            sampled_edges = random.sample(edges, sample_size)
            trace.append(f"Sampling {sample_size} edges out of {len(edges)} total edges for this iteration")
        else:
            sampled_edges = edges
        
        for u, v, weight in sampled_edges:
            trace.append(f"  Consider edge ({u}, {v}) with weight {weight}")
            
            if distances[u] != float('inf') and distances[u] + weight < distances[v]:
                trace.append(f"    Relaxation: distance[{v}] = {distances[v]} -> {distances[u] + weight}")
                distances[v] = distances[u] + weight
                predecessors[v] = u
                updated = True
            else:
                trace.append(f"    No relaxation needed for edge ({u}, {v})")
        
        if not updated:
            trace.append(f"No updates in iteration {i+1}. Early termination.")
            break
    
    # Check for negative weight cycles
    trace.append("\nChecking for negative weight cycles:")
    has_negative_cycle = False
    
    for u, v, weight in edges[:min(1000, len(edges))]:  # Limit cycle check to 1000 edges
        if distances[u] != float('inf') and distances[u] + weight < distances[v]:
            trace.append(f"  Negative weight cycle detected involving edge ({u}, {v})")
            has_negative_cycle = True
            break
    
    if not has_negative_cycle:
        trace.append("No negative weight cycles detected (in checked edges)")
    
    return distances, predecessors, trace

def dfs_with_trace(G, source, max_depth=None, max_nodes=None):
    """
    Perform DFS traversal with detailed tracing of stack operations.
    
    Args:
        G (networkx.Graph): The graph to traverse
        source: Starting node for DFS
        max_depth (int, optional): Maximum depth to explore
        max_nodes (int, optional): Maximum number of nodes to visit
        
    Returns:
        tuple: (visited, parent_map, trace) - Set of visited nodes, parent map, and trace log
    """
    visited = set()
    parent_map = {source: None}
    stack = [(source, 0)]  # (node, depth)
    
    # Initialize trace log
    trace = []
    trace.append(f"DFS Trace starting from node {source}")
    trace.append(f"Initialize stack with starting node: Stack = {[s[0] for s in stack]}")
    
    step = 1
    
    while stack and (max_nodes is None or len(visited) < max_nodes):
        trace.append(f"\nStep {step}:")
        node, depth = stack.pop()
        trace.append(f"Pop node {node} at depth {depth} from stack: Stack = {[s[0] for s in stack]}")
        
        if node not in visited:
            trace.append(f"Node {node} not visited. Mark as visited.")
            visited.add(node)
            
            # If we've reached max depth, don't add more neighbors
            if max_depth is not None and depth >= max_depth:
                trace.append(f"Max depth {max_depth} reached. Not exploring neighbors.")
                continue
            
            # Add neighbors in reverse order (so they're popped in the desired order)
            neighbors = list(G.neighbors(node))
            trace.append(f"Exploring neighbors of {node}: {neighbors}")
            
            # Reverse to maintain consistent exploration order
            neighbors.reverse()
            
            for neighbor in neighbors:
                if neighbor not in visited:
                    stack.append((neighbor, depth + 1))
                    if neighbor not in parent_map:
                        parent_map[neighbor] = node
                    trace.append(f"  Node {neighbor} not visited. Add to stack at depth {depth+1}: Stack = {[s[0] for s in stack]}")
                else:
                    trace.append(f"  Node {neighbor} already visited. Skip.")
        else:
            trace.append(f"Node {node} already visited. Skip.")
        
        step += 1
    
    if max_nodes is not None and len(visited) >= max_nodes:
        trace.append(f"\nReached maximum number of nodes ({max_nodes}). Terminating early.")
    
    return visited, parent_map, trace

def save_algorithm_trace(algorithm_name, trace, output_dir="C:\\Users\\Anhar\\Desktop\\Algo Project\\output\\Algo Trace"):
    """
    Save algorithm trace to a file.
    
    Args:
        algorithm_name (str): Name of the algorithm
        trace (list): List of trace strings
        output_dir (str): Directory to save the trace
        
    Returns:
        str: Path to the saved trace file
    """
    import os
    import datetime
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get current timestamp for filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create filename
    filename = f"{algorithm_name}_trace_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)
    
    # Write trace to file
    with open(filepath, 'w') as f:
        f.write(f"{algorithm_name} Algorithm Trace\n")
        f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 50 + "\n\n")
        
        for line in trace:
            f.write(f"{line}\n")
    
    return filepath

###########################################################################################################


class GraphApp:
    def __init__(self, root):
        self.root = root
        self.root.title("GitHub Developer Network Analysis")
        self.root.geometry("800x600")
        
        # Create the main frame
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create title label
        title_label = ttk.Label(self.main_frame, text="GitHub Developer Network Analysis", font=("Times New Roman", 18, "bold"))
        title_label.pack(pady=20)
        
        # Create menu buttons
        self.create_menu_buttons()
        
        # Create a frame for displaying graphs and status messages
        self.graph_frame = ttk.Frame(self.main_frame)
        self.graph_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Initialize graph data
        self.G = None
        self.canvas = None
 
    def create_menu_buttons(self):
        """Create menu buttons arranged in 3 columns to save vertical space"""
        # Create a frame for buttons
        button_frame = ttk.Frame(self.main_frame)
        button_frame.pack(pady=10, fill=tk.X)
        
        # Button styles
        button_style = ttk.Style()
        button_style.configure("Menu.TButton", font=("Times New Roman", 12), padding=5)
        
        # Define all buttons with their text and commands
        buttons = [
            ("1. Make Graph", self.make_graph),
            ("2. Show Graph", self.show_graph),
            ("3. DFS Traversal", self.dfs_traversal),
            ("4. BFS Traversal", self.bfs_traversal),
            ("5. Statistics", self.show_statistics),
            ("6. Dijkstra's Path", self.dijkstra),
            ("7. Bellman-Ford Path", self.bellman_ford),
            ("8. Prim's MST", self.prim_mst),
            ("9. Kruskal's MST", self.kruskal_mst),
            ("10. Find Cycles", self.detect_cycles),
            ("11. Measure Performance", self.measure_performance),
            ("12. Trace Algorithms", self.visualize_algorithm_trace)
        ]
        
        # Create 3 frames for the columns
        col_frames = []
        for i in range(3):
            col = ttk.Frame(button_frame)
            col.grid(row=0, column=i, padx=5, sticky="nsew")
            button_frame.columnconfigure(i, weight=1)  # Make columns expand equally
            col_frames.append(col)
        
        # Calculate buttons per column (distribute evenly)
        num_buttons = len(buttons)
        buttons_per_col = (num_buttons + 2) // 3  # Round up to ensure all buttons fit
        
        # Create buttons and distribute among columns
        for i, (text, command) in enumerate(buttons):
            # Determine which column this button belongs to
            col_idx = i // buttons_per_col
            if col_idx >= 3:  # Ensure we don't exceed 3 columns
                col_idx = 2
            
            # Create button in the appropriate column
            btn = ttk.Button(col_frames[col_idx], text=text, 
                            command=command, style="Menu.TButton")
            btn.pack(fill=tk.X, pady=3, padx=3)
        
        # Save the button frame for later reference
        self.button_frame = button_frame  

    def make_graph(self):
        """Load data and create graph using existing functions"""
        try:
            self.status_var.set("Loading dataset...")
            self.root.update()
            
            # Load the dataset using existing function
            from src.load_data import load_dataset
            edges_df, features_dict, targets_df = load_dataset()
            
            self.status_var.set("Creating graph from edges...")
            self.root.update()
            
            # Create the graph
            self.G = create_graph_from_edges(edges_df)
            
            self.status_var.set("Adding features to graph...")
            self.root.update()
            
            # Add features and targets to the graph
            self.G = annotate_graph_with_features(self.G, features_dict)
            
            self.status_var.set("Adding targets to graph...")
            self.root.update()
            
            self.G = annotate_graph_with_targets(self.G, targets_df)
            
            messagebox.showinfo("Success", "Graph created successfully!")
            self.status_var.set(f"Graph created with {self.G.number_of_nodes()} nodes and {self.G.number_of_edges()} edges")
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to create graph: {str(e)}")
    
    def show_graph(self):
        """Show graph with specified number of nodes"""
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for number of nodes to display
            num_nodes = simpledialog.askinteger("Input", "Enter maximum number of nodes to display:",
                                            minvalue=1, maxvalue=self.G.number_of_nodes())
            
            if num_nodes is not None:
                self.status_var.set(f"Visualizing graph with max {num_nodes} nodes...")
                self.root.update()
                
                # Clear previous content in graph frame
                for widget in self.graph_frame.winfo_children():
                    widget.destroy()
                
                # Create a matplotlib figure
                plt.figure(figsize=(8, 6))
                
                # Use the existing show_graph function to display the graph
                # Call without the figure parameter since your function doesn't accept it
                show_graph(self.G, max_nodes=num_nodes)
                
                # Get the current figure
                fig = plt.gcf()
                
                # Embed the figure in the tkinter window
                canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
                canvas.draw()
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
                self.canvas = canvas
                
                self.status_var.set(f"Showing graph with max {num_nodes} nodes")
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to show graph: {str(e)}")
        
    def dfs_traversal(self):
        """Perform DFS traversal with user-specified node and depth limits"""
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for maximum number of nodes to visit
            max_nodes = simpledialog.askinteger(
                "DFS Node Limit",
                "Enter maximum number of nodes to visit (0 for unlimited):",
                parent=self.root,
                minvalue=0
            )
            
            if max_nodes is None:  # User cancelled
                return
            
            # Ask user for maximum depth
            max_depth = simpledialog.askinteger(
                "DFS Depth Limit", 
                "Enter maximum depth to explore (0 for unlimited):",
                parent=self.root,
                minvalue=0
            )
            
            if max_depth is None:  # User cancelled
                return
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            self.status_var.set("Performing DFS traversal...")
            self.root.update()
            
            # Pick a starting node
            start_node = list(self.G.nodes)[0]
            
            # Run DFS with limits
            visited_nodes, parent_map = depth_first_search(
                self.G, 
                start_node, 
                max_depth=max_depth if max_depth > 0 else None,
                max_nodes=max_nodes if max_nodes > 0 else None
            )
            
            # Create a matplotlib figure
            plt.figure(figsize=(8, 6))
            
            # Draw the DFS tree
            draw_dfs_tree(self.G, parent_map, start_node)
            
            # Get the current figure
            fig = plt.gcf()
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            status_msg = f"DFS traversal visited {len(visited_nodes)} nodes"
            if max_nodes > 0:
                status_msg += f" (limited to {max_nodes})"
            if max_depth > 0:
                status_msg += f" with max depth {max_depth}"
            status_msg += f" starting from node {start_node}"
            self.status_var.set(status_msg)
            
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to perform DFS traversal: {str(e)}")
    
    def bfs_traversal(self):
        """Perform BFS traversal using existing function"""
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for maximum number of nodes to visit
            max_nodes = simpledialog.askinteger(
                "BFS Node Limit",
                "Enter maximum number of nodes to visit (0 for unlimited):",
                parent=self.root,
                minvalue=0
            )
            
            if max_nodes is None:  # User cancelled
                return
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            self.status_var.set("Performing BFS traversal...")
            self.root.update()
            
            # Pick a starting node
            start_node = list(self.G.nodes)[0]
            
            # Run BFS (without max_nodes parameter)
            visited_nodes, parent_map = breadth_first_search(self.G, start_node, max_depth=3)
            
            # Apply node limit after the fact if needed
            if max_nodes > 0:
                # Convert visited_nodes to list if it's a set
                limited_nodes = list(visited_nodes)[:max_nodes]
                # Filter parent_map to only include limited nodes
                limited_parent_map = {k: parent_map[k] for k in limited_nodes if k in parent_map}
                visited_nodes = set(limited_nodes)
                parent_map = limited_parent_map
            
            # Create a matplotlib figure
            plt.figure(figsize=(8, 6))
            
            # Draw the BFS tree
            draw_bfs_tree(self.G, parent_map, start_node)
            
            # Get the current figure
            fig = plt.gcf()
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            status_msg = f"BFS traversal visited {len(visited_nodes)} nodes"
            if max_nodes > 0:
                status_msg += f" (limited to first {max_nodes})"
            status_msg += f" starting from node {start_node}"
            self.status_var.set(status_msg)
            
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to perform BFS traversal: {str(e)}")
 
    def dijkstra(self):
        """
        Run Dijkstra's algorithm to find shortest path between two nodes
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for source node
            source_node = simpledialog.askstring(
                "Source Node", 
                "Enter source node ID (leave blank to use a random node):",
                parent=self.root
            )
            
            # If no input, use a random node
            if not source_node:
                import random
                source_node = random.choice(list(self.G.nodes()))
            else:
                # Convert to appropriate type
                try:
                    source_node = int(source_node)
                except ValueError:
                    pass  # Keep as string if not convertible to int
                
                # Check if node exists in graph
                if source_node not in self.G.nodes():
                    messagebox.showerror("Error", f"Node {source_node} not found in graph!")
                    return
            
            # Ask user for target node
            target_node = simpledialog.askstring(
                "Target Node", 
                "Enter target node ID (leave blank to use a random node):",
                parent=self.root
            )
            
            # If no input, use a random node
            if not target_node:
                import random
                # Make sure target is different from source and they are connected
                target_candidates = list(self.G.nodes())
                if source_node in target_candidates:
                    target_candidates.remove(source_node)
                target_node = random.choice(target_candidates)
            else:
                # Convert to appropriate type
                try:
                    target_node = int(target_node)
                except ValueError:
                    pass  # Keep as string if not convertible to int
                
                # Check if node exists in graph
                if target_node not in self.G.nodes():
                    messagebox.showerror("Error", f"Node {target_node} not found in graph!")
                    return
            
            # Ask for maximum nodes to explore
            max_nodes = simpledialog.askinteger(
                "Exploration Limit",
                "Enter maximum nodes to explore (0 for unlimited):",
                parent=self.root,
                minvalue=0,
                initialvalue=1000
            )
            
            if max_nodes is None:  # User cancelled
                return
            
            # Convert 0 to None for unlimited exploration
            if max_nodes == 0:
                max_nodes = None
            
            # Update status
            self.status_var.set(f"Finding shortest path from {source_node} to {target_node}...")
            self.root.update()
            
            # Run Dijkstra's algorithm
            distances, paths = dijkstra_shortest_path(
                self.G, source_node, target=target_node, max_nodes=max_nodes
            )
            
            # Check if path was found
            if target_node not in paths:
                messagebox.showinfo(
                    "No Path Found", 
                    f"No path found from {source_node} to {target_node} within {max_nodes} nodes!"
                )
                self.status_var.set("Ready")
                return
            
            # Get the shortest path
            shortest_path = paths[target_node]
            path_length = distances[target_node]
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            # Draw the shortest path and get the figure object
            fig = draw_shortest_path(self.G, shortest_path, source_node, target_node)
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Display path information in a text widget
            text_frame = ttk.Frame(self.graph_frame)
            text_frame.pack(fill=tk.X, expand=False, pady=10)
            
            path_info = ttk.Label(text_frame, 
                                text=f"Shortest path from {source_node} to {target_node}\n"
                                    f"Path length: {path_length}\n"
                                    f"Path: {' -> '.join(str(node) for node in shortest_path)}",
                                wraplength=700)
            path_info.pack(fill=tk.X, expand=True)
            
            # Update status
            status_msg = f"Shortest path: {source_node} to {target_node}, length: {path_length}, nodes: {len(shortest_path)}"
            self.status_var.set(status_msg)
            
            # Save path information to file
            self.save_path_info(source_node, target_node, max_nodes, shortest_path)
            
        except Exception as e:
            self.status_var.set("Error finding shortest path")
            messagebox.showerror("Error", f"Failed to find shortest path: {str(e)}")
            # Print the full traceback for debugging
            import traceback
            traceback.print_exc()

    def save_path_info(self, source, target, max_nodes, path):
        """
        Save the path information to a file
        
        Args:
            source: Source node
            target: Target node
            max_nodes: Maximum nodes to expand
            path: The path found by Dijkstra's algorithm
        """
        try:
            # Create output directory if it doesn't exist
            output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Dijsktra"
            os.makedirs(output_dir, exist_ok=True)
            
            # Create the filename with timestamp to avoid overwriting
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(output_dir, f"path_{timestamp}.txt")
            
            # Write the information to file
            with open(filename, 'w', encoding='utf-8') as f:  # Added encoding='utf-8'
                f.write("Dijkstra's Shortest Path Results\n")
                f.write("=" * 30 + "\n")
                f.write(f"Generated at: {datetime.datetime.now()}\n\n")
                f.write(f"Source Node: {source}\n")
                f.write(f"Target Node: {target}\n")
                f.write(f"Max Nodes to Expand: {max_nodes if max_nodes is not None else 'Unlimited'}\n")
                f.write(f"Path Length: {len(path) - 1}\n\n")
                f.write("Path:\n")
                # Replace the Unicode arrow with a standard ASCII representation
                f.write(" -> ".join(str(node) for node in path))  # Changed "→" to "->"
            
            messagebox.showinfo("Success", f"Path information saved to:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save path information: {str(e)}")

    def bellman_ford(self):
        """
        Run Bellman-Ford algorithm to find shortest path between two nodes
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for source node
            source_node = simpledialog.askstring(
                "Source Node", 
                "Enter source node ID (leave blank to use a random node):",
                parent=self.root
            )
            
            # If no input, use a random node
            if not source_node:
                import random
                source_node = random.choice(list(self.G.nodes()))
            else:
                # Convert to appropriate type
                try:
                    source_node = int(source_node)
                except ValueError:
                    pass  # Keep as string if not convertible to int
                
                # Check if node exists in graph
                if source_node not in self.G.nodes():
                    messagebox.showerror("Error", f"Node {source_node} not found in graph!")
                    return
            
            # Ask user for target node
            target_node = simpledialog.askstring(
                "Target Node", 
                "Enter target node ID (leave blank to use a random node):",
                parent=self.root
            )
            
            # If no input, use a random node
            if not target_node:
                import random
                # Make sure target is different from source and they are connected
                target_candidates = list(self.G.nodes())
                if source_node in target_candidates:
                    target_candidates.remove(source_node)
                target_node = random.choice(target_candidates)
            else:
                # Convert to appropriate type
                try:
                    target_node = int(target_node)
                except ValueError:
                    pass  # Keep as string if not convertible to int
                
                # Check if node exists in graph
                if target_node not in self.G.nodes():
                    messagebox.showerror("Error", f"Node {target_node} not found in graph!")
                    return
            
            # Ask for maximum iterations
            max_iterations = simpledialog.askinteger(
                "Iteration Limit",
                "Enter maximum number of iterations (0 for default V-1):",
                parent=self.root,
                minvalue=0,
                initialvalue=0
            )
            
            if max_iterations is None:  # User cancelled
                return
            
            # Convert 0 to None for default V-1 iterations
            if max_iterations == 0:
                max_iterations = None
            
            # Update status
            self.status_var.set(f"Finding shortest path from {source_node} to {target_node} using Bellman-Ford...")
            self.root.update()
            
            # Run Bellman-Ford algorithm
        
            distances, paths, negative_cycle = bellman_ford_shortest_path(
                self.G, source_node, target=target_node, max_iterations=max_iterations
            )
            
            # Check if path was found
            if target_node not in paths:
                messagebox.showinfo(
                    "No Path Found", 
                    f"No path found from {source_node} to {target_node}!"
                )
                self.status_var.set("Ready")
                return
            
            # Get the shortest path
            shortest_path = paths[target_node]
            path_length = distances[target_node]
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            # Draw the shortest path and get the figure object
            fig = draw_bellman_ford_path(self.G, shortest_path, source_node, target_node)
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Display path information in a text widget
            text_frame = ttk.Frame(self.graph_frame)
            text_frame.pack(fill=tk.X, expand=False, pady=10)
            
            # Create message based on results
            path_message = f"Shortest path from {source_node} to {target_node}\n"
            path_message += f"Path length: {path_length}\n"
            
            if negative_cycle:
                path_message += "WARNING: Negative cycle detected in graph! Results may not be optimal.\n"
            
            path_message += f"Path: {' -> '.join(str(node) for node in shortest_path)}"
            
            path_info = ttk.Label(text_frame, text=path_message, wraplength=700)
            path_info.pack(fill=tk.X, expand=True)
            
            # Update status
            status_msg = f"Bellman-Ford: {source_node} to {target_node}, length: {path_length}, nodes: {len(shortest_path)}"
            if negative_cycle:
                status_msg += " (Negative cycle detected)"
            self.status_var.set(status_msg)
            
            # Save path information to file
            filepath = save_bellman_ford_path_info(source_node, target_node, max_iterations, shortest_path, negative_cycle)
            
            # Show save location
            if not filepath.startswith("Error"):
                messagebox.showinfo("Success", f"Path information saved to:\n{filepath}")
            
        except Exception as e:
            self.status_var.set("Error finding shortest path")
            messagebox.showerror("Error", f"Failed to find shortest path: {str(e)}")
            # Print the full traceback for debugging
            import traceback
            traceback.print_exc()

   
        """
        Run Prim's algorithm to find MST and display/save the results.
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            self.status_var.set("Running Prim's algorithm...")
            self.root.update()
            
            # Ensure graph is undirected
            if self.G.is_directed():
                undirected_G = self.G.to_undirected()
            else:
                undirected_G = self.G
            
            # Run Prim's algorithm
            mst, total_weight, edges_in_mst = prim_algorithm(undirected_G)
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            # Draw the MST
            plt.figure(figsize=(8, 6))
            draw_mst(undirected_G, mst, title=f"Minimum Spanning Tree (Weight: {total_weight:.2f})")
            
            # Get the current figure
            fig = plt.gcf()
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Save results
            output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Prims"
            fig_path, json_path, txt_path = save_mst_info(undirected_G, mst, total_weight, edges_in_mst, output_dir)
            
            # Update status
            self.status_var.set(f"MST found: {len(mst.edges())} edges, total weight: {total_weight:.2f}")
            
            # Show success message
            messagebox.showinfo("Success", 
                            f"MST with {len(mst.edges())} edges and total weight {total_weight:.2f} created.\n\n"
                            f"Results saved to:\n{output_dir}")
            
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to run Prim's algorithm: {str(e)}")

    def prim_mst(self):
        """
        Run Prim's algorithm to find MST and display/save the results.
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            self.status_var.set("Running Prim's algorithm...")
            self.root.update()
            
            # Ask user for max nodes to consider (for large graphs)
            if self.G.number_of_nodes() > 500:
                max_nodes = simpledialog.askinteger(
                    "Node Limit", 
                    "The graph is large. Enter maximum number of nodes to process (recommended: 500):",
                    parent=self.root,
                    minvalue=10,
                    maxvalue=self.G.number_of_nodes(),
                    initialvalue=min(500, self.G.number_of_nodes())
                )
                
                if max_nodes is None:  # User cancelled
                    self.status_var.set("Ready")
                    return
                    
                # Create a smaller subgraph for processing
                nodes_to_use = list(self.G.nodes())[:max_nodes]
                subgraph = self.G.subgraph(nodes_to_use).copy()
                
                if subgraph.is_directed():
                    undirected_G = subgraph.to_undirected()
                else:
                    undirected_G = subgraph
                    
                self.status_var.set(f"Running Prim's algorithm on {max_nodes} nodes...")
            else:
                # Ensure graph is undirected
                if self.G.is_directed():
                    undirected_G = self.G.to_undirected()
                else:
                    undirected_G = self.G
            
            # Run Prim's algorithm
            mst, total_weight, edges_in_mst = prim_algorithm(undirected_G)
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            self.status_var.set("Creating visualization...")
            self.root.update()
            
            # Draw the MST with limited nodes for visualization
            plt.figure(figsize=(8, 6))
            
            # Limit visualization to first 100 nodes if graph is too large
            if len(mst) > 100:
                vis_nodes = list(mst.nodes())[:100]
                vis_mst = mst.subgraph(vis_nodes)
                vis_orig = undirected_G.subgraph(vis_nodes)
                draw_mst(vis_orig, vis_mst, title=f"MST Preview (First 100 nodes, Total Weight: {total_weight:.2f})")
            else:
                draw_mst(undirected_G, mst, title=f"Minimum Spanning Tree (Weight: {total_weight:.2f})")
            
            # Get the current figure
            fig = plt.gcf()
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Ask if user wants to save results (optional for large graphs)
            if len(mst) > 1000:
                save_result = messagebox.askyesno("Save Results?", 
                                            f"The MST is large ({len(mst.nodes())} nodes). Save results to disk?")
            else:
                save_result = True
                
            if save_result:
                self.status_var.set("Saving results...")
                self.root.update()
                
                # Save results
                output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Prims"
                fig_path, json_path, txt_path = save_mst_info(undirected_G, mst, total_weight, edges_in_mst, output_dir)
                
                # Update status
                self.status_var.set(f"MST found: {len(mst.edges())} edges, total weight: {total_weight:.2f}")
                
                # Show success message
                messagebox.showinfo("Success", 
                                f"MST with {len(mst.edges())} edges and total weight {total_weight:.2f} created.\n\n"
                                f"Results saved to:\n{output_dir}")
            else:
                self.status_var.set(f"MST found: {len(mst.edges())} edges, total weight: {total_weight:.2f} (not saved)")
                
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to run Prim's algorithm: {str(e)}")

    def kruskal_mst(self):
        """
        Run Kruskal's algorithm to find MST and display/save the results.
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            self.status_var.set("Running Kruskal's algorithm...")
            self.root.update()
            
            # Ask user for max nodes to consider (for large graphs)
            if self.G.number_of_nodes() > 500:
                max_nodes = simpledialog.askinteger(
                    "Node Limit", 
                    "The graph is large. Enter maximum number of nodes to process (recommended: 500):",
                    parent=self.root,
                    minvalue=10,
                    maxvalue=self.G.number_of_nodes(),
                    initialvalue=min(500, self.G.number_of_nodes())
                )
                
                if max_nodes is None:  # User cancelled
                    self.status_var.set("Ready")
                    return
                    
                # Create a smaller subgraph for processing
                nodes_to_use = list(self.G.nodes())[:max_nodes]
                subgraph = self.G.subgraph(nodes_to_use).copy()
                
                if subgraph.is_directed():
                    undirected_G = subgraph.to_undirected()
                else:
                    undirected_G = subgraph
                    
                self.status_var.set(f"Running Kruskal's algorithm on {max_nodes} nodes...")
            else:
                # Ensure graph is undirected
                if self.G.is_directed():
                    undirected_G = self.G.to_undirected()
                else:
                    undirected_G = self.G
            
            # Run Kruskal's algorithm
            mst, total_weight, edges_in_mst = kruskal_algorithm(undirected_G)
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            self.status_var.set("Creating visualization...")
            self.root.update()
            
            # Draw the MST with limited nodes for visualization
            plt.figure(figsize=(8, 6))
            
            # Limit visualization to first 100 nodes if graph is too large
            if len(mst) > 100:
                vis_nodes = list(mst.nodes())[:100]
                vis_mst = mst.subgraph(vis_nodes)
                vis_orig = undirected_G.subgraph(vis_nodes)
                draw_mst(vis_orig, vis_mst, title=f"MST Preview (First 100 nodes, Total Weight: {total_weight:.2f})")
            else:
                draw_mst(undirected_G, mst, title=f"Minimum Spanning Tree (Weight: {total_weight:.2f})")
            
            # Get the current figure
            fig = plt.gcf()
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Ask if user wants to save results (optional for large graphs)
            if len(mst) > 1000:
                save_result = messagebox.askyesno("Save Results?", 
                                            f"The MST is large ({len(mst.nodes())} nodes). Save results to disk?")
            else:
                save_result = True
                
            if save_result:
                self.status_var.set("Saving results...")
                self.root.update()
                
                # Save results
                output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Kruskal"
                fig_path, json_path, txt_path = save_mst_info(undirected_G, mst, total_weight, edges_in_mst, output_dir)
                
                # Update status
                self.status_var.set(f"MST found: {len(mst.edges())} edges, total weight: {total_weight:.2f}")
                
                # Show success message
                messagebox.showinfo("Success", 
                                f"MST with {len(mst.edges())} edges and total weight {total_weight:.2f} created.\n\n"
                                f"Results saved to:\n{output_dir}")
            else:
                self.status_var.set(f"MST found: {len(mst.edges())} edges, total weight: {total_weight:.2f} (not saved)")
                
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to run Kruskal's algorithm: {str(e)}")

    def detect_cycles(self):
        """
        Run optimized cycle detection algorithm to find cycles and display/save the results.
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            self.status_var.set("Running optimized cycle detection algorithm...")
            self.root.update()
            
            # Ask user for max cycles to find and display
            max_cycles_to_find = simpledialog.askinteger(
                "Input", 
                "Enter maximum number of cycles to find (higher values may be slower):",
                parent=self.root,
                minvalue=1,
                maxvalue=5000,
                initialvalue=100
            )
            
            max_cycles_to_display = simpledialog.askinteger(
                "Input", 
                "Enter maximum number of cycles to display:",
                parent=self.root,
                minvalue=1,
                maxvalue=20,
                initialvalue=5
            )
            
            if max_cycles_to_find is None or max_cycles_to_display is None:  # User cancelled
                self.status_var.set("Ready")
                return
            
            # For large graphs, show a warning
            if self.G.number_of_nodes() > 1000:
                proceed = messagebox.askyesno(
                    "Large Graph Warning", 
                    f"The graph has {self.G.number_of_nodes()} nodes, which may be slow to process. "
                    f"Continue with a sample of the graph?"
                )
                if not proceed:
                    self.status_var.set("Ready")
                    return
            
            self.status_var.set(f"Finding up to {max_cycles_to_find} cycles...")
            self.root.update()
            
            # Run optimized cycle detection
            cycles = find_all_cycles(self.G, max_cycles=max_cycles_to_find)
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
            
            self.status_var.set("Creating visualization...")
            self.root.update()
            
            # Draw cycles with limited nodes for visualization
            plt.figure(figsize=(8, 6))
            
            # If we have too many cycles, limit what we show
            if len(cycles) > max_cycles_to_find:
                display_msg = f"Found {max_cycles_to_find}+ cycles. Displaying {max_cycles_to_display}."
            else:
                display_msg = f"Found {len(cycles)} cycles in the graph."
            
            # For visualization of large graphs, create a subgraph showing only the cycles
            if self.G.number_of_nodes() > 200:
                # Create a subgraph containing only the nodes in the displayed cycles
                nodes_in_cycles = set()
                for cycle in cycles[:max_cycles_to_display]:
                    nodes_in_cycles.update(cycle)
                
                # Add a few neighbors of each cycle node to provide context
                context_nodes = set()
                for node in nodes_in_cycles:
                    neighbors = list(self.G.neighbors(node))
                    # Add up to 2 neighbors for each node
                    for neighbor in neighbors[:2]:
                        context_nodes.add(neighbor)
                
                all_nodes = nodes_in_cycles.union(context_nodes)
                viz_graph = self.G.subgraph(all_nodes).copy()
                
                # Draw the reduced graph
                fig = draw_cycles(viz_graph, cycles[:max_cycles_to_display], max_cycles=max_cycles_to_display, 
                            title=f"Cycle Detection ({display_msg}) - Showing Relevant Subgraph")
            else:
                # Draw the full graph
                fig = draw_cycles(self.G, cycles, max_cycles=max_cycles_to_display, 
                            title=f"Cycle Detection ({display_msg})")
            
            # Embed the figure in the tkinter window
            canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self.canvas = canvas
            
            # Add a text frame to display cycle information
            text_frame = ttk.Frame(self.graph_frame)
            text_frame.pack(fill=tk.X, expand=False, pady=10)
            
            # Use scrolled text widget for cycle information
            import tkinter.scrolledtext as scrolledtext
            text_area = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, height=6)
            
            if not cycles:
                text_area.insert(tk.END, "No cycles found in the graph.")
            else:
                header = f"Found {len(cycles)} cycles. Displaying {min(max_cycles_to_display, len(cycles))}:\n\n"
                text_area.insert(tk.END, header)
                
                for i, cycle in enumerate(cycles[:max_cycles_to_display], 1):
                    cycle_str = " -> ".join(str(node) for node in cycle) + " -> " + str(cycle[0])
                    text_area.insert(tk.END, f"Cycle {i} (length {len(cycle)}): {cycle_str}\n")
            
            text_area.configure(state='disabled')  # Make read-only
            text_area.pack(fill=tk.X, expand=True)
            
            # Ask if user wants to save results (optional for large graphs)
            if len(cycles) > 100:
                save_result = messagebox.askyesno("Save Results?", 
                                            f"Found {len(cycles)} cycles. Save results to disk?")
            else:
                save_result = True
                
            if save_result:
                self.status_var.set("Saving results...")
                self.root.update()
                
                # Save results
                output_dir = r"C:\Users\Anhar\Desktop\Algo Project\output\Cycles"
                fig_path, json_path, txt_path = save_cycles_info(self.G, cycles, output_dir)
                
                # Update status
                self.status_var.set(f"Found {len(cycles)} cycles in the graph")
                
                # Show success message
                messagebox.showinfo("Success", 
                                f"Found {len(cycles)} cycles in the graph.\n\n"
                                f"Results saved to:\n{output_dir}")
            else:
                self.status_var.set(f"Found {len(cycles)} cycles in the graph (not saved)")
                
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to run cycle detection: {str(e)}")
            # Print the full traceback for debugging
            import traceback
            traceback.print_exc()

    def measure_performance(self):
        """Measure and display execution times for all algorithms"""
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Ask user for sample size
            sample_size = simpledialog.askinteger(
                "Sample Size",
                "Enter maximum number of nodes to include in performance test (recommended: 100-500):",
                parent=self.root,
                minvalue=10,
                maxvalue=self.G.number_of_nodes(),
                initialvalue=min(200, self.G.number_of_nodes())
            )
            
            if sample_size is None:  # User cancelled
                return
                
            self.status_var.set(f"Measuring algorithm performance on {sample_size} nodes...")
            self.root.update()
            
            # Measure execution times
            execution_times = measure_all_algorithms(self.G, sample_size=sample_size)
            
            # Display results in a new window
            result_window = tk.Toplevel(self.root)
            result_window.title("Algorithm Performance Results")
            result_window.geometry("500x400")
            
            # Create a frame for the results
            result_frame = ttk.Frame(result_window, padding="10")
            result_frame.pack(fill=tk.BOTH, expand=True)
            
            # Add a title
            title_label = ttk.Label(result_frame, 
                                    text="Algorithm Execution Times", 
                                    font=("Times New Roman", 16, "bold"))
            title_label.pack(pady=10)
            
            # Create a text widget to display the results
            result_text = tk.Text(result_frame, wrap=tk.WORD, height=15, width=50)
            result_text.pack(fill=tk.BOTH, expand=True, pady=5)
            
            # Add a scrollbar
            scrollbar = ttk.Scrollbar(result_text, orient="vertical", command=result_text.yview)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            result_text.configure(yscrollcommand=scrollbar.set)
            
            # Insert results in table format
            result_text.insert(tk.END, f"{'Algorithm':<20} {'Time (ms)':<15} {'Time (s)':<10}\n")
            result_text.insert(tk.END, "-" * 45 + "\n")
            
            for algo_name, time_ms in execution_times.items():
                if time_ms == -1:
                    result_text.insert(tk.END, f"{algo_name:<20} {'Failed':<15} {'N/A':<10}\n")
                else:
                    time_s = time_ms / 1000
                    result_text.insert(tk.END, f"{algo_name:<20} {time_ms:<15.2f} {time_s:<10.4f}\n")
            
            # Make text widget read-only
            result_text.configure(state="disabled")
            
            # Add information about where files were saved
            save_path = "C:\\Users\\Anhar\\Desktop\\Algo Project\\output\\Ex Times"
            path_label = ttk.Label(result_frame, 
                                text=f"Results saved to:\n{save_path}", 
                                font=("Times New Roman", 10), 
                                foreground="blue")
            path_label.pack(pady=10)
            
            self.status_var.set("Performance measurement completed")
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to measure performance: {str(e)}")

    def visualize_algorithm_trace(self):
        """Display and save algorithm traces"""
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
        
        try:
            # Create a dialog to select which algorithm to trace
            algorithms = [
                "Breadth-First Search (BFS)",
                "Depth-First Search (DFS)",
                "Dijkstra's Shortest Path",
                "Bellman-Ford Shortest Path",
                "Prim's Minimum Spanning Tree",
                "Kruskal's Minimum Spanning Tree"
            ]
            
            # Create a simple dialog to select an algorithm
            algorithm_dialog = tk.Toplevel(self.root)
            algorithm_dialog.title("Select Algorithm to Trace")
            algorithm_dialog.geometry("400x350")
            algorithm_dialog.transient(self.root)
            algorithm_dialog.grab_set()
            
            tk.Label(algorithm_dialog, text="Select an algorithm to trace:", font=("Times New Roman", 12)).pack(pady=10)
            
            # Variable to store the selected algorithm
            selected_algorithm = tk.StringVar()
            
            # Create radio buttons for each algorithm
            for algo in algorithms:
                tk.Radiobutton(algorithm_dialog, text=algo, variable=selected_algorithm, value=algo).pack(anchor=tk.W, padx=20, pady=5)
            
            # Set default selection
            selected_algorithm.set(algorithms[0])
            
            # Add node limit input
            tk.Label(algorithm_dialog, text="Maximum nodes to trace (for optimization):", font=("Times New Roman", 10)).pack(anchor=tk.W, padx=20, pady=(10,0))
            node_limit_var = tk.StringVar(value="50")  # Default to 50 nodes
            node_limit_entry = tk.Entry(algorithm_dialog, textvariable=node_limit_var, width=10)
            node_limit_entry.pack(anchor=tk.W, padx=20, pady=(0,10))
            
            # Button to confirm selection
            def on_select():
                algorithm_dialog.selected_algo = selected_algorithm.get()
                try:
                    algorithm_dialog.node_limit = int(node_limit_var.get())
                    if algorithm_dialog.node_limit <= 0:
                        raise ValueError("Node limit must be positive")
                except ValueError:
                    messagebox.showerror("Error", "Please enter a valid positive number for node limit")
                    return
                algorithm_dialog.destroy()
            
            tk.Button(algorithm_dialog, text="Generate Trace", command=on_select).pack(pady=15)
            
            # Wait for the dialog to close
            self.root.wait_window(algorithm_dialog)
            
            # Check if an algorithm was selected
            if not hasattr(algorithm_dialog, "selected_algo"):
                return
            
            algorithm_name = algorithm_dialog.selected_algo
            node_limit = algorithm_dialog.node_limit
            
            # Clear previous content in graph frame
            for widget in self.graph_frame.winfo_children():
                widget.destroy()
                
            # Create a subgraph if the graph is too large
            if len(self.G) > node_limit:
                self.status_var.set(f"Creating sample subgraph with {node_limit} nodes...")
                self.root.update()
                
                # Sample nodes
                import random
                import networkx as nx
                
                # Select a start node from the graph
                start_node = list(self.G.nodes())[0]
                
                # Create a connected sample around the start node using BFS
                sampled_nodes = set([start_node])
                frontier = list(self.G.neighbors(start_node))
                random.shuffle(frontier)  # Randomize neighbors for variety
                
                while len(sampled_nodes) < node_limit and frontier:
                    next_node = frontier.pop(0)
                    if next_node not in sampled_nodes:
                        sampled_nodes.add(next_node)
                        more_neighbors = [n for n in self.G.neighbors(next_node) 
                                        if n not in sampled_nodes and n not in frontier]
                        random.shuffle(more_neighbors)
                        frontier.extend(more_neighbors)
                
                # Create the subgraph
                sample_G = self.G.subgraph(sampled_nodes).copy()
                messagebox.showinfo("Subgraph Created", 
                                f"Created a sample subgraph with {len(sample_G)} nodes and {sample_G.number_of_edges()} edges for tracing.")
            else:
                sample_G = self.G
                
            # Select a start node (use the first node in the sample graph)
            start_node = list(sample_G.nodes())[0]
            
            # Generate trace based on selected algorithm
            self.status_var.set(f"Generating trace for {algorithm_name} with max {node_limit} nodes...")
            self.root.update()
            
            if algorithm_name == "Breadth-First Search (BFS)":
                _, _, trace = bfs_with_trace(sample_G, start_node, max_nodes=node_limit)
                algo_short_name = "BFS"
            elif algorithm_name == "Depth-First Search (DFS)":
                _, _, trace = dfs_with_trace(sample_G, start_node, max_nodes=node_limit)
                algo_short_name = "DFS"
            elif algorithm_name == "Dijkstra's Shortest Path":
                # Get a valid end node
                end_node = None
                for node in sample_G.nodes():
                    if node != start_node:
                        end_node = node
                        break
                _, _, trace = dijkstra_with_trace(sample_G, start_node, end_node, max_nodes=node_limit)
                algo_short_name = "Dijkstra"
            elif algorithm_name == "Bellman-Ford Shortest Path":
                # Limit iterations to optimize performance
                max_iterations = min(node_limit, 10)  # Use smaller of node_limit or 10
                _, _, trace = bellman_ford_with_trace(sample_G, start_node, max_iterations=max_iterations)
                algo_short_name = "Bellman-Ford"
            elif algorithm_name == "Prim's Minimum Spanning Tree":
                _, trace = prim_mst_with_trace(sample_G)
                algo_short_name = "Prim"
            elif algorithm_name == "Kruskal's Minimum Spanning Tree":
                _, trace = kruskal_mst_with_trace(sample_G)
                algo_short_name = "Kruskal"
            else:
                messagebox.showerror("Error", "Invalid algorithm selected")
                return
            
            # Save the trace to file
            trace_file = save_algorithm_trace(algo_short_name, trace)
            
            # Create a text widget to display the trace
            text_widget = tk.Text(self.graph_frame, wrap=tk.WORD, width=80, height=20)
            text_widget.pack(fill=tk.BOTH, expand=True)
            
            # Add a scrollbar
            scrollbar = tk.Scrollbar(text_widget)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            text_widget.config(yscrollcommand=scrollbar.set)
            scrollbar.config(command=text_widget.yview)
            
            # Insert trace content
            text_widget.insert(tk.END, f"Trace for {algorithm_name}:\n\n")
            for line in trace:
                text_widget.insert(tk.END, f"{line}\n")
            
            # Make the text widget read-only
            text_widget.config(state=tk.DISABLED)
            
            self.status_var.set(f"Trace generated and saved to {trace_file}")
            messagebox.showinfo("Success", f"Algorithm trace saved to:\n{trace_file}")
            
        except Exception as e:
            self.status_var.set("Ready")
            messagebox.showerror("Error", f"Failed to generate algorithm trace: {str(e)}")
            """Display and save algorithm traces"""
            if self.G is None:
                messagebox.showwarning("Warning", "Please create a graph first!")
                return
            
            try:
                # Create a dialog to select which algorithm to trace
                algorithms = [
                    "Breadth-First Search (BFS)",
                    "Depth-First Search (DFS)",
                    "Dijkstra's Shortest Path",
                    "Bellman-Ford Shortest Path",
                    "Prim's Minimum Spanning Tree",
                    "Kruskal's Minimum Spanning Tree"
                ]
                
                # Create a simple dialog to select an algorithm
                algorithm_dialog = tk.Toplevel(self.root)
                algorithm_dialog.title("Select Algorithm to Trace")
                algorithm_dialog.geometry("400x300")
                algorithm_dialog.transient(self.root)
                algorithm_dialog.grab_set()
                
                tk.Label(algorithm_dialog, text="Select an algorithm to trace:", font=("Times New Roman", 12)).pack(pady=10)
                
                # Variable to store the selected algorithm
                selected_algorithm = tk.StringVar()
                
                # Create radio buttons for each algorithm
                for algo in algorithms:
                    tk.Radiobutton(algorithm_dialog, text=algo, variable=selected_algorithm, value=algo).pack(anchor=tk.W, padx=20, pady=5)
                
                # Set default selection
                selected_algorithm.set(algorithms[0])
                
                # Button to confirm selection
                def on_select():
                    algorithm_dialog.selected_algo = selected_algorithm.get()
                    algorithm_dialog.destroy()
                
                tk.Button(algorithm_dialog, text="Generate Trace", command=on_select).pack(pady=15)
                
                # Wait for the dialog to close
                self.root.wait_window(algorithm_dialog)
                
                # Check if an algorithm was selected
                if not hasattr(algorithm_dialog, "selected_algo"):
                    return
                
                algorithm_name = algorithm_dialog.selected_algo
                
                # Clear previous content in graph frame
                for widget in self.graph_frame.winfo_children():
                    widget.destroy()
                    
                # Select a start node (use the first node in the graph)
                start_node = list(self.G.nodes())[0]
                
                # Generate trace based on selected algorithm
                self.status_var.set(f"Generating trace for {algorithm_name}...")
                self.root.update()
                
                if algorithm_name == "Breadth-First Search (BFS)":
                    _, _, trace = bfs_with_trace(self.G, start_node)
                    algo_short_name = "BFS"
                elif algorithm_name == "Depth-First Search (DFS)":
                    _, _, trace = dfs_with_trace(self.G, start_node)
                    algo_short_name = "DFS"
                elif algorithm_name == "Dijkstra's Shortest Path":
                    # Get a valid end node
                    end_node = None
                    for node in self.G.nodes():
                        if node != start_node:
                            end_node = node
                            break
                    _, _, trace = dijkstra_with_trace(self.G, start_node, end_node)
                    algo_short_name = "Dijkstra"
                elif algorithm_name == "Bellman-Ford Shortest Path":
                    _, _, trace = bellman_ford_with_trace(self.G, start_node)
                    algo_short_name = "Bellman-Ford"
                elif algorithm_name == "Prim's Minimum Spanning Tree":
                    _, trace = prim_mst_with_trace(self.G)
                    algo_short_name = "Prim"
                elif algorithm_name == "Kruskal's Minimum Spanning Tree":
                    _, trace = kruskal_mst_with_trace(self.G)
                    algo_short_name = "Kruskal"
                else:
                    messagebox.showerror("Error", "Invalid algorithm selected")
                    return
                
                # Save the trace to file
                trace_file = save_algorithm_trace(algo_short_name, trace)
                
                # Create a text widget to display the trace
                text_widget = tk.Text(self.graph_frame, wrap=tk.WORD, width=80, height=20)
                text_widget.pack(fill=tk.BOTH, expand=True)
                
                # Add a scrollbar
                scrollbar = tk.Scrollbar(text_widget)
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
                text_widget.config(yscrollcommand=scrollbar.set)
                scrollbar.config(command=text_widget.yview)
                
                # Insert trace content
                text_widget.insert(tk.END, f"Trace for {algorithm_name}:\n\n")
                for line in trace:
                    text_widget.insert(tk.END, f"{line}\n")
                
                # Make the text widget read-only
                text_widget.config(state=tk.DISABLED)
                
                self.status_var.set(f"Trace generated and saved to {trace_file}")
                messagebox.showinfo("Success", f"Algorithm trace saved to:\n{trace_file}")
                
            except Exception as e:
                self.status_var.set("Ready")
                messagebox.showerror("Error", f"Failed to generate algorithm trace: {str(e)}")
 
    def show_statistics(self):
        """
        Compute and display graph statistics
        """
        if self.G is None:
            messagebox.showwarning("Warning", "Please create a graph first!")
            return
            
        try:
            # Prompt user for number of nodes to check against
            node_input = simpledialog.askinteger("Input", "Enter number of nodes to check statistics against:",
                                                minvalue=1, maxvalue=37700)
            
            # If user cancels the dialog, return without computing
            if node_input is None:
                return
                
            # Update status to show computation is in progress
            self.status_var.set("Computing graph statistics (this may take a moment)...")
            self.root.update()
                    
            # Call compute_graph_statistics with self as first argument
            stats = compute_graph_statistics(self, self.G, nodes_to_check=node_input)
            
            # Ask if user wants to compute diameter for a sample
            if stats['diameter'] == "Skipped (graph too large)" and messagebox.askyesno(
                "Calculate Diameter", 
                "The graph is too large for exact diameter calculation. Do you want to calculate the diameter for a sample of the graph?"):
                
                # Get sample size
                sample_size = simpledialog.askinteger(
                    "Sample Size", 
                    "Enter sample size (recommended: 100-500):",
                    minvalue=10, maxvalue=1000, initialvalue=200
                )
                if sample_size:
                    self.status_var.set(f"Computing diameter for sample of {sample_size} nodes...")
                    self.root.update()
                    
                    # Sample a subgraph
                    import random
                    sample_nodes = random.sample(list(self.G.nodes()), min(sample_size, len(self.G.nodes())))
                    subgraph = self.G.subgraph(sample_nodes)
                    
                    # Calculate diameter of the sampled subgraph
                    if nx.is_connected(subgraph):
                        sample_diameter = nx.diameter(subgraph)
                    else:
                        largest_cc = max(nx.connected_components(subgraph), key=len)
                        sample_diameter = nx.diameter(subgraph.subgraph(largest_cc))
                    
                    stats['sampled_diameter'] = f"{sample_diameter} (from sample of {sample_size} nodes)"
                    
            # Create a formatted message
            message = "Graph Statistics:\n"
            message += "="*30 + "\n"
            message += f"Checked Against: {node_input} nodes\n"
            message += "="*30 + "\n"
            for key, value in stats.items():
                if key != 'saved_to_file':  # Exclude the filepath to keep message clean
                    message += f"{key.replace('_', ' ').title()}: {value}\n"
                    
            # Add the file path at the end
            if 'saved_to_file' in stats:
                message += f"\nSaved To File: {stats['saved_to_file']}"
                    
            # Show the statistics
            messagebox.showinfo("Graph Statistics", message)
                    
            # Update status bar
            self.status_var.set(f"Computed statistics for graph with {stats['num_nodes']} nodes against {node_input} nodes")
                    
        except Exception as e:
            self.status_var.set("Error computing statistics")
            messagebox.showerror("Error", f"Failed to compute statistics: {str(e)}")
            # Print the full traceback for debugging
            import traceback
            traceback.print_exc()

def run_gui():
    """Function to start the GUI application"""
    root = tk.Tk()
    app = GraphApp(root)
    root.mainloop()

