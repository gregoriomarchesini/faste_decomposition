import networkx as nx
import numpy as np
import random
import os, sys
import time
import matplotlib.pyplot as plt
import tqdm as tqdm

# --------------------------------------------------------
# Add repo path
# --------------------------------------------------------
repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(repo_path)

from src.graphs import Task
from src.solver import solve_task_decomposition

# --------------------------------------------------------
# Graph creation functions (reusing from monte_carlo.py)
# --------------------------------------------------------
def create_connected_communication_graph(num_agents: int, p: float):
    """
    Create a connected undirected communication graph.
    """
    while True:
        G = nx.erdos_renyi_graph(n=num_agents, p=p)
        if nx.is_connected(G):
            return G

def create_random_task_graph_with_connectivity(num_agents: int, p_task: float, dimension=2):
    """
    Create a random undirected task graph with specified connectivity.
    """
    G = nx.Graph()
    # Ensure all nodes exist
    G.add_nodes_from(range(num_agents))

    # Generate edges based on connectivity probability
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if random.random() < p_task:
                rel_position = np.random.uniform(-2, 2, size=dimension).tolist()
                
                task = Task(
                    timespan=[0, 10],
                    edges=[i, j],
                    rel_position=rel_position,
                    size=np.random.uniform(0.1, 1.0),
                    period_num=1,
                    operator="always"
                )
                
                G.add_edge(i, j, task=task)

    return G

def create_random_positions(num_agents):
    return {i: np.random.uniform(0, 10, size=2) for i in range(num_agents)}

# --------------------------------------------------------
# Mesh Grid Analysis
# --------------------------------------------------------
def run_mesh_grid_experiment():
    num_agents = 30
    trials_per_point = 5  # Number of trials to average for each grid point
    
    # Define connectivity ranges for both graphs
    comm_connectivity_range = np.linspace(0.1, 0.9, 3)
    task_connectivity_range = np.linspace(0.1, 0.9, 3)
    
    # Initialize results matrix
    decomposition_times = np.zeros((len(comm_connectivity_range), len(task_connectivity_range)))
    
    print(f"Running mesh grid experiment with {len(comm_connectivity_range)}x{len(task_connectivity_range)} grid points")
    print(f"Each point averaged over {trials_per_point} trials")
    
    # Double loop for mesh grid
    for i, p_comm in enumerate(tqdm.tqdm(comm_connectivity_range, desc="Communication connectivity")):
        for j, p_task in enumerate(tqdm.tqdm(task_connectivity_range, desc="Task connectivity", leave=False)):
            
            times = []
            
            # Run multiple trials for each grid point
            for trial in range(trials_per_point):
                try:
                    # Create communication graph
                    G_comm = create_connected_communication_graph(num_agents, p_comm)
                    
                    # Create task graph with connectivity
                    G_task = create_random_task_graph_with_connectivity(num_agents, p_task)
                    
                    # Safety check: same nodes
                    assert set(G_comm.nodes()) == set(G_task.nodes()), "Graphs must have the same nodes!"
                    
                    # Random agent positions
                    agents_position = create_random_positions(num_agents)
                    
                    # Solve task decomposition
                    status, new_tasks, clock_time = solve_task_decomposition(
                        task_graph=G_task,
                        communication_graph=G_comm,
                        communication_range=5.0,
                        agents_position=agents_position,
                        systems={}
                    )
                    
                    times.append(clock_time)
                    
                except Exception as e:
                    print(f"Error at p_comm={p_comm:.2f}, p_task={p_task:.2f}, trial={trial}: {e}")
                    # Use a large time value for failed cases
                    times.append(float('inf'))
            
            # Average the times for this grid point
            valid_times = [t for t in times if t != float('inf')]
            if valid_times:
                decomposition_times[i, j] = np.mean(valid_times)
            else:
                decomposition_times[i, j] = float('inf')
    
    return decomposition_times, comm_connectivity_range, task_connectivity_range

def plot_mesh_grid(decomposition_times, comm_range, task_range):
    """
    Create a colored mesh grid plot of decomposition times.
    """
    plt.figure(figsize=(12, 10))
    
    # Handle infinite values for better visualization
    finite_times = decomposition_times[np.isfinite(decomposition_times)]
    if len(finite_times) > 0:
        vmax = np.percentile(finite_times, 95)  # Use 95th percentile to avoid outliers
        decomposition_times_plot = np.where(np.isfinite(decomposition_times), 
                                          decomposition_times, vmax)
    else:
        vmax = 1.0
        decomposition_times_plot = decomposition_times
    
    # Create mesh grid
    X, Y = np.meshgrid(task_range, comm_range)
    
    # Plot using pcolormesh for better control
    im = plt.pcolormesh(X, Y, decomposition_times_plot, 
                       cmap='viridis', shading='auto', vmax=vmax)
    
    # Add colorbar
    cbar = plt.colorbar(im, label='Decomposition Time (s)')
    
    # Add contour lines for better readability
    if len(finite_times) > 0:
        contour_levels = np.linspace(np.min(finite_times), vmax, 8)
        plt.contour(X, Y, decomposition_times_plot, levels=contour_levels, 
                   colors='white', alpha=0.3, linewidths=0.5)
    
    plt.xlabel('Task Graph Connectivity (p)')
    plt.ylabel('Communication Graph Connectivity (p)')
    plt.title('Mesh Grid: Task Decomposition Time vs Graph Connectivities')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Add text annotations for some key points if desired
    # This is optional - uncomment if you want value labels
    # for i in range(0, len(comm_range), 2):
    #     for j in range(0, len(task_range), 2):
    #         if np.isfinite(decomposition_times[i, j]):
    #             plt.text(task_range[j], comm_range[i], 
    #                     f'{decomposition_times[i, j]:.2f}', 
    #                     ha='center', va='center', fontsize=8, color='white')
    
    plt.show()
    
    return im

# --------------------------------------------------------
# Run and Plot
# --------------------------------------------------------
if __name__ == "__main__":
    print("Starting mesh grid analysis...")
    decomposition_times, comm_range, task_range = run_mesh_grid_experiment()
    
    print(f"Experiment completed. Results shape: {decomposition_times.shape}")
    print(f"Min time: {np.min(decomposition_times[np.isfinite(decomposition_times)]):.4f}s")
    print(f"Max time: {np.max(decomposition_times[np.isfinite(decomposition_times)]):.4f}s")
    
    # Plot the mesh grid
    plot_mesh_grid(decomposition_times, comm_range, task_range)
    
    # Optionally save the results
    np.savez('mesh_grid_results.npz', 
             decomposition_times=decomposition_times,
             comm_range=comm_range, 
             task_range=task_range)
    print("Results saved to mesh_grid_results.npz")