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
# Random connected communication graph (Erdős–Rényi)
# --------------------------------------------------------
def create_connected_communication_graph(num_agents: int, p: float):
    """
    Create a connected undirected communication graph.
    """
    while True:
        G = nx.erdos_renyi_graph(n=num_agents, p=p)
        if nx.is_connected(G):
            return G

# --------------------------------------------------------
# Random task graph (max 1 task per edge)
# --------------------------------------------------------
def create_random_task_graph(num_agents: int, num_tasks: int, dimension=2):
    """
    Create a random undirected task graph.
    Ensures all nodes exist.
    """
    G = nx.Graph()
    # Ensure all nodes exist
    G.add_nodes_from(range(num_agents))

    added_edges = set()
    while len(added_edges) < num_tasks:
        i = random.randint(0, num_agents - 1)
        j = random.randint(0, num_agents - 1)
        if i == j:  # optionally allow self-edges
            pass

        if (i, j) in added_edges or (j, i) in added_edges:
            continue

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
        added_edges.add((i, j))

    return G

# --------------------------------------------------------
# Random agent positions
# --------------------------------------------------------
def create_random_positions(num_agents):
    return {i: np.random.uniform(0, 10, size=2) for i in range(num_agents)}

# --------------------------------------------------------
# Monte-Carlo Benchmark
# --------------------------------------------------------
def run_experiment():

    num_agents = 30
    task_levels = [5, 10, 15, 20]  # Different numbers of tasks to test
    trials_per_level = 10
    connectivity_levels = np.linspace(0.1, 0.9, 5)

    results = {}  # Store results for each task level
    
    for num_tasks in task_levels:
        print(f"\n{'='*60}")
        print(f"Testing with {num_tasks} tasks")
        print(f"{'='*60}")
        
        means = []
        stds  = []

        for p in tqdm.tqdm(connectivity_levels, desc=f"Tasks={num_tasks}"):

            times = []
            print(f"\nRunning connectivity p = {p:.2f}")

            for _ in tqdm.tqdm(range(trials_per_level), desc=f"Trials for p={p:.2f}", leave=False):

                # Connected communication graph
                G_comm = create_connected_communication_graph(num_agents, p)

                # Random task graph with same nodes
                G_task = create_random_task_graph(num_agents, num_tasks)

                # Safety check: same nodes
                assert set(G_comm.nodes()) == set(G_task.nodes()), "Graphs must have the same nodes!"

                agents_position = create_random_positions(num_agents)

                status, new_tasks, clock_time = solve_task_decomposition(
                    task_graph=G_task,
                    communication_graph=G_comm,
                    communication_range=5.0,
                    agents_position=agents_position,
                    systems={}
                )

                times.append(clock_time)

            means.append(np.mean(times))
            stds.append(np.std(times))

        results[num_tasks] = {
            'means': means,
            'stds': stds
        }

    return connectivity_levels, results

# --------------------------------------------------------
# Run and Plot
# --------------------------------------------------------
connectivity, results = run_experiment()

plt.figure(figsize=(10, 6))

# Plot a line for each number of tasks
for num_tasks, data in results.items():
    plt.errorbar(
        connectivity, 
        data['means'], 
        yerr=data['stds'], 
        marker='o', 
        capsize=4,
        label=f'{num_tasks} tasks'
    )

plt.xlabel("Connectivity probability p")
plt.ylabel("Solution time (s)")
plt.title("Task Decomposition vs Connectivity for Different Task Counts")
plt.legend()
plt.grid(True)
plt.show()