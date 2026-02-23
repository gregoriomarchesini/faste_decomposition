import networkx as nx
import numpy as np
import random
import os, sys

repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(repo_path)

from src.graphs import Task



# ---- Task graph generator ----
def create_random_task_graph(
        num_agents: int,
        num_tasks: int,
        dimension: int = 2
    ) -> nx.DiGraph:
    
    G = nx.DiGraph()
    G.add_nodes_from(range(num_agents))
    
    for _ in range(num_tasks):
        
        # Random edge (self edges allowed)
        i = random.randint(0, num_agents - 1)
        j = random.randint(0, num_agents - 1)
        edge = (i, j)

        # Random relative position
        rel_position = np.random.uniform(-5, 5, size=dimension).tolist()

        # Random other attributes
        timespan   = [random.randint(0, 5), random.randint(6, 15)]
        size       = np.random.uniform(0.5, 2.0)
        period_num = random.randint(1, 3)
        operator   = random.choice(["always", "eventually"])

        task = Task(
            timespan=timespan,
            edges=[i, j],
            rel_position=rel_position,
            size=size,
            period_num=period_num,
            operator=operator
        )

        # Add edge if not present
        if not G.has_edge(i, j):
            G.add_edge(i, j, tasks=[])

        # Append task to edge attribute
        G[i][j]["tasks"].append(task)

    return G

G = create_random_task_graph(
    num_agents=60,
    num_tasks=200,
    dimension=2
)

# Inspect tasks on an edge
for u, v, data in G.edges(data=True):
    print(f"Edge ({u},{v}) has {len(data['tasks'])} tasks")

print(f"Finding paths")
list_paths = nx.all_simple_paths(G, 1, 4,cutoff=5)
print(f"All simple paths from 1 to 4: {list(list_paths)}")

cycles = list(nx.simple_cycles(G, length_bound=4))
print(f"Found {len(cycles)} simple cycles of length <= 4")
# print them 
for i, cycle in enumerate(cycles):
    print(f"Cycle {i}: {cycle}")