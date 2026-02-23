import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from itertools import islice

class Task:
    __counter = 0
    def __init__(self, timespan: list[int, int], 
                       edges: list[int, int], 
                       rel_position: list[float, float] | list[float, float, float], 
                       size: float, 
                       period_num:int,
                       operator: str = "always"):
        self.timespan     = timespan
        self.edges        = edges
        self.rel_position = rel_position
        self.size         = size
        self.period_num   = period_num
        self.operator     = operator
        self.ID           = Task.__counter
        Task.__counter   += 1


def find_detour_with_min_length(G, source, target, min_length, k_limit=10):
    """
    Finds the first available path that meets the min_length requirement 
    by exploring paths from shortest to longest.
    """
    # shortest_simple_paths is a generator (lazy evaluation)
    path_generator = nx.shortest_simple_paths(G, source, target)
    
    try:
        # We only look at the first 'k_limit' shortest paths
        for path in islice(path_generator, k_limit):
            path_length = len(path) - 1  # Number of edges
            if path_length >= min_length:
                return path # Found a detour that fits!
    except nx.NetworkXNoPath:
        return None
        
    return None # No path found within the k_limit that was long enough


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
        

def create_task_graph(communication_graph, p_task, p_inconsistent, communication_radius, dimension=2):
    
    num_nodes = communication_graph.number_of_nodes()
    G_task = nx.Graph()
    G_task.add_nodes_from(communication_graph.nodes(data=True))

    # 1. Prepare Edge Pools
    comm_edges = list(communication_graph.edges())
    non_comm_edges = list(nx.complement(communication_graph).edges())
    
    random.shuffle(comm_edges)
    random.shuffle(non_comm_edges)

    # 2. Determine Total Task Count
    total_possible = num_nodes * (num_nodes - 1) // 2
    n_total_tasks = int(total_possible * p_task)
    
    # 3. Determine how many are inconsistent
    n_inconsistent = int(n_total_tasks * p_inconsistent)
    n_consistent = n_total_tasks - n_inconsistent

    # --- Helper to add tasks safely ---
    def add_task_to_graph(u, v, is_consistent):
        if is_consistent:
            # Consistent: Edge exists in Comm + Pos is within radius
            rel_pos = np.random.uniform(-communication_radius/np.sqrt(2), 
                                        communication_radius/np.sqrt(2), size=dimension).tolist()
        else:
            # Inconsistent: Could be Comm edge + bad pos OR Non-Comm edge + good pos
            # We'll split the logic 50/50 for variety
            if (u, v) in communication_graph.edges() or (v, u) in communication_graph.edges():
                # Comm edge exists, so make position WRONG
                rel_pos = np.random.uniform(2*communication_radius, 4*communication_radius, size=dimension).tolist()
            else:
                # Comm edge doesn't exist, so position can be "correct" but unreachable
                rel_pos = np.random.uniform(-communication_radius/np.sqrt(2), 
                                            communication_radius/np.sqrt(2), size=dimension).tolist()

        task = Task(timespan=[0, 10], edges=[u, v], rel_position=rel_pos, 
                    size=np.random.uniform(0.1, 1.0), period_num=1, operator="always")
        G_task.add_edge(u, v, task=task)

    # --- Allocation Logic ---
    # Populate Consistent Tasks (must come from comm_edges)
    for _ in range(n_consistent):
        if comm_edges:
            u, v = comm_edges.pop()
            add_task_to_graph(u, v, is_consistent=True)

    # Populate Inconsistent Tasks
    # These can come from what's left of comm_edges or from non_comm_edges
    remaining_pool = comm_edges + non_comm_edges
    random.shuffle(remaining_pool)
    
    for _ in range(n_inconsistent):
        if remaining_pool:
            u, v = remaining_pool.pop()
            add_task_to_graph(u, v, is_consistent=False)

    return G_task


