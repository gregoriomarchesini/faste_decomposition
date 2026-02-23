import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ---------------- Your Task class ----------------
class Task:
    __counter = 0
    def __init__(self, timespan, edges, rel_position, size, period_num, operator="always"):
        self.timespan = timespan
        self.edges = edges
        self.rel_position = rel_position
        self.size = size
        self.period_num = period_num
        self.operator = operator
        self.ID = Task.__counter
        Task.__counter += 1

# ---------------- Helper: Generate ER graph ----------------
def generate_connected_er_graph(num_nodes, avg_degree):
    """
    Generate a connected undirected ER graph with approximate average degree
    """
    p = avg_degree / (num_nodes - 1)  # edge probability
    while True:
        G = nx.erdos_renyi_graph(num_nodes, p)
        if nx.is_connected(G):
            return G

# ---------------- Helper: Attach random tasks ----------------
def attach_random_tasks(G_task, dimension=2, max_tasks_per_edge=2):
    """
    Attach random Task objects to each edge of the task graph
    """
    for u, v in G_task.edges():
        num_tasks = random.randint(1, max_tasks_per_edge)
        G_task[u][v]["tasks"] = []
        for _ in range(num_tasks):
            timespan = [random.randint(0, 5), random.randint(6, 15)]
            rel_position = np.random.uniform(-5, 5, size=dimension).tolist()
            size = np.random.uniform(0.5, 2.0)
            period_num = random.randint(1, 3)
            operator = random.choice(["always", "eventually"])
            
            task = Task(timespan, [u, v], rel_position, size, period_num, operator)
            G_task[u][v]["tasks"].append(task)

def plot_graph(G, title="Graph", show_task_counts=True, node_size=10):
    """
    Plot an undirected NetworkX graph.
    
    Parameters:
    - G : nx.Graph
    - title : str, plot title
    - show_task_counts : bool, whether to label edges with number of tasks
    - node_size : int, size of the nodes
    """
    pos = nx.spring_layout(G, seed=42)  # positions for nodes
    
    plt.figure(figsize=(8,6))
    nx.draw(G, pos, with_labels=True, node_color="skyblue", node_size=node_size, edge_color="gray")
    
    if show_task_counts:
        # Prepare labels as number of tasks
        edge_labels = {}
        for u, v, data in G.edges(data=True):
            num_tasks = len(data.get("tasks", []))
            if num_tasks > 0:
                edge_labels[(u,v)] = str(num_tasks)
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')
    
    plt.title(title)
    plt.axis('off')
    plt.show()

# ---------------- Example Usage ----------------
num_agents = 20
avg_degree_comm = 3
avg_degree_task = 3

# Communication graph (connected)
G_comm = generate_connected_er_graph(num_agents, avg_degree_comm)
print(f"Communication graph: {G_comm.number_of_edges()} edges")

# Task graph (random ER, possibly denser)
G_task = generate_connected_er_graph(num_agents, avg_degree_task)
attach_random_tasks(G_task)

print(f"Task graph: {G_task.number_of_edges()} edges")
# Check tasks on an example edge
for u, v, data in G_task.edges(data=True):
    print(f"Edge ({u},{v}) has {len(data['tasks'])} tasks")

# Plot communication graph
plot_graph(G_comm, title="Communication Graph", show_task_counts=False)

# Plot task graph with task counts
plot_graph(G_task, title="Task Graph with Tasks", show_task_counts=True)