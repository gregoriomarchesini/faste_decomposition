import networkx as nx
import numpy as np
import random
import os, sys
import matplotlib.pyplot as plt

repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(repo_path)

from src.graphs import Task
from src.solver import solve_task_decomposition


#########################################################
# create communication graph
edge_list_comm = [(1,2), (2,4), (4,3), (6,2), (6,5),(1,3)]
G              = nx.Graph()
G.add_edges_from(edge_list_comm)

communication_range = 3.0
#########################################################
# create tasks 
task1 = Task(timespan=[0,10], edges=[1,5], rel_position=[-1.0, 1.0], size=0.1, period_num=1)
task2 = Task(timespan=[0,10], edges=[1,2], rel_position=[0.0, 1.0], size=0.1, period_num=1)
task3 = Task(timespan=[0,10], edges=[2,4], rel_position=[1.0, 0.0], size=0.1, period_num=1)
task5 = Task(timespan=[0,10], edges=[4,3], rel_position=[0.0, -1.0], size=0.1, period_num=1)
task4 = Task(timespan=[0,10], edges=[3,1], rel_position=[-1.0, 0.0], size=0.1, period_num=1)

task_graph = nx.Graph()
# task_graph.add_edge(1, 5, task=task1)
task_graph.add_edge(3, 1, task=task2)
task_graph.add_edge(2, 4, task=task3)
task_graph.add_edge(1, 2, task=task4)
task_graph.add_edge(4, 3, task=task5)

#########################################################
# agents position
agents_position = {
    1: np.array([0.0, 0.0]),
    2: np.array([1.0, 0.0]),
    3: np.array([2.0, 0.0]),
    4: np.array([3.0, 0.0]),
    5: np.array([0.0, 1.0]),
    6: np.array([1.0, 1.0]),
}

status, new_tasks,clock_time = solve_task_decomposition(
    task_graph=task_graph,
    communication_graph=G,
    communication_range=communication_range,
    agents_position=agents_position,
    systems={}
)


print(f"Decomposition status: {status}")
print("New tasks assigned to communication edges:")
for task in new_tasks:
    print(f" Task on edge {task.edges} with rel_position {task.rel_position} and size {task.size}")
    



# draw 
pos = nx.spring_layout(G, seed=42)  # positions for nodes
nx.draw(G, pos, with_labels=True, node_color="skyblue", node_size=500, edge_color="gray")
plt.title("Communication Graph")
plt.axis('off')
plt.show()