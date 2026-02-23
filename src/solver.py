import sys

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from time import perf_counter

repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.append(repo_path)
    
from systems import System
from networkx import Graph,DiGraph, all_simple_paths,cycle_basis, diameter
from graphs import Task


def get_H_and_b(box_dim):
    
    H = np.vstack((np.eye(box_dim),-np.eye(box_dim)))
    b = np.ones(2*box_dim) * 0.5
    return H,b
      

def vertices(dim):
    """
    Returns all vertices of a hypercube centered at zero
    with side length 1, for dimension 2 or 3.
    """
    if dim == 2:
        vertices =  [
            np.array([-1., -1.0]),
            np.array([-1.,  1.0]),
            np.array([ 1., -1.0]),
            np.array([ 1.,  1.0]),
        ]

        normalized_vertices = [v / np.linalg.norm(v) for v in vertices]
        return normalized_vertices

    elif dim == 3:
        vertices =  [
            np.array([-1., -1., -1.]),
            np.array([-1., -1.,  1.]),
            np.array([-1.,  1., -1.]),
            np.array([-1.,  1.,  1.]),
            np.array([ 1., -1., -1.]),
            np.array([ 1., -1.,  1.]),
            np.array([ 1.,  1., -1.]),
            np.array([ 1.,  1.,  1.]),
        ]

        normalized_vertices = [v / np.linalg.norm(v) for v in vertices]
        return normalized_vertices

    else:
        raise ValueError("Dimension must be 2 or 3")

               
def solve_task_decomposition(task_graph          : Graph, 
                             communication_graph : Graph, 
                             communication_range : float,
                             agents_position     : dict[int, np.ndarray], 
                             systems             : dict[int, System]) -> bool:
    
    start = perf_counter()
    # Create a list with a unique index of all agents that are used
    H,b           = get_H_and_b(box_dim= 2)
    vertices_list = vertices(dim=2)

    task_paths_pairs = list()
    variables_graph = DiGraph() # graph to store the optimization variables for each edge
    #################################################################################
    diameter_comm = diameter(communication_graph)
    for u,v in task_graph.edges():
        

        if u == v:
            continue # skip self edges for now, can be handled separately if needed

        if not communication_graph.has_edge(u,v):
            # find a path in the communication graph

            task = task_graph.edges[u,v]['task'] # there is only one task per edge in the task graph 
            u1, v1 = task.edges
            min_num_edges = np.linalg.norm(task.rel_position) / communication_range
            paths = list(all_simple_paths(communication_graph, u1, v1,cutoff=diameter_comm))
            if len(paths) == 0:
                raise ValueError(f"No path found in the communication graph between {u} and {v} for task {task.ID}")
            
            # pick a random path which has at lkeast the minimum number of edges required to cover the task's relative position
            valid_paths = [path for path in paths if len(path)-1 >= min_num_edges]
            # sort the valid paths by their length and pick the shortest one (or one of the shortest ones if there are multiple)
            valid_paths.sort(key=lambda p: len(p))
            if len(valid_paths) == 0:
                raise ValueError(f"No valid path found in the communication graph between {u} and {v} for task {task.ID} that can cover the task's relative position with the given communication range")
            path = valid_paths[0] # pick the shortest path
            path_edges = [ [path[i], path[i+1]] for i in range(len(path)-1) ]
            task_paths_pairs.append((task, path_edges))
            
            # add variables over the new path edges
            for u,v in path_edges:
                if not variables_graph.has_edge(u,v) and not variables_graph.has_edge(v,u):
                    e_var     = cp.Variable((2,))
                    scale_var = cp.Variable(nonneg=True)
                    variables_graph.add_edge(u, v, e_var=e_var, scale_var=scale_var)
        else :
            task = task_graph.edges[u,v]['task'] # there is only one task per edge in the task graph 
            u1, v1 = task.edges
            print([[u1, v1]])
            task_paths_pairs.append((task, [[u1, v1]])) # if there is a direct edge, the path is just the edge itself
            if not variables_graph.has_edge(u1, v1) and not variables_graph.has_edge(v1, u1):
                e_var     = cp.Variable((2,))
                scale_var = cp.Variable(nonneg=True)
                variables_graph.add_edge(u1, v1, e_var=e_var, scale_var=scale_var)
   
    #################################################################################
    # define optimization 
    #################################################################################
    constraints = []
    for task, path in task_paths_pairs:
       
        e_sum       = 0.
        alpha_sum   = 0.
        
        e_rel       = task.rel_position
        edge        = task.edges
        
        for edge in path:
            u,v = edge
            
            if variables_graph.has_edge(u,v):
                e_var         = variables_graph.edges[u,v]['e_var']
                scale_var     = variables_graph.edges[u,v]['scale_var']
            else:
                e_var         = -variables_graph.edges[v,u]['e_var'] # invert direction if the edge is reversed in the graph
                scale_var     = variables_graph.edges[v,u]['scale_var']
            
            alpha_sum    += scale_var
            e_sum        += e_var
            
            constraints += [cp.sum_squares(e_var) <= communication_range**2]

        # containment constraint
        for vertex in vertices_list:
            vv = e_sum + alpha_sum * vertex
            print(type(H), type(e_rel), type(vv), type(b))
            print(path)
            constraints.append(H @ (e_rel- vv) <= b * task.size )

    G_und = variables_graph.to_undirected()

    basis_cycles = cycle_basis(G_und)
    print(f"Found {len(basis_cycles)} basis cycles in the undirected graph of variables.")
    for cycle in basis_cycles:
        
        cycle_sum = 0.
        cycle_scale_sum = 0.
        
        # close cycle
        cycle_closed = cycle + [cycle[0]]
        print(f"Processing cycle: {cycle_closed}")
        
        # edges along cycle
        for i in range(len(cycle)):
            u = cycle_closed[i]
            v = cycle_closed[i+1]
            
            if variables_graph.has_edge(u, v):
                # same orientation
                print("same orientation")
                cycle_sum += variables_graph.edges[u, v]['e_var']
                cycle_scale_sum += variables_graph.edges[u, v]['scale_var']
            else :
                # reverse orientation
                print("reverse")
                cycle_sum -= variables_graph.edges[v, u]['e_var']
                cycle_scale_sum += variables_graph.edges[v, u]['scale_var']
        
        constraints += [
            -H @ cycle_sum <= 2 * cycle_scale_sum / np.sqrt(2) * b
        ]

    # define cost
    cost = 0.
    C_norm = 0.1
    epsilon = 100.
    for edge in variables_graph.edges():
        i,j = edge
        e_var         = variables_graph.edges[i,j]['e_var']
        scale_var     = variables_graph.edges[i,j]['scale_var']

        xi = agents_position[i]
        xj = agents_position[j]
        e_ij = xj - xi
        W_mat = np.eye(2) # TODO: implement weighting matrix based on the systems of the agents
        cost += C_norm * cp.quad_form(e_var - e_ij, W_mat) + epsilon * -scale_var 


    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.MOSEK, verbose=False)
    end_time = perf_counter()
    clock_time = end_time - start
    print(f"Optimization solved in { clock_time:.4f} seconds with status {prob.status}")
    
    if prob.status != cp.OPTIMAL:

        return prob.status, [], clock_time
    
    # create a new sets of tasks
    new_tasks   = []
    added_edges = []

    for task, path in task_paths_pairs:
        for edge in path:
            
            u,v = edge
            
            if (u,v) in added_edges or (v,u) in added_edges:
                continue # do not add the task twice
            

            if variables_graph.has_edge(u,v):
                e_value         = variables_graph.edges[u,v]['e_var'].value
                scale_value     = variables_graph.edges[u,v]['scale_var'].value
            else:
                e_value         = -variables_graph.edges[v,u]['e_var'].value
                scale_value     =  variables_graph.edges[v,u]['scale_var'].value
            
            new_task = Task(
                edges        = [u,v],
                rel_position = e_value.flatten(),
                size         = 2*scale_value/np.sqrt(2.),
                timespan     = task.timespan,
                period_num   = task.period_num,
                operator     = task.operator,
            )
            
            new_tasks.append(new_task)
            added_edges.append((u,v))


    return prob.status, new_tasks, clock_time