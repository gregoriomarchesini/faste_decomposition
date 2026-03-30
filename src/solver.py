import sys

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from time import perf_counter

repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.append(repo_path)
    
from systems import System,Unicycle, controllability_gramian
from networkx import Graph,DiGraph, all_simple_paths,cycle_basis, diameter
from networkx.algorithms import approximation as approx
from graphs import Task,find_detour_with_min_length
import networkx as nx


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
                             agents_position     : dict[int, np.ndarray]) -> bool:
    
    start = perf_counter()
    # Create a list with a unique index of all agents that are used
    H,b           = get_H_and_b(box_dim= 2)
    vertices_list = vertices(dim=2)

    task_paths_pairs = list()
    variables_graph = DiGraph() # graph to store the optimization variables for each edge
    #################################################################################
    # diameter_comm = diameter(communication_graph)
    inconsistent_counter = 0
    inconsistent_paths_lengths = []
    for u,v in task_graph.edges():
        

        if u == v:
            continue # skip self edges for now, can be handled separately if needed

        task = task_graph.edges[u,v]['task'] # there is only one task per edge in the task graph 
        rel_pos = task.rel_position
        
        if not communication_graph.has_edge(u,v) or np.linalg.norm(rel_pos) > communication_range:
            # find a path in the communication graph
            inconsistent_counter += 1

            u1, v1 = task.edges
            min_num_edges = np.linalg.norm(task.rel_position) / communication_range
            path          = find_detour_with_min_length(communication_graph, u1, v1, min_num_edges)
            path_edges    = [ [path[i], path[i+1]] for i in range(len(path)-1) ]
            task_paths_pairs.append((task, path_edges))

            # Store the lengths of inconsistent paths
            inconsistent_paths_lengths.append(len(path_edges))

            # add variables over the new path edges
            for u,v in path_edges:
                if not variables_graph.has_edge(u,v) and not variables_graph.has_edge(v,u):
                    e_var     = cp.Variable((2,))
                    scale_var = cp.Variable(nonneg=True)
                    variables_graph.add_edge(u, v, e_var=e_var, scale_var=scale_var)
        else :
            task = task_graph.edges[u,v]['task'] # there is only one task per edge in the task graph 
            u1, v1 = task.edges
            task_paths_pairs.append((task, [[u1, v1]])) # if there is a direct edge, the path is just the edge itself
            if not variables_graph.has_edge(u1, v1) and not variables_graph.has_edge(v1, u1):
                e_var     = cp.Variable((2,))
                scale_var = cp.Variable(nonneg=True)
                variables_graph.add_edge(u1, v1, e_var=e_var, scale_var=scale_var)

    average_inconsistent_length = np.mean(inconsistent_paths_lengths) if inconsistent_paths_lengths else 0
    print("Found number of inconsistent tasks:", inconsistent_counter)
    print("average length of inconsistent paths:", average_inconsistent_length)
    #################################################################################
    # define optimization 
    #################################################################################
    constraints = []
    slack_vars  = []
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
            slack_var = cp.Variable(nonneg=True)
            slack_vars.append(slack_var)
            constraints.append(H @ (e_rel- vv) <= b * task.size + slack_var)

    G_und = variables_graph.to_undirected()

    basis_cycles = cycle_basis(G_und)
    print("number of cycles:", len(basis_cycles))
    for cycle in basis_cycles:
        
        cycle_sum = 0.
        cycle_scale_sum = 0.
        
        # close cycle
        cycle_closed = cycle + [cycle[0]]
        
        # edges along cycle
        for i in range(len(cycle)):
            u = cycle_closed[i]
            v = cycle_closed[i+1]
            
            if variables_graph.has_edge(u, v):
                # same orientation
                cycle_sum += variables_graph.edges[u, v]['e_var']
                cycle_scale_sum += variables_graph.edges[u, v]['scale_var']
            else :
                # reverse orientation
                cycle_sum -= variables_graph.edges[v, u]['e_var']
                cycle_scale_sum += variables_graph.edges[v, u]['scale_var']

        slack_var = cp.Variable(nonneg=True)
        slack_vars.append(slack_var)

        constraints += [
            -H @ cycle_sum <= 2 * cycle_scale_sum / np.sqrt(2) * b + slack_var
        ]

    # define cost
    cost    = 0.
    C_norm  = 0.1
    epsilon = 100.
    unicycle = Unicycle(look_ahead=1.0)
    for edge in variables_graph.edges():
        i,j = edge
        e_var         = variables_graph.edges[i,j]['e_var']
        scale_var     = variables_graph.edges[i,j]['scale_var']

        xi = agents_position[i]
        xj = agents_position[j]
        u_i = np.zeros(2) + np.random.randn(2) * 0.01
        u_j = np.zeros(2) + np.random.randn(2) * 0.01
        A_i,B_i = unicycle.get_linearized_matrices(xi, u_i)
        A_j,B_j = unicycle.get_linearized_matrices(xj, u_j)

        A_ij = A_j - A_i
        B_ij = B_j - B_i
        
        lam = 1e-3
        W = controllability_gramian(A_ij, B_ij, T=50) + np.eye(3) * lam
        W_inv = np.linalg.inv(W)[:2,:2] # only consider the position part of the gramian for the cost
        e_ij  = (xj - xi)[:2]

        cost += C_norm * cp.quad_form(e_var - e_ij, W_inv) + epsilon * -scale_var 
    
    # add slack cost
    C_slack = 1e5
    slack_cost = sum(slack_vars)
    cost += C_slack * slack_cost

    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.MOSEK, verbose=False)
    end_time = perf_counter()
    clock_time = end_time - start
    print(f"Full decomposition solved in { clock_time:.4f} seconds with status {prob.status}")
    print("Optimization took {:.4f} seconds".format(prob.solver_stats.solve_time))
    print("Problem formulation and graph construction took {:.4f} seconds".format(clock_time - prob.solver_stats.solve_time))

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


    return prob.status, new_tasks, clock_time, len(basis_cycles), average_inconsistent_length