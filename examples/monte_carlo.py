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

from src.graphs import Task, create_connected_communication_graph, create_task_graph
from src.solver import solve_task_decomposition


# --------------------------------------------------------
# Random agent positions
# --------------------------------------------------------
def create_random_states(num_agents):
    return {i: np.random.uniform(0, 10, size=3) for i in range(num_agents)}

# --------------------------------------------------------
# Monte-Carlo Benchmark
# --------------------------------------------------------
import pandas as pd
import tqdm
import numpy as np

def run_experiment():
    # --- Configuration ---
    trials_per_level = 40
    num_agents_list  = [10, 30, 50]
    p_task_list      = np.linspace(0.1, 0.9, 3)
    p_comm_list      = np.linspace(0.1, 0.9, 3)
    p_incon_list     = np.linspace(0.4, 0.8, 3)
    comm_range       = 1.0

    # We use a list of dicts for O(1) appending, then convert to DataFrame
    all_results = []

    # Calculate total iterations for a single global progress bar if desired
    total_iters = len(num_agents_list) * len(p_comm_list) * len(p_task_list) * len(p_incon_list) * trials_per_level
    pbar = tqdm.tqdm(total=total_iters, desc="Total Progress")

    for N in num_agents_list:
        for p_comm in p_comm_list:
            # 1. Create the communication graph once per comm-level trial 
            # (or inside trials if you want a new seed every time)
            
            for p_task in p_task_list:
                for p_inc in p_incon_list:
                    for trial in range(trials_per_level):
                        
                        # --- Graph Generation ---
                        G_comm = create_connected_communication_graph(N, p_comm)
                        
                        # Use the refined function from our previous discussion
                        G_task = create_task_graph(
                            G_comm, 
                            p_task=p_task, 
                            p_inconsistent=p_inc, 
                            communication_radius=comm_range
                        )

                        agents_position = create_random_states(N)

                        # --- Simulation ---
                        status, new_tasks, clock_time, num_cycles, average_inconsistent_length = solve_task_decomposition(
                            task_graph=G_task,
                            communication_graph=G_comm,
                            communication_range=5.0, # Note: check if this should be comm_range
                            agents_position=agents_position,
                        )

                        # --- Data Storage ---
                        all_results.append({
                            "num_agents": N,
                            "p_comm": p_comm,
                            "p_task": p_task,
                            "p_incon": p_inc,
                            "trial": trial,
                            "execution_time": clock_time,
                            "status": status,
                            "num_cycles": num_cycles,
                            "average_inconsistent_length": average_inconsistent_length
                        })
                        pbar.update(1)

    pbar.close()
    
    # Convert to DataFrame and Save
    df = pd.DataFrame(all_results)
    time_to_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    file_name = f"experiment_results_{time_to_str}.csv"
    df.to_csv(file_name, index=False)
    return df, file_name

# --------------------------------------------------------
# Run and Plot
# --------------------------------------------------------
df, file_name = run_experiment()

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.colors as colors # For LogNorm
import numpy as np



def plot_results(df):
    # Example: Let's look at one specific Agent count (e.g., N=40)
    # to avoid making the image too tiny
    df_subset = df[df['num_agents'] == 30]

    g = sns.FacetGrid(df_subset, col="p_comm", row="p_incon", margin_titles=True)
    g.map_dataframe(sns.lineplot, x="p_task", y="execution_time", marker='o')
    
    g.set_axis_labels("Task Connectivity (p_task)", "Time (s)")
    g.add_legend()
    plt.subplots_adjust(top=0.9)
    g.fig.suptitle('Sensitivity Analysis for N=40')
    plt.show()

def plot_dual_mesh_grids(df, n_to_plot=50):
    # --- GLOBAL FONT SETTINGS ---
    plt.rcParams.update({'font.size': 14}) 
    LABEL_SIZE = 24
    TITLE_SIZE = 18
    ANNOT_SIZE = 18 # Adjust based on how it looks in your PDF

    subset_n = df[df['num_agents'] == n_to_plot].copy()
    pincon_levels = sorted(subset_n['p_incon'].unique())
    
    # Increase figure height slightly to give labels room
    fig, axes = plt.subplots(1, len(pincon_levels), 
                             figsize=(6 * len(pincon_levels), 7), 
                             squeeze=False)

    COLOR_MAP = "plasma"
    log_norm = colors.LogNorm(vmin=subset_n['execution_time'].min()+1e-6, 
                              vmax=subset_n['execution_time'].max())

    for j, pi in enumerate(pincon_levels):
        data_pi = subset_n[subset_n['p_incon'] == pi]
        ax = axes[0, j]

        pivot_mean = data_pi.pivot_table(index='p_comm', columns='p_task', 
                                         values='execution_time', aggfunc='mean').sort_index(ascending=False)
        pivot_std = data_pi.pivot_table(index='p_comm', columns='p_task', 
                                        values='execution_time', aggfunc='std').sort_index(ascending=False)

        annot_labels = np.array([[f"{m:.2f}\n±{s:.2f}" for m, s in zip(row_m, row_s)] 
                                 for row_m, row_s in zip(pivot_mean.values, pivot_std.values)])
        
        sns.heatmap(pivot_mean, 
                    annot=annot_labels, 
                    fmt="", 
                    cmap=COLOR_MAP, 
                    ax=ax,
                    cbar=False, 
                    norm=log_norm,
                    annot_kws={"size": ANNOT_SIZE, "weight": "bold"})
        
        # --- FIXED SECTION ---
        ax.set_title(f"%$_{{inconsistency}}$: {pi}", fontsize=LABEL_SIZE, pad=15)
        ax.set_xlabel("%$_{task}$"                 , fontsize=LABEL_SIZE)
        ax.set_ylabel("%$_{comm}$"                 , fontsize=LABEL_SIZE)
        
        # Corrected keyword here: labelsize
        ax.tick_params(axis='both', which='major', labelsize=12)

    # Manual layout adjustment to make room for the colorbar on the right
    plt.subplots_adjust(right=0.90, top=0.85, bottom=0.15, wspace=0.3)
    
    # Colorbar
    cbar_ax = fig.add_axes([0.92, 0.2, 0.02, 0.6])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=log_norm, cmap=COLOR_MAP), cax=cbar_ax)
    cb.set_label('Mean Time (s)', size=LABEL_SIZE)
    cb.ax.tick_params(labelsize=12)

    fig.suptitle(f'Monte Carlo Results (Mean $\pm$ Std) for N={n_to_plot}', fontsize=20, y=0.98)
    plt.show()

# Run
plot_dual_mesh_grids(df, n_to_plot=50) # Change to your desired N
