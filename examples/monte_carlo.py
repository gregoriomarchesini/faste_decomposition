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
def create_random_positions(num_agents):
    return {i: np.random.uniform(0, 10, size=2) for i in range(num_agents)}

# --------------------------------------------------------
# Monte-Carlo Benchmark
# --------------------------------------------------------
import pandas as pd
import tqdm
import numpy as np

def run_experiment():
    # --- Configuration ---
    trials_per_level = 20
    num_agents_list  = [10, 30, 50]
    p_task_list      = np.linspace(0.1, 0.9, 3)
    p_comm_list      = np.linspace(0.1, 0.9, 3)
    p_incon_list     = np.linspace(0.1, 0.5, 3)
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

                        agents_position = create_random_positions(N)

                        # --- Simulation ---
                        status, new_tasks, clock_time = solve_task_decomposition(
                            task_graph=G_task,
                            communication_graph=G_comm,
                            communication_range=5.0, # Note: check if this should be comm_range
                            agents_position=agents_position,
                            systems={}
                        )

                        # --- Data Storage ---
                        all_results.append({
                            "num_agents": N,
                            "p_comm": p_comm,
                            "p_task": p_task,
                            "p_incon": p_inc,
                            "trial": trial,
                            "execution_time": clock_time,
                            "status": status
                        })
                        pbar.update(1)

    pbar.close()
    
    # Convert to DataFrame and Save
    df = pd.DataFrame(all_results)
    df.to_csv("experiment_results.csv", index=False)
    return df

# --------------------------------------------------------
# Run and Plot
# --------------------------------------------------------
# df = run_experiment()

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


def plot_dual_mesh_grids(df, n_to_plot=40):
    # 1. Filter data
    subset_n = df[df['num_agents'] == n_to_plot].copy()
    if subset_n.empty:
        print(f"No data for N={n_to_plot}")
        return

    # SWITCH: Now we find unique levels of p_incon to define our columns
    pincon_levels = sorted(subset_n['p_incon'].unique())
    
    # 2. Setup Figure: 2 Rows (Mean, Std) x M Columns (p_incon)
    fig, axes = plt.subplots(2, len(pincon_levels), 
                             figsize=(5*len(pincon_levels), 10),
                             squeeze=False)

    # Use a color-blind friendly map
    COLOR_MAP = "cividis"

    # --- Normalizers ---
    vmin_mean = subset_n['execution_time'].min() + 1e-6
    vmax_mean = subset_n['execution_time'].max()
    log_norm = colors.LogNorm(vmin=vmin_mean, vmax=vmax_mean)

    # Calculate global std range for linear norm
    std_series = df.groupby(['num_agents', 'p_comm', 'p_task', 'p_incon'])['execution_time'].std()
    vmin_std, vmax_std = std_series.min(), std_series.max()
    lin_norm = colors.Normalize(vmin=vmin_std, vmax=vmax_std)

    for j, pi in enumerate(pincon_levels):
        # Slice data for this specific inconsistency level
        data_pi = subset_n[subset_n['p_incon'] == pi]
        
        # --- ROW 0: MEAN ---
        ax_mean = axes[0, j]
        # SWITCH: index is p_comm (Y), columns is p_task (X)
        pivot_mean = data_pi.pivot_table(index='p_comm', columns='p_task', 
                                         values='execution_time', aggfunc='mean').sort_index(ascending=False)
        
        sns.heatmap(pivot_mean, annot=True, fmt=".3f", cmap=COLOR_MAP, ax=ax_mean,
                    cbar=False, norm=log_norm)
        
        ax_mean.set_title(f"$p_{{incon}}$: {pi}\n(Avg Time - Log Scale)")

        # --- ROW 1: STD DEV ---
        ax_std = axes[1, j]
        # SWITCH: index is p_comm (Y), columns is p_task (X)
        pivot_std = data_pi.pivot_table(index='p_comm', columns='p_task', 
                                        values='execution_time', aggfunc='std').sort_index(ascending=False)
        
        sns.heatmap(pivot_std, annot=True, fmt=".3f", cmap=COLOR_MAP, ax=ax_std, 
                    cbar=False, norm=lin_norm)
        
        ax_std.set_title(f"Standard Deviation")
        
        # Axis labeling
        for ax in [ax_mean, ax_std]:
            ax.set_ylabel("$p_{comm}$ (Y)" if j == 0 else "")
            ax.set_xlabel("$p_{task}$ (X)" if ax == ax_std else "")

    # --- 3. Add Colorbars ---
    cbar_ax_mean = fig.add_axes([0.93, 0.55, 0.015, 0.35])
    fig.colorbar(plt.cm.ScalarMappable(norm=log_norm, cmap=COLOR_MAP), 
                 cax=cbar_ax_mean, label='Mean Time (s)')
    
    cbar_ax_std = fig.add_axes([0.93, 0.1, 0.015, 0.35])
    fig.colorbar(plt.cm.ScalarMappable(norm=lin_norm, cmap=COLOR_MAP), 
                 cax=cbar_ax_std, label='Std Dev (s)')

    plt.subplots_adjust(top=0.88, right=0.9, hspace=0.4, wspace=0.3)
    fig.suptitle(f'Monte Carlo Results for N={n_to_plot} Agents (Inconsistency Spanning Columns)', fontsize=18)
    plt.show()

# Run
df = pd.read_csv("experiment_results.csv")
plot_dual_mesh_grids(df, n_to_plot=10) # Change to your desired N
