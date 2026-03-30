# Fast Task Decomposition for Multi-Agent Systems

This repository contains the implementation and experimental code for the paper : 

"A Reactive Redistribution Mechanism for STL Tasks in Multi-Agent
Systems Under Time-Varying Communication"

## Overview

This project implements a convex optimization-based approach for decomposing high-level tasks into realizable subtasks for multi-agent systems with communication constraints. The method efficiently handles both consistent (direct communication) and inconsistent (requiring detours) task allocations.

## Key Features

- **Convex Optimization Framework**: Formulates task decomposition as a tractable convex optimization problem
- **Communication-Aware Decomposition**: Respects agent communication constraints and ranges
- **Cycle-Based Feasibility**: Incorporates cycle basis constraints to ensure feasible task execution
- **Monte Carlo Benchmarking**: Comprehensive experimental framework for sensitivity analysis

## Installation

### Requirements

- Python ≥ 3.10
- Dependencies are automatically installed with the package

### Setup

```bash
# Install the project with all dependencies
pip install -e .
```

## Usage

### Running Experiments

To reproduce the results presented in the paper, run:

```bash
python examples/monte_carlo.py
```

This script will:
1. Run a Monte Carlo benchmark across different network topologies
2. Vary task connectivity, communication connectivity, and inconsistency ratios
3. Generate CSV results with execution times and optimization metrics
4. Produce publication-ready visualizations of the sensitivity analysis

#### Output

- **CSV Results**: Detailed metrics including solver runtime, optimization status, and cycle information
- **Visualizations**: Heatmaps and sensitivity analysis plots showing performance across parameter ranges

## Project Structure

```
├── src/
│   ├── graphs.py           # Task and communication graph generation
│   ├── solver.py           # Main decomposition solver
│   ├── systems.py          # System dynamics (Unicycle model)
│   └── __pycache__/
├── examples/
│   └── monte_carlo.py      # Experimental benchmark and visualization
├── README.md
├── pyproject.toml
└── main.py
```

## Citation

If you use this code in your research, please cite the associated paper.
