import csv
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

from aoa_algo_v2 import AOA


@dataclass
class ExperimentSummary:
    best_fitness: float
    time_elapsed: float
    plot_path: str


def run_single_experiment(
    func: Callable[[np.ndarray], float],
    bounds: Tuple[float, float],
    alpha: float,
    mu: float,
    n_iterations: int,
    tag: str,
    output_dir: str,
) -> ExperimentSummary:
    # Prepare folder
    output_root = Path(output_dir)
    plots_dir = output_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    algo = AOA(
        func=func,
        n_agents=100,
        n_dimensions=30,
        bounds=bounds,
        alpha=alpha,
        mu=mu,
        n_iterations=n_iterations,
        seed=42
    )
    result = algo.run()

    plot_path = plots_dir / f"{tag}_a{alpha}_m{mu}.png"
    plt.figure(figsize=(8, 5), dpi=120)
    plt.plot(result.convergence_curve, label="f_best convergence", linewidth=2)
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("f_best")
    plt.title(f"AOA Convergence: {tag}")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    return ExperimentSummary(
        best_fitness=result.best_fitness,
        time_elapsed=result.time_elapsed,
        plot_path=str(plot_path),
    )


def save_results_to_csv(summary_rows: List[Dict[str, object]], csv_path: str) -> None:
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "function",
        "n_agents",
        "n_dimensions",
        "n_iterations",
        "lb",
        "ub",
        "alpha",
        "mu",
        "best_fitness",
        "time",
        "plot_path",
    ]

    write_header = not csv_file.exists()
    with csv_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
