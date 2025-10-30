import dataclasses
import itertools
from pathlib import Path
from typing import Dict, List, Tuple

from aoa_runner import run_single_experiment, save_results_to_csv
from functions import FUNCTIONS
from dataclasses import dataclass


def run_experiments() -> None:
    results_dir = Path("experiments")
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "results.csv"

    for func_id, f_bounds in FUNCTIONS.items():
        f, bounds = f_bounds

        mus = [0.3, 0.5, 0.8]
        alphas = [3, 5, 7]
        n_iterations=1000
        for mu, alpha in itertools.product(mus, alphas):
            print(f"\n=== Running {func_id} | mu={mu} alpha={alpha} ===")

            summary = run_single_experiment(
                func=f,
                bounds=bounds,
                alpha=alpha,
                mu=mu,
                n_iterations=n_iterations,
                tag=func_id,
                output_dir="experiments",
            )

            row = {
                "function": func_id,
                "n_dimensions": 30,
                "n_agents": 100,
                "n_iterations": n_iterations,
                "lb": bounds[0],
                "ub": bounds[1],
                "alpha": alpha,
                "mu": mu,
                "best_fitness": summary.best_fitness,
                "time": summary.time_elapsed,
                "plot_path": summary.plot_path,
            }
            row = {k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in row.items()}

            save_results_to_csv([row], csv_path)

    print(f"\nAll experiments completed. Results saved to: {csv_path}")


if __name__ == "__main__":
    run_experiments()
