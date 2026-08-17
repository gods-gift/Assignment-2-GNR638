"""
run_comparison.py
=================
Run AFTER all four experiment scripts have finished.

Reads the saved per-strategy metrics JSON files and generates two
cross-strategy comparison plots for every model:

  1. plots/comparison/<model>_convergence_comparison.png
     Training loss vs epoch for all 4 strategies on the same axes.
     Shows convergence speed and stability.

  2. plots/comparison/<model>_accuracy_vs_unfrozen.png
     Bar chart of best validation accuracy vs % of unfrozen parameters.
     Directly answers "how much does unfreezing more layers help?"
"""

from utils.io import load_config
from evaluation.convergence import (
    plot_convergence_comparison,
    plot_accuracy_vs_unfrozen,
)


def main():
    config      = load_config("configs/config.yaml")
    metrics_dir = f'{config["output_dir"]}/metrics'
    output_dir  = config["output_dir"]

    print("Generating cross-strategy comparison plots...\n")

    for model_name in config["models"]:
        print(f"  [{model_name}]")

        plot_convergence_comparison(metrics_dir, model_name, output_dir)
        print(f"    ✓ convergence_comparison.png")

        plot_accuracy_vs_unfrozen(metrics_dir, model_name, output_dir)
        print(f"    ✓ accuracy_vs_unfrozen.png")

    print(f"\nSaved to: {output_dir}/plots/comparison/")


if __name__ == "__main__":
    main()
