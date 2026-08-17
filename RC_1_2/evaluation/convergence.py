"""
convergence.py
==============
Cross-strategy comparison plots generated AFTER all four experiments finish.

Called by run_comparison.py once all per-strategy metric JSON files exist.

Produces two plots per model:

1. Convergence stability  — training loss vs epoch for all 4 strategies
   on a single axes (shows how smoothly / quickly each converges).

2. Accuracy vs % unfrozen — bar chart with one bar per strategy, showing
   final best val_acc against the fraction of parameters trained.
"""

import json
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


STRATEGIES = ["linear_probe", "last_block_ft", "selective_ft", "full_ft"]

STRATEGY_LABELS = {
    "linear_probe":  "Linear Probe",
    "last_block_ft": "Last Block FT",
    "selective_ft":  "Selective FT (~20%)",
    "full_ft":       "Full FT",
}

STRATEGY_COLORS = {
    "linear_probe":  "#4C72B0",
    "last_block_ft": "#DD8452",
    "selective_ft":  "#55A868",
    "full_ft":       "#C44E52",
}


def _load(metrics_dir: str, strategy: str, model_name: str):
    path = os.path.join(metrics_dir, strategy, f"{model_name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def plot_convergence_comparison(metrics_dir: str, model_name: str, output_dir: str):
    """
    Training loss vs epoch for all strategies on one axes.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    any_plotted = False
    for strat in STRATEGIES:
        data = _load(metrics_dir, strat, model_name)
        if data is None:
            continue
        epochs = [h["epoch"] + 1 for h in data["history"]]
        losses = [h["train_loss"] for h in data["history"]]
        ax.plot(epochs, losses,
                label=STRATEGY_LABELS[strat],
                color=STRATEGY_COLORS[strat],
                linewidth=1.8, marker="o", markersize=3)
        any_plotted = True

    if not any_plotted:
        plt.close()
        return

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title(f"{model_name}  —  Convergence Stability Comparison")
    ax.legend(framealpha=0.9)
    ax.grid(linestyle="--", alpha=0.35)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()
    out = os.path.join(output_dir, "plots", "comparison")
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, f"{model_name}_convergence_comparison.png"), dpi=120)
    plt.close()


def plot_accuracy_vs_unfrozen(metrics_dir: str, model_name: str, output_dir: str):
    """
    Bar chart: best val_acc (y) vs percentage of unfrozen parameters (x-label).
    Each bar represents one strategy.
    """
    bar_data = []   # list of (label, pct_unfrozen, best_val_acc, color)

    for strat in STRATEGIES:
        data = _load(metrics_dir, strat, model_name)
        if data is None:
            continue
        pct  = data.get("param_stats", {}).get("pct_unfrozen", None)
        best = max(h["val_acc"] for h in data["history"])
        bar_data.append((
            STRATEGY_LABELS[strat],
            pct,
            best,
            STRATEGY_COLORS[strat],
        ))

    if not bar_data:
        return

    labels   = [f"{d[0]}\n({d[1]:.1f}% params)" if d[1] is not None
                else d[0] for d in bar_data]
    accs     = [d[2] for d in bar_data]
    colors   = [d[3] for d in bar_data]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, accs, color=colors, edgecolor="white", width=0.55)

    # Annotate each bar with its value
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{acc:.3f}",
                ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Best Validation Accuracy")
    ax.set_ylim(0, min(1.05, max(accs) + 0.08))
    ax.set_title(f"{model_name}  —  Val Accuracy vs % Unfrozen Parameters")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    plt.tight_layout()
    out = os.path.join(output_dir, "plots", "comparison")
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, f"{model_name}_accuracy_vs_unfrozen.png"), dpi=120)
    plt.close()