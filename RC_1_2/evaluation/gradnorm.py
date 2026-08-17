"""
gradnorm.py
===========
Two plots for gradient norm analysis:

1. Heatmap  — rows = layers, cols = epochs, cell = mean L2 norm
   Shows how gradients evolve over training per layer.

2. Bar chart — per-layer gradient norm at the FINAL (or best) epoch.
   Useful for quickly spotting vanishing/exploding gradients.
"""

import os
from tkinter.font import names
from unittest.util import _shorten
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


def _layer_sort_key(name: str):
    """
    Convert layer path to sortable tuple:
    'layer4.2.conv3.weight' -> ('layer',4,2,'conv',3)
    """

    parts = name.split(".")
    key = []

    for p in parts:
        if p.isdigit():
            key.append(int(p))
        else:
            # split letters and digits
            text = ""
            num = ""
            for c in p:
                if c.isdigit():
                    num += c
                else:
                    text += c
            key.append(text)
            if num:
                key.append(int(num))

    return tuple(key)


def plot_grad_norm_heatmap(history: list, model_name: str,
                           output_dir: str, stage: str):
    """
    Gradient norm heatmap: layers (y-axis) × epochs (x-axis).
    Layers with zero norm in every epoch are omitted.
    """
    if not history:
        return

    # Collect ordered unique layer names from all epochs
    layers = set()

    for h in history:
        layers.update(h.get("grad_norms", {}).keys())

    layer_order = sorted(layers, key=_layer_sort_key)

    if not layer_order:
        return

    epochs  = [h["epoch"] + 1 for h in history]
    matrix  = np.zeros((len(layer_order), len(epochs)))

    for col, h in enumerate(history):
        norms = h.get("grad_norms", {})
        for row, name in enumerate(layer_order):
            matrix[row, col] = norms.get(name, 0.0)

    # Drop rows that are always zero (frozen layers that never got a grad)
    active_mask = matrix.max(axis=1) > 0
    matrix      = matrix[active_mask]
    labels      = [n for n, a in zip(layer_order, active_mask) if a]

    if matrix.size == 0:
        return

    fig_h = max(4, len(labels) * 0.28)
    fig_w = max(6, len(epochs) * 0.55)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(matrix, aspect="auto", cmap="magma",
                   interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Gradient L2 Norm")

    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels(epochs, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Layer")
    ax.set_title(f"{model_name}  [{stage}]  —  Gradient Norm Heatmap")

    plt.tight_layout()
    out = os.path.join(output_dir, "plots", stage)
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, f"{model_name}_gradnorm_heatmap.png"), dpi=120)
    plt.close()


def plot_grad_norm_bar(history: list, model_name: str,
                       output_dir: str, stage: str):
    """
    Bar chart of per-layer gradient L2 norms at the final training epoch.
    Only layers with a non-zero norm are shown (i.e. trainable layers).
    """
    if not history:
        return

    final_norms = history[-1].get("grad_norms", {})
    active      = {k: v for k, v in final_norms.items() if v > 0}

    if not active:
        return

    names = sorted(active.keys(), key=_layer_sort_key)
    values = [active[n] for n in names]
    labels = names # could apply _shorten here if desired, but may lose clarity for some layers
    
    fig_w = max(8, len(names) * 0.28)
    fig, ax = plt.subplots(figsize=(fig_w, 5))

    bars = ax.bar(range(len(names)), values, color="steelblue", edgecolor="white")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=6)
    ax.set_ylabel("Gradient L2 Norm (epoch mean)")
    ax.set_title(
        f"{model_name}  [{stage}]  —  Per-Layer Gradient Norms  (final epoch)"
    )
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out = os.path.join(output_dir, "plots", stage)
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, f"{model_name}_gradnorm_bar.png"), dpi=120)
    plt.close()