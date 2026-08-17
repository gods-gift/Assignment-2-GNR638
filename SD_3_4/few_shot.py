"""
scenario_4_3_fewshot.py
GNR638 Assignment-2 | Section 4.3 — Few-Shot Learning Analysis
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch

from utils import (
    set_seed, MODEL_CONFIGS,
    build_model, build_loaders,
    train_model, print_model_efficiency,
)

# ==============================================================
# CONFIG
# ==============================================================

CONFIG = {
    "data_root": "/data1/souradeepd/DL_Vikings/Assignment2_Representation_Transfer_Learning/SD_3_4/train_data",
    "models": ["resnet50", "densenet121", "efficientnet_b0"],
    "seed": 42,
    "epochs": 20,
    "lr": 1e-4,
    "batch_size": 32,
    "num_workers": 4,
    "val_split": 0.2,
    "patience": 5,
    "output_dir": "results/4_3",
}

FRACTIONS = {
    "100%": 1.00,
    " 20%": 0.20,
    "  5%": 0.05,
}

# ==============================================================
# TRAIN ONE REGIME
# ==============================================================

def run_regime(model_name, fraction, num_classes, cfg, device):

    img_size = MODEL_CONFIGS[model_name]["img_size"]
    set_seed(cfg["seed"])

    train_loader, val_loader, _ = build_loaders(
        data_root=cfg["data_root"],
        img_size=img_size,
        fraction=fraction,
        val_split=cfg["val_split"],
        seed=cfg["seed"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )

    model = build_model(model_name, num_classes, pretrained=True, freeze_backbone=False)
    model = model.to(device)

    frac_tag = f"{int(fraction*100)}pct"
    ckpt_path = os.path.join(cfg["output_dir"], f"{model_name}_{frac_tag}_best.pth")

    print(
        f"\n▶ {model_name} | {fraction*100:5.1f}% data "
        f"| train={len(train_loader.dataset):,} val={len(val_loader.dataset):,}"
    )

    history = train_model(
        model,
        train_loader,
        val_loader,
        cfg["epochs"],
        cfg["lr"],
        device,
        ckpt_path=ckpt_path,
        patience=cfg["patience"],
    )

    model.eval()

    best_val_acc = max(history["val_acc"])
    last_train_acc = history["train_acc"][-1]
    last_val_acc = history["val_acc"][-1]

    return {
        "best_val_acc": best_val_acc,
        "last_train_acc": last_train_acc,
        "last_val_acc": last_val_acc,
        "train_val_gap": last_train_acc - last_val_acc,
        "history": history,
    }


# ==============================================================
# PLOTTING
# ==============================================================

def plot_convergence(model_name, regime_results, out_dir):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"100%": "steelblue", " 20%": "darkorange", "  5%": "green"}

    for label, res in regime_results.items():
        h = res["history"]

        axes[0].plot(h["train_loss"], label=label.strip(), color=colors[label])
        axes[1].plot(h["val_acc"], label=label.strip(), color=colors[label])

    titles = [
        f"{model_name} — Training Loss vs Epoch",
        f"{model_name} — Val Accuracy vs Epoch",
    ]

    ylabels = ["Loss", "Accuracy"]

    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(title="Data fraction")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    path = os.path.join(out_dir, f"{model_name}_convergence.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")

    print("Saved →", path)


def plot_train_val_gap(model_name, regime_results, out_dir):

    labels = [k.strip() for k in regime_results]
    gaps = [v["train_val_gap"] for v in regime_results.values()]
    colors = ["steelblue", "darkorange", "green"]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(labels, gaps, color=colors, edgecolor="black", width=0.5)

    ax.bar_label(bars, fmt="%.4f", padding=3)

    ax.axhline(0, color="red", linestyle="--")

    ax.set_title(f"{model_name} — Train–Val Accuracy Gap")
    ax.set_xlabel("Data Fraction")
    ax.set_ylabel("Train Acc − Val Acc")

    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    path = os.path.join(out_dir, f"{model_name}_train_val_gap.png")

    plt.savefig(path, dpi=150)
    plt.close("all")

    print("Saved →", path)


def plot_summary_accuracy(all_results, models, out_dir):

    fraction_keys = list(FRACTIONS.keys())

    x = np.arange(len(models))
    width = 0.25

    colors = ["steelblue", "darkorange", "green"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (fkey, color) in enumerate(zip(fraction_keys, colors)):

        accs = [all_results[m][fkey]["best_val_acc"] for m in models]

        bars = ax.bar(
            x + i * width,
            accs,
            width,
            label=fkey.strip(),
            color=color,
            edgecolor="black",
        )

        ax.bar_label(bars, fmt="%.3f")

    ax.set_title("Few-Shot Analysis — Best Val Accuracy")

    ax.set_xlabel("Model")
    ax.set_ylabel("Best Validation Accuracy")

    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=15)

    ax.legend(title="Data fraction")

    ax.set_ylim(0, 1.05)

    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    path = os.path.join(out_dir, "summary_accuracy.png")

    plt.savefig(path, dpi=150)
    plt.close("all")

    print("Saved →", path)


def plot_relative_drop(all_results, models, out_dir):

    drops = []

    for m in models:

        acc100 = all_results[m]["100%"]["best_val_acc"]
        acc5 = all_results[m]["  5%"]["best_val_acc"]

        drop = (acc100 - acc5) / max(acc100, 1e-8)

        drops.append(drop)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(models, drops, color="tomato", edgecolor="black")

    ax.bar_label(bars, fmt="%.4f")

    ax.set_title("Relative Performance Drop")

    ax.set_ylabel("(Acc100 − Acc5) / Acc100")

    ax.set_ylim(0, 1)

    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    path = os.path.join(out_dir, "relative_performance_drop.png")

    plt.savefig(path, dpi=150)
    plt.close("all")

    print("Saved →", path)


# ==============================================================
# SUMMARY TABLE
# ==============================================================

def build_summary_table(all_results, models, out_dir):

    rows = []

    for m in models:

        acc100 = float(all_results[m]["100%"]["best_val_acc"])
        acc20  = float(all_results[m][" 20%"]["best_val_acc"])
        acc5   = float(all_results[m]["  5%"]["best_val_acc"])

        gap100 = float(all_results[m]["100%"]["train_val_gap"])
        gap5   = float(all_results[m]["  5%"]["train_val_gap"])

        delta = (acc100 - acc5) / max(acc100, 1e-8)

        rows.append({
            "Model": m,
            "Acc_100": acc100,
            "Acc_20": acc20,
            "Acc_5": acc5,
            "Relative_Drop": delta,
            "Gap_100": gap100,
            "Gap_5": gap5,
        })

    # -------------------------------------------------------
    # TRY PANDAS CSV
    # -------------------------------------------------------

    try:

        df = pd.DataFrame(rows)

        print("\nFew-Shot Summary\n")
        print(df)

        csv_path = os.path.join(out_dir, "fewshot_summary.csv")
        df.to_csv(csv_path, index=False)

        print("Saved →", csv_path)

        return df

    except Exception as e:

        print("\n⚠ Pandas failed:", e)

    # -------------------------------------------------------
    # FALLBACK JSON
    # -------------------------------------------------------

    try:

        json_path = os.path.join(out_dir, "fewshot_summary.json")

        with open(json_path, "w") as f:
            json.dump(rows, f, indent=2)

        print("Saved fallback JSON →", json_path)

        return rows

    except Exception as e:

        print("\n⚠ JSON failed:", e)

    # -------------------------------------------------------
    # LAST RESORT TXT
    # -------------------------------------------------------

    txt_path = os.path.join(out_dir, "fewshot_summary.txt")

    with open(txt_path, "w") as f:

        for r in rows:
            line = ", ".join(f"{k}:{v}" for k, v in r.items())
            f.write(line + "\n")

    print("Saved fallback TXT →", txt_path)

    return rows


# ==============================================================
# MAIN
# ==============================================================

def main():

    cfg = CONFIG

    os.makedirs(cfg["output_dir"], exist_ok=True)

    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\nFew-Shot Learning Analysis")

    _, _, num_classes = build_loaders(
        cfg["data_root"],
        224,
        fraction=1.0,
        val_split=cfg["val_split"],
        seed=cfg["seed"],
        batch_size=1,
        num_workers=0,
    )

    all_results = {}

    for model_name in cfg["models"]:

        img_size = MODEL_CONFIGS[model_name]["img_size"]

        all_results[model_name] = {}

        tmp = build_model(model_name, num_classes, pretrained=False)

        print_model_efficiency(tmp, model_name, img_size)

        del tmp

        for label, frac in FRACTIONS.items():

            res = run_regime(model_name, frac, num_classes, cfg, device)

            all_results[model_name][label] = res

        plot_convergence(model_name, all_results[model_name], cfg["output_dir"])
        plot_train_val_gap(model_name, all_results[model_name], cfg["output_dir"])

    plot_summary_accuracy(all_results, cfg["models"], cfg["output_dir"])
    plot_relative_drop(all_results, cfg["models"], cfg["output_dir"])

    build_summary_table(all_results, cfg["models"], cfg["output_dir"])

    json_path = os.path.join(cfg["output_dir"], "fewshot_results.json")

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nResults saved →", json_path)


if __name__ == "__main__":
    main()