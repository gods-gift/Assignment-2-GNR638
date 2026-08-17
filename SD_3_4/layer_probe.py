import os
import sys
import json
import time
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import timm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from utils import set_seed, build_loaders, get_val_transform

CONFIG = {
    "data_root":   "train_data",
    "output_dir":  "results/layer_probe",

    "models":      ["resnet50", "densenet121", "efficientnet_b0"],
    "seed":        42,
    "val_split":   0.2,
    "batch_size":  64,
    "num_workers": 4,

    "pca_samples_per_class": 30,   # 30 × 30 = 900 samples total

    "probe_max_iter":  1000,
    "probe_C":         1.0,        # inverse regularisation strength
    "probe_solver":    "saga",     # handles multiclass natively
}


LAYER_REGISTRY = {
    "resnet50": {
        0: {
            "label": "Stem",
            "note":  "Conv1 7×7 + BN + ReLU + MaxPool. "
                     "Detects raw edges, colour blobs. 64-ch, 56×56.",
        },
        1: {
            "label": "Layer-1 (C2)",
            "note":  "3 × Bottleneck residual blocks. Low-level "
                     "textures and local edges. 256-ch, 56×56.",
        },
        2: {
            "label": "Layer-2 (C3)",
            "note":  "4 × Bottleneck. Stride-2 downsampling. "
                     "Mid-level patterns and object parts. 512-ch, 28×28.",
        },
        3: {
            "label": "Layer-3 (C4)",
            "note":  "6 × Bottleneck. Stride-2. High-level part "
                     "combinations. 1024-ch, 14×14.",
        },
        4: {
            "label": "Layer-4 (C5)",
            "note":  "3 × Bottleneck. Stride-2. Semantic bottleneck; "
                     "class-discriminative activations. 2048-ch, 7×7.",
        },
    },


    "densenet121": {
        0: {
            "label": "DenseBlock-1",
            "note":  "6 dense layers + transition conv. Low-level "
                     "colour / gradient responses. 256-ch, 28×28.",
        },
        1: {
            "label": "DenseBlock-2",
            "note":  "12 dense layers + transition conv. Textures "
                     "and simple shapes. 512-ch, 14×14.",
        },
        2: {
            "label": "DenseBlock-3",
            "note":  "24 dense layers + transition conv. Mid-to-high "
                     "level part detectors. 1024-ch, 7×7.",
        },
        3: {
            "label": "DenseBlock-4",
            "note":  "16 dense layers; no transition. Final semantic "
                     "features before global pool. 1024-ch, 7×7.",
        },
    },

    "efficientnet_b0": {
        0: {
            "label": "MBConv-S1",
            "note":  "First MBConv group (stride-1, expand-ratio=1). "
                     "Earliest trainable features; low-level edges. 16-ch, 112×112.",
        },
        1: {
            "label": "MBConv-S2",
            "note":  "MBConv-6 with stride-2 downsampling. "
                     "Simple textures and gradients. 24-ch, 56×56.",
        },
        2: {
            "label": "MBConv-S3",
            "note":  "Depthwise MBConv-6, stride-2, SE attention. "
                     "Mid-level shapes and local object parts. 40-ch, 28×28.",
        },
        3: {
            "label": "MBConv-S4",
            "note":  "MBConv-6 groups, stride-2. High-level "
                     "semantics with squeeze-and-excitation. ~112-ch, 14×14.",
        },
        4: {
            "label": "MBConv-S5",
            "note":  "Final MBConv groups before conv_head. Deepest "
                     "compact semantic representation. ~320-ch, 7×7.",
        },
    },
}


class ValDataset(Dataset):
    def __init__(self, samples: list, img_size: int = 224):
        self.samples   = samples
        self.transform = get_val_transform(img_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def build_val_samples(data_root: str, val_split: float, seed: int) -> list:
    ref_ds  = datasets.ImageFolder(data_root)
    samples = ref_ds.samples
    targets = np.array([s[1] for s in samples])

    rng = np.random.default_rng(seed + 1)         
    val: list = []
    for cls in np.unique(targets):
        idx = np.where(targets == cls)[0].tolist()
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_split))
        val.extend([samples[i] for i in idx[:n_val]])
    return val, ref_ds.classes


def select_pca_subset(val_samples: list, n_per_class: int, seed: int) -> list:
    rng = np.random.default_rng(seed + 99)      

    by_class: dict = defaultdict(list)
    for path, label in val_samples:
        by_class[label].append((path, label))

    subset = []
    for cls in sorted(by_class.keys()):
        pool = by_class[cls]
        n    = min(n_per_class, len(pool))
        chosen = rng.choice(len(pool), size=n, replace=False)
        subset.extend([pool[i] for i in chosen])

    return subset

class FeatureExtractor:
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device     = device
        self.feat_model = timm.create_model(
            model_name, pretrained=True, features_only=True
        ).to(device).eval()
        dummy        = torch.zeros(1, 3, 224, 224).to(device)
        with torch.no_grad():
            dummy_outs = self.feat_model(dummy)
        self.stage_shapes = [tuple(o.shape[1:]) for o in dummy_outs]
        self.n_stages      = len(dummy_outs)

        del dummy, dummy_outs

    @torch.no_grad()
    def extract(self, loader: DataLoader) -> tuple[dict, np.ndarray]:
        stage_buffers = defaultdict(list)
        label_buf     = []

        for imgs, lbls in loader:
            imgs = imgs.to(self.device)
            outs = self.feat_model(imgs)          # list of (B, C, H, W) or (B, C)
            for idx, fm in enumerate(outs):
                if fm.dim() == 4:
                    pooled = fm.mean(dim=[2, 3]).cpu().numpy()
                elif fm.dim() == 3:
                    pooled = fm.mean(dim=2).cpu().numpy()
                else:
                    pooled = fm.cpu().numpy()
                stage_buffers[idx].append(pooled)
            label_buf.append(lbls.numpy())

        feats  = {idx: np.concatenate(v, axis=0) for idx, v in stage_buffers.items()}
        labels = np.concatenate(label_buf, axis=0)
        return feats, labels

def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    C:       float = 1.0,
    max_iter: int  = 1000,
    solver:  str   = "saga",
) -> dict:

    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_va_sc = scaler.transform(X_val)

    clf = LogisticRegression(
    C=C,
    max_iter=max_iter,
    solver=solver,
    n_jobs=-1,
    random_state=42,
)
    clf.fit(X_tr_sc, y_train)

    val_acc   = accuracy_score(y_val,   clf.predict(X_va_sc))
    train_acc = accuracy_score(y_train, clf.predict(X_tr_sc))

    return {"val_acc": val_acc, "train_acc": train_acc,
            "clf": clf, "scaler": scaler}

def compute_norm_stats(feats: np.ndarray) -> dict:
    norms = np.linalg.norm(feats, axis=1)
    return {
        "mean":   float(norms.mean()),
        "std":    float(norms.std()),
        "min":    float(norms.min()),
        "max":    float(norms.max()),
        "median": float(np.median(norms)),
    }

PALETTE = plt.cm.tab10.colors         

def _stage_labels(model_name: str, n_stages: int) -> list[str]:
    registry = LAYER_REGISTRY.get(model_name, {})
    return [registry.get(i, {}).get("label", f"Stage-{i}") for i in range(n_stages)]

def plot_accuracy_vs_depth(all_probe_results: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    markers = ["o", "s", "^"]
    for (model_name, res), marker in zip(all_probe_results.items(), markers):
        stages    = sorted(res.keys())
        val_accs  = [res[s]["val_acc"] for s in stages]
        labels    = _stage_labels(model_name, len(stages))

        ax.plot(labels, val_accs, marker=marker, linewidth=2.0,
                markersize=8, label=model_name)
        for lbl, acc in zip(labels, val_accs):
            ax.annotate(f"{acc:.3f}", (lbl, acc),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7)

    ax.set_title("Linear Probe — Validation Accuracy vs Network Depth",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Layer / Stage", fontsize=11)
    ax.set_ylabel("Validation Accuracy", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    path = os.path.join(out_dir, "val_acc_vs_depth.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {path}")

def plot_feature_norm_stats(all_norm_stats: dict, out_dir: str):
    model_names = list(all_norm_stats.keys())
    n_models    = len(model_names)

    # find max stages across models
    max_stages = max(len(v) for v in all_norm_stats.values())

    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), sharey=False)
    if n_models == 1:
        axes = [axes]

    for ax, model_name in zip(axes, model_names):
        stats  = all_norm_stats[model_name]
        stages = sorted(stats.keys())
        labels = _stage_labels(model_name, len(stages))

        means = [stats[s]["mean"]   for s in stages]
        stds  = [stats[s]["std"]    for s in stages]
        medians = [stats[s]["median"] for s in stages]

        x = np.arange(len(stages))

        bars = ax.bar(x, means, yerr=stds, capsize=5,
                      color=[PALETTE[i % 10] for i in range(len(stages))],
                      edgecolor="black", alpha=0.85)

        for xi, med in zip(x, medians):
            ax.hlines(med, xi - 0.4, xi + 0.4,
                      colors="black", linewidths=1.5, linestyles="--")

        ax.set_title(f"{model_name}\nFeature L2 Norm (mean ± std)",
                     fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("L2 Norm", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(stds) * 0.05,
                    f"{m:.1f}", ha="center", va="bottom", fontsize=7)

    from matplotlib.lines import Line2D
    fig.legend(
        handles=[Line2D([0], [0], color="black", linestyle="--", linewidth=1.5)],
        labels=["Median"],
        loc="upper right", fontsize=9
    )

    plt.suptitle("Feature L2 Norm Statistics Across Depth", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(out_dir, "feature_norm_stats.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {path}")


def _make_pca_scatter(ax, coords: np.ndarray, labels: np.ndarray,
                      title: str, n_classes: int):
    cmap   = plt.cm.get_cmap("tab20", n_classes)
    sc     = ax.scatter(coords[:, 0], coords[:, 1],
                        c=labels, cmap=cmap,
                        vmin=0, vmax=n_classes - 1,
                        s=10, alpha=0.75, linewidths=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("PC-1", fontsize=8)
    ax.set_ylabel("PC-2", fontsize=8)
    ax.tick_params(labelsize=7)
    return sc


def plot_pca_grid(model_name: str,
                  stage_feats: dict,
                  labels: np.ndarray,
                  n_classes: int,
                  out_dir: str):
    stages = sorted(stage_feats.keys())
    n      = len(stages)
    ncols  = min(n, 3)
    nrows  = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5.5 * ncols, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)       # flatten for indexing

    stage_labels = _stage_labels(model_name, n)

    sc_ref = None
    for ax, stage_idx, stage_lbl in zip(axes, stages, stage_labels):
        feats = stage_feats[stage_idx]

        pca    = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(feats)
        var_r  = pca.explained_variance_ratio_

        title  = (f"{stage_lbl}\n"
                  f"PC1 {var_r[0]*100:.1f}%  PC2 {var_r[1]*100:.1f}%")

        sc_ref = _make_pca_scatter(ax, coords, labels, title, n_classes)

    for ax in axes[n:]:
        ax.set_visible(False)

    cbar = fig.colorbar(sc_ref, ax=axes[:n].tolist(),
                        orientation="vertical",
                        fraction=0.015, pad=0.04)
    cbar.set_label("Class index", fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle(f"{model_name} — PCA Across Layers  "
                 f"(30 classes × 30 samples = 900 pts)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(out_dir, f"pca_grid_{model_name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved → {path}")


def plot_pca_individual(model_name: str,
                        stage_idx: int,
                        stage_label: str,
                        feats: np.ndarray,
                        labels: np.ndarray,
                        n_classes: int,
                        out_dir: str):
    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(feats)
    var_r  = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = _make_pca_scatter(
        ax, coords, labels,
        f"{model_name} | {stage_label}\n"
        f"PC1={var_r[0]*100:.1f}%  PC2={var_r[1]*100:.1f}%",
        n_classes
    )
    plt.colorbar(sc, ax=ax, label="Class")
    plt.tight_layout()

    fname = f"pca_{model_name}_{stage_label.replace(' ', '_').replace('/', '-')}.png"
    path  = os.path.join(out_dir, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")

def write_layer_doc(out_dir: str, all_info: dict):
    lines = ["=" * 70,
             "LAYER SELECTION DOCUMENTATION",
             "GNR638 Assignment-2 | Layer-Wise Feature Probing",
             "=" * 70, ""]

    for model_name, info in all_info.items():
        lines.append(f"MODEL: {model_name}")
        lines.append("-" * 70)
        registry = LAYER_REGISTRY.get(model_name, {})
        for idx, shape in enumerate(info["stage_shapes"]):
            label = registry.get(idx, {}).get("label", f"Stage-{idx}")
            note  = registry.get(idx, {}).get("note",  "—")
            c     = shape[0]
            h     = shape[1] if len(shape) > 1 else "—"
            w     = shape[2] if len(shape) > 2 else "—"
            lines.append(f"  [{idx}] {label}")
            lines.append(f"       Output shape (C, H, W) : {c} × {h} × {w}")
            lines.append(f"       After GAP dim           : {c}")
            lines.append(f"       Architecture note       : {note}")
            lines.append("")
        lines.append("")

    path = os.path.join(out_dir, "layer_selection_doc.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved → {path}")

def main():
    t_start = time.time()

    cfg = CONFIG
    os.makedirs(cfg["output_dir"], exist_ok=True)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(" Layer-Wise Feature Probing")
    print(f"{'='*65}")
    print(f"  Device  : {device}")
    print(f"  Models  : {cfg['models']}")
    print(f"  Output  : {cfg['output_dir']}\n")

    print("[1/5] Building validation split …")
    val_samples, class_names = build_val_samples(
        cfg["data_root"], cfg["val_split"], cfg["seed"]
    )
    num_classes = len(class_names)
    print(f"      Val samples : {len(val_samples)}  |  Classes : {num_classes}")
    train_loader, _, _ = build_loaders(
        data_root   = cfg["data_root"],
        img_size    = 224,
        fraction    = 1.0,
        val_split   = cfg["val_split"],
        seed        = cfg["seed"],
        batch_size  = cfg["batch_size"],
        num_workers = cfg["num_workers"],
    )
    train_samples = train_loader.dataset.samples

    print("[2/5] Selecting fixed PCA subset …")
    pca_subset = select_pca_subset(
        val_samples,
        n_per_class = cfg["pca_samples_per_class"],
        seed        = cfg["seed"],
    )
    pca_labels = np.array([lbl for _, lbl in pca_subset])
    print(f"      PCA subset  : {len(pca_subset)} samples  "
          f"({len(set(pca_labels))} classes × "
          f"{cfg['pca_samples_per_class']} samples)")

    all_probe_results = {}
    all_norm_stats    = {}
    doc_info          = {}

    for model_name in cfg["models"]:
        print(f"\n{'─'*65}")
        print(f"  Model: {model_name}")
        print(f"{'─'*65}")

        extractor = FeatureExtractor(model_name, device)
        n_stages  = extractor.n_stages
        doc_info[model_name] = {"stage_shapes": extractor.stage_shapes}

        print(f"  Stages found : {n_stages}")
        for si, sh in enumerate(extractor.stage_shapes):
            lbl = LAYER_REGISTRY.get(model_name, {}).get(si, {}).get("label", f"Stage-{si}")
            print(f"    [{si}] {lbl:22s}  shape={sh}")

        print("  Extracting train features …")
        tr_ds     = ValDataset(train_samples, img_size=224)
        tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"],
                               shuffle=False, num_workers=cfg["num_workers"],
                               pin_memory=device.type == "cuda")
        tr_feats, tr_labels = extractor.extract(tr_loader)

        print("  Extracting val   features …")
        va_ds     = ValDataset(val_samples, img_size=224)
        va_loader = DataLoader(va_ds, batch_size=cfg["batch_size"],
                               shuffle=False, num_workers=cfg["num_workers"],
                               pin_memory=device.type == "cuda")
        va_feats, va_labels = extractor.extract(va_loader)

        print("  Extracting PCA-subset features …")
        pca_ds     = ValDataset(pca_subset, img_size=224)
        pca_loader = DataLoader(pca_ds, batch_size=cfg["batch_size"],
                                shuffle=False, num_workers=cfg["num_workers"],
                                pin_memory=device.type == "cuda")
        pca_feats_dict, _ = extractor.extract(pca_loader)

        del extractor
        torch.cuda.empty_cache() if device.type == "cuda" else None

        print("  Training linear probes …")
        probe_results = {}
        norm_stats    = {}

        for stage_idx in range(n_stages):
            lbl = LAYER_REGISTRY.get(model_name, {}).get(stage_idx, {}).get(
                "label", f"Stage-{stage_idx}"
            )
            X_tr = tr_feats[stage_idx]
            X_va = va_feats[stage_idx]

            # linear probe
            res = train_linear_probe(
                X_tr, tr_labels,
                X_va, va_labels,
                C        = cfg["probe_C"],
                max_iter = cfg["probe_max_iter"],
                solver   = cfg["probe_solver"],
            )
            probe_results[stage_idx] = {
                "val_acc":   res["val_acc"],
                "train_acc": res["train_acc"],
                "label":     lbl,
                "dim":       X_va.shape[1],
            }

            norm_stats[stage_idx] = compute_norm_stats(X_va)

            print(f"    [{stage_idx}] {lbl:22s}  "
                  f"val_acc={res['val_acc']:.4f}  "
                  f"train_acc={res['train_acc']:.4f}  "
                  f"dim={X_va.shape[1]:5d}  "
                  f"norm_mean={norm_stats[stage_idx]['mean']:.2f}")

            plot_pca_individual(
                model_name, stage_idx, lbl,
                pca_feats_dict[stage_idx], pca_labels,
                num_classes, cfg["output_dir"]
            )

        all_probe_results[model_name] = probe_results
        all_norm_stats[model_name]    = norm_stats

        print("  Plotting PCA grid …")
        plot_pca_grid(
            model_name, pca_feats_dict, pca_labels,
            num_classes, cfg["output_dir"]
        )

    print(f"\n[4/5] Generating summary plots …")
    plot_accuracy_vs_depth(all_probe_results, cfg["output_dir"])
    plot_feature_norm_stats(all_norm_stats,   cfg["output_dir"])
    print(f"\n[5/5] Saving results and documentation …")

    clean_results = {}
    for model_name, stages in all_probe_results.items():
        clean_results[model_name] = {}
        for si, v in stages.items():
            clean_results[model_name][str(si)] = {
                k: val for k, val in v.items() if k not in ("clf", "scaler")
            }

    json_path = os.path.join(cfg["output_dir"], "probe_results.json")
    with open(json_path, "w") as f:
        json.dump(
            {"probe": clean_results, "norm_stats": {
                m: {str(k): v for k, v in s.items()}
                for m, s in all_norm_stats.items()
            }},
            f, indent=2
        )
    print(f"  Saved → {json_path}")

    write_layer_doc(cfg["output_dir"], doc_info)

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"  All done in {elapsed:.1f}s")
    print(f"  Results in : {cfg['output_dir']}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()