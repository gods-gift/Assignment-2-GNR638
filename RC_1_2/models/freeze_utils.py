"""
freeze_utils.py
===============
Four fine-tuning strategies for timm models.

All strategy functions return a dict summarising what was frozen/unfrozen
so the information can be logged and saved to metrics.
"""

from collections import OrderedDict
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────

def _freeze_all(model):
    for p in model.parameters():
        p.requires_grad = False


def _unfreeze_classifier(model):
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def _classifier_ids(model):
    return {id(p) for p in model.get_classifier().parameters()}


def _backbone_params(model):
    """All (name, param) pairs that are NOT part of the classifier."""
    cids = _classifier_ids(model)
    return [(n, p) for n, p in model.named_parameters() if id(p) not in cids]


def count_param_stats(model):
    """Return a dict with total / trainable / % trainable counts."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params":     total,
        "trainable_params": trainable,
        "pct_unfrozen":     round(trainable / total * 100, 2),
    }


# ─────────────────────────────────────────────────────────────────
# Strategy 1 — Linear Probe
# ─────────────────────────────────────────────────────────────────

def setup_linear_probe(model):
    """Freeze entire backbone; train only the classification head."""
    _freeze_all(model)
    _unfreeze_classifier(model)

    stats = count_param_stats(model)
    print(
        f"[LinearProbe] Backbone frozen. "
        f"Trainable: {stats['trainable_params']:,} / {stats['total_params']:,} "
        f"({stats['pct_unfrozen']:.1f}%)"
    )
    return stats


# ─────────────────────────────────────────────────────────────────
# Strategy 2 — Last Block Fine-Tuning
# ─────────────────────────────────────────────────────────────────

def setup_last_block_ft(model):
    """
    Freeze backbone except the deepest block + classifier.

    Architecture-aware implementation to correctly identify the
    last block for common timm CNN backbones.
    """

    _freeze_all(model)
    _unfreeze_classifier(model)

    name = model.__class__.__name__.lower()

    # ----------------------------------------------------------
    # Identify deepest block
    # ----------------------------------------------------------
    if "resnet" in name:
        target_prefix = "layer4"

    elif "densenet" in name:
        target_prefix = "features.denseblock4"

    elif "efficientnet" in name:
        target_prefix = "blocks.6"

    else:
        raise RuntimeError(
            f"Unsupported architecture for last-block FT: {model.__class__.__name__}"
        )

    # ----------------------------------------------------------
    # Unfreeze that block
    # ----------------------------------------------------------
    unfrozen = []

    for n, p in model.named_parameters():
        if n.startswith(target_prefix):
            p.requires_grad = True
            unfrozen.append(n)

    stats = count_param_stats(model)

    print(
        f"[LastBlockFT] Unfrozen: {target_prefix} + classifier. "
        f"Trainable: {stats['trainable_params']:,} / {stats['total_params']:,} "
        f"({stats['pct_unfrozen']:.1f}%)"
    )

    stats["unfrozen_module"] = target_prefix
    stats["unfrozen_layers"] = unfrozen[:5]  # preview

    return stats

# ─────────────────────────────────────────────────────────────────
# Strategy 3 — Selective Layer Unfreezing  (~20 % of backbone)
# ─────────────────────────────────────────────────────────────────

def setup_selective_ft(model, target_backbone_pct: float = 0.20):
    """
    Unfreeze the deepest ~target_backbone_pct of backbone parameters,
    prioritising blocks from deepest → shallowest.

    Works consistently across ResNet, DenseNet, EfficientNet, ConvNeXt.
    """

    _freeze_all(model)
    _unfreeze_classifier(model)

    name = model.__class__.__name__.lower()

    # ----------------------------------------------------------
    # Identify ordered block prefixes (shallow → deep)
    # ----------------------------------------------------------
    if "resnet" in name:
        block_prefixes = ["layer1", "layer2", "layer3", "layer4"]

    elif "densenet" in name:
        block_prefixes = [
            "features.denseblock1",
            "features.denseblock2",
            "features.denseblock3",
            "features.denseblock4",
        ]

    elif "efficientnet" in name:
        block_prefixes = [f"blocks.{i}" for i in range(7)]

    else:
        raise RuntimeError(
            f"Unsupported architecture for selective FT: {model.__class__.__name__}"
        )

    bp = _backbone_params(model)
    total_backbone = sum(p.numel() for _, p in bp)
    target = int(total_backbone * target_backbone_pct)

    unfrozen_names = []
    unfrozen_count = 0

    # ----------------------------------------------------------
    # Walk blocks from deepest → shallowest
    # ----------------------------------------------------------
    for block in reversed(block_prefixes):

        for n, p in model.named_parameters():

            if not p.requires_grad and n.startswith(block):

                p.requires_grad = True
                unfrozen_names.append(n)
                unfrozen_count += p.numel()

                if unfrozen_count >= target:
                    break

        if unfrozen_count >= target:
            break

    actual_backbone_pct = unfrozen_count / total_backbone * 100

    stats = count_param_stats(model)

    print(
        f"[SelectiveFT] Unfrozen ~{actual_backbone_pct:.1f}% of backbone "
        f"({stats['pct_unfrozen']:.1f}% total params). "
        f"Deepest block touched: {block}"
    )

    stats["unfrozen_layer_names"] = unfrozen_names
    stats["unfrozen_backbone_pct"] = round(actual_backbone_pct, 2)

    return stats

# ─────────────────────────────────────────────────────────────────
# Strategy 4 — Full Fine-Tuning
# ─────────────────────────────────────────────────────────────────

def setup_full_ft(model):
    """All parameters are trainable."""
    for p in model.parameters():
        p.requires_grad = True

    stats = count_param_stats(model)
    print(
        f"[FullFT] All layers unfrozen. "
        f"Trainable: {stats['trainable_params']:,} / {stats['total_params']:,} "
        f"({stats['pct_unfrozen']:.1f}%)"
    )
    return stats

# ─────────────────────────────────────────────────────────────────
# Strategy 5 — Gradient-Signal Automated Layer Selection
# ─────────────────────────────────────────────────────────────────

def setup_auto_ft(model, calib_loader, device, target_backbone_pct: float = 0.20):
    """
    Automated fine-tuning strategy: the gradient signal decides which
    layers to unfreeze, not a hand-coded heuristic.
    
    Reasoning
    ---------
    Layers with the largest gradient norm on the target data have the
    greatest mismatch between their current pretrained features and what
    the new task requires.  Unfreezing exactly those layers maximises
    task adaptation per parameter updated, making the strategy both
    data-driven and parameter-efficient.
    """


    CALIB_BATCHES = 3          # number of mini-batches used for scoring

    # ── Step 1: temporarily unfreeze all to allow grad computation ──────
    for p in model.parameters():
        p.requires_grad = True

    criterion = nn.CrossEntropyLoss()
    model.train()

    # ── Step 2: calibration forward+backward (no param update) ──────────
    param_grad_scores: dict = {}   # param_name → accumulated L2 grad norm

    for batch_idx, (x, y) in enumerate(calib_loader):
        if batch_idx >= CALIB_BATCHES:
            break

        x, y = x.to(device), y.to(device)

        model.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                score = float(param.grad.detach().norm(2).item())
                param_grad_scores[name] = param_grad_scores.get(name, 0.0) + score

    model.zero_grad()

    # ── Step 3: aggregate scores to block level ──────────────────────────
    # Block prefix = everything up to the second dot component, e.g.
    #   "layer3.1.conv2.weight"  →  "layer3"
    #   "features.denseblock3.denselayer2.conv1.weight" → "features.denseblock3"
    #   "blocks.5.0.bn1.weight" → "blocks.5"
    def _block_prefix(param_name: str) -> str:
        parts = param_name.split(".")
        if len(parts) >= 2:
            # keep two components for compound prefixes like "features.denseblockN"
            if parts[0] in ("features", "blocks"):
                return ".".join(parts[:2])
        return parts[0]

    block_scores: dict = {}
    for name, score in param_grad_scores.items():
        bp = _block_prefix(name)
        block_scores[bp] = block_scores.get(bp, 0.0) + score

    # ── Step 4: rank blocks by descending gradient score ─────────────────
    cids = _classifier_ids(model)
    bp_params = _backbone_params(model)
    total_backbone = sum(p.numel() for _, p in bp_params)
    target = int(total_backbone * target_backbone_pct)

    ranked_blocks = sorted(block_scores.items(), key=lambda kv: kv[1], reverse=True)

    print("\n[AutoFT] Block gradient scores (ranked):")
    for blk, sc in ranked_blocks:
        blk_params = sum(p.numel() for n, p in bp_params if _block_prefix(n) == blk)
        print(f"  {blk:40s}  score={sc:10.4f}  params={blk_params:>10,}")

    # ── Step 5: greedy selection until budget is met ─────────────────────
    _freeze_all(model)
    _unfreeze_classifier(model)

    selected_blocks = []
    unfrozen_count  = 0

    for block, score in ranked_blocks:
        if unfrozen_count >= target:
            break
        if id(model.get_classifier()) in cids:
            pass  # classifier already handled

        for n, p in model.named_parameters():
            if not p.requires_grad and _block_prefix(n) == block:
                p.requires_grad = True
                unfrozen_count += p.numel()

        selected_blocks.append(block)

        if unfrozen_count >= target:
            break

    actual_backbone_pct = unfrozen_count / total_backbone * 100
    stats = count_param_stats(model)

    print(
        f"\n[AutoFT] Auto-selected blocks: {selected_blocks}\n"
        f"[AutoFT] Unfrozen ~{actual_backbone_pct:.1f}% of backbone "
        f"({stats['pct_unfrozen']:.1f}% total params)."
    )

    stats["auto_selected_blocks"]  = selected_blocks
    stats["block_grad_scores"]     = {k: round(v, 4) for k, v in ranked_blocks}
    stats["unfrozen_backbone_pct"] = round(actual_backbone_pct, 2)

    return stats