"""
finetune_runner.py
==================
Single unified training loop shared by all four fine-tuning strategies.

Each experiment script:
  1. Builds the model
  2. Calls the appropriate setup_*() function from freeze_utils
  3. Calls run_finetune() from here

This guarantees a perfectly identical training procedure across strategies
so that results are strictly comparable (same lr, weight_decay, epochs,
early-stopping settings, AMP configuration).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from training.trainer import validate
from training.early_stopping import EarlyStopping
from training.grad_tracker import snapshot_grad_norms, average_grad_norms


def run_finetune(model, train_loader, val_loader, config, device, stage: str):
    """
    Parameters
    ----------
    model        : timm model (freeze strategy already applied by caller)
    train_loader : training DataLoader
    val_loader   : validation DataLoader
    config       : full config dict loaded from config.yaml
    device       : torch.device
    stage        : one of  'linear_probe' | 'last_block_ft' |
                           'selective_ft' | 'full_ft'

    Returns
    -------
    model   : model with best-epoch weights restored
    history : list of per-epoch dicts containing loss, accuracy, grad norms
    """

    epochs    = config["training"]["full_epochs"]
    patience  = config["training"].get("early_stopping_patience", 5)
    min_delta = config["training"].get("early_stopping_min_delta", 1e-4)

    criterion = nn.CrossEntropyLoss()

    # ── Optimiser: same for ALL strategies (fair comparison) ─────────────
    # Cast to float explicitly — PyYAML parses scientific notation (e.g. 1e-4)
    # as a string in some versions, which causes a TypeError in Adam.
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )

    scaler        = GradScaler()
    early_stopper = EarlyStopping(patience=patience, min_delta=min_delta, verbose=True)

    history = []

    print(f"\n[{stage}] Starting training  |  "
          f"epochs={epochs}  lr={config['training']['lr']}  "
          f"patience={patience}\n")

    epoch_bar = tqdm(range(epochs), desc=f"[{stage}]")

    for epoch in epoch_bar:

        # ── Training pass ─────────────────────────────────────────────────
        model.train()

        correct      = 0
        total        = 0
        running_loss = 0.0
        batch_norms  = []      # collect per-batch grad norm snapshots

        batch_bar = tqdm(train_loader, leave=False,
                         desc=f"Epoch {epoch + 1}/{epochs}")

        for x, y in batch_bar:

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast():
                out  = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()

            # Unscale before reading grad norms so values are at real scale
            scaler.unscale_(optimizer)
            batch_norms.append(snapshot_grad_norms(model))

            scaler.step(optimizer)
            scaler.update()

            preds         = out.argmax(1)
            correct      += (preds == y).sum().item()
            total        += y.size(0)
            running_loss += loss.item()

            batch_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_acc  = correct / total
        train_loss = running_loss / len(train_loader)

        # ── Validation pass ───────────────────────────────────────────────
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # ── Gradient norm statistics (epoch average) ──────────────────────
        epoch_grad_norms = average_grad_norms(batch_norms)

        epoch_bar.set_postfix(
            train_acc=f"{train_acc:.4f}",
            val_acc=f"{val_acc:.4f}",
            val_loss=f"{val_loss:.4f}",
        )

        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "train_acc":  train_acc,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
            "grad_norms": epoch_grad_norms,   # {layer_name: avg_l2_norm}
        })

        # ── Early stopping ─────────────────────────────────────────────────
        if early_stopper.step(val_loss, model):
            print(f"\n[EarlyStopping] Triggered at epoch {epoch + 1}. Stopping.")
            break

    # Restore the checkpoint that had the best val_loss
    early_stopper.restore_best_weights(model)

    best_epoch = min(history, key=lambda h: h["val_loss"])["epoch"] + 1
    print(f"\n[{stage}] Done  |  Best epoch: {best_epoch}  "
          f"|  Early stopped: {early_stopper.triggered}")

    return model, history