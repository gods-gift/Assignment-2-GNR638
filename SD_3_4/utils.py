"""
utils.py — Shared utilities for GNR638 Assignment 2
Sections 4.3 (Few-Shot) and 4.4 (Corruption Robustness)

Fix: replaced transforms.ToTensor() with
     PILToTensor() + ConvertImageDtype(torch.float32)
     to avoid the numpy 2.x / torchvision incompatibility:
       TypeError: expected np.ndarray (got numpy.ndarray)
"""

import os
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms
import timm


# ── Reproducibility ────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Backbone registry ──────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    "resnet50":        {"timm_name": "resnet50",        "img_size": 224},
    "inception_v3":    {"timm_name": "inception_v3",    "img_size": 299},
    "densenet121":     {"timm_name": "densenet121",      "img_size": 224},
    "efficientnet_b0": {"timm_name": "efficientnet_b0", "img_size": 224},
    "convnext_tiny":   {"timm_name": "convnext_tiny",   "img_size": 224},
}


# ── Transforms  (PILToTensor avoids numpy-2.x / ToTensor crash) ───────────────

def get_train_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.PILToTensor(),                              # uint8 HWC→CHW
        transforms.ConvertImageDtype(torch.float32),           # [0, 1]
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


def get_val_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.PILToTensor(),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


# ── Dataset wrapper ────────────────────────────────────────────────────────────

class TransformSubset(Dataset):
    """
    Holds a list of (file_path, label) pairs and applies a transform.
    Loads images fresh from disk each call — no ToTensor dependency.
    """
    def __init__(self, samples: list, transform: transforms.Compose):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        # Open as PIL RGB — stays PIL until PILToTensor inside the transform
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Runtime train / val split ──────────────────────────────────────────────────

def build_loaders(
    data_root:   str,
    img_size:    int,
    fraction:    float = 1.0,
    val_split:   float = 0.2,
    seed:        int   = 42,
    batch_size:  int   = 32,
    num_workers: int   = 4,
):
    """
    Loads AID from data_root (flat image-folder, no train/val sub-dirs).

    Steps
    -----
    1. Discover all samples via ImageFolder (no transform needed).
    2. Stratified-subsample `fraction` of each class.
    3. Stratified-split into train / val.
    4. Wrap with TransformSubset (augmented train, clean val).

    Returns
    -------
    train_loader, val_loader, num_classes
    """
    set_seed(seed)

    ref_ds      = datasets.ImageFolder(data_root)
    num_classes = len(ref_ds.classes)
    all_samples = ref_ds.samples                    # list[(path, label)]
    targets     = np.array([s[1] for s in all_samples])

    # ── stratified fraction ────────────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    kept: list[int] = []
    for cls in np.unique(targets):
        idx    = np.where(targets == cls)[0].tolist()
        n_keep = max(1, int(len(idx) * fraction))
        kept.extend(rng.choice(idx, size=n_keep, replace=False).tolist())

    kept_samples = [all_samples[i] for i in kept]
    kept_targets = np.array([s[1] for s in kept_samples])

    # ── stratified train / val split ──────────────────────────────────────────
    rng2 = np.random.default_rng(seed + 1)
    train_samples, val_samples = [], []
    for cls in np.unique(kept_targets):
        pos = np.where(kept_targets == cls)[0].tolist()
        rng2.shuffle(pos)
        n_val = max(1, int(len(pos) * val_split))
        val_samples.extend([kept_samples[p] for p in pos[:n_val]])
        train_samples.extend([kept_samples[p] for p in pos[n_val:]])

    train_ds = TransformSubset(train_samples, get_train_transform(img_size))
    val_ds   = TransformSubset(val_samples,   get_val_transform(img_size))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True,  num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,   batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    print(f"    Split  →  train: {len(train_ds):,}  |  val: {len(val_ds):,}  "
          f"|  classes: {num_classes}  (fraction={fraction*100:.0f}%)")

    return train_loader, val_loader, num_classes


def build_val_samples(data_root: str, val_split: float, seed: int) -> list:
    """
    Returns the same val sample list as build_loaders(fraction=1.0).
    Used by 4.4 so corruption evaluation is on the identical held-out set.
    """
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
    return val


# ── Model builder ──────────────────────────────────────────────────────────────

def build_model(
    model_name:      str,
    num_classes:     int,
    pretrained:      bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    cfg   = MODEL_CONFIGS[model_name]
    model = timm.create_model(
        cfg["timm_name"], pretrained=pretrained, num_classes=num_classes
    )
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not any(k in name for k in ("classifier", "fc", "head")):
                param.requires_grad = False
    return model


# ── Efficiency metrics ─────────────────────────────────────────────────────────

def print_model_efficiency(model: nn.Module, model_name: str, img_size: int):
    print(f"\n{'='*60}")
    print(f"  Efficiency — {model_name}")
    print(f"{'='*60}")
    total  = sum(p.numel() for p in model.parameters())
    trainp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {trainp:,}")

    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(
            model, (3, img_size, img_size),
            as_strings=True, print_per_layer_stat=False, verbose=False,
        )
        print(f"  MACs (ptflops)   : {macs}")
    except Exception as e:
        print(f"  MACs (ptflops)   : n/a ({e})")

    try:
        from thop import profile
        flops, _ = profile(
            model, inputs=(torch.randn(1, 3, img_size, img_size),), verbose=False
        )
        print(f"  FLOPs (thop)     : {flops/1e9:.3f} GFLOPs")
    except Exception as e:
        print(f"  FLOPs (thop)     : n/a ({e})")

    print(f"{'='*60}\n")


# ── Training / evaluation loops ────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


# ── Early stopping ─────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Monitors val_loss and stops training when it stops improving.

    Parameters
    ----------
    patience  : epochs to wait after last improvement before stopping
    min_delta : minimum change to count as an improvement
    ckpt_path : if given, saves the best model weights here
    """
    def __init__(self, patience: int = 5, min_delta: float = 1e-4,
                 ckpt_path: str = None):
        self.patience   = patience
        self.min_delta  = min_delta
        self.ckpt_path  = ckpt_path
        self.best_loss  = float("inf")
        self.best_acc   = 0.0
        self.counter    = 0
        self.stopped_epoch = 0

    def step(self, val_loss: float, val_acc: float,
             model: nn.Module, epoch: int) -> bool:
        """
        Call once per epoch.
        Returns True if training should stop, False otherwise.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_acc   = val_acc
            self.counter    = 0
            # Save best weights
            if self.ckpt_path:
                os.makedirs(os.path.dirname(self.ckpt_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), self.ckpt_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped_epoch = epoch
                return True     # stop
        return False            # continue


# ── Training loop ──────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader,
                num_epochs: int, lr: float, device,
                ckpt_path: str = None,
                patience:  int = 5):
    """
    Full training loop with early stopping and best-model checkpointing.

    Parameters
    ----------
    ckpt_path : path to save the best model (.pth).
                If None, best weights are kept in memory only.
    patience  : early-stopping patience (epochs without val_loss improvement).

    Returns
    -------
    history : dict with train_loss / train_acc / val_loss / val_acc lists
    """
    criterion    = nn.CrossEntropyLoss()
    optimizer    = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )
    early_stop   = EarlyStopping(patience=patience, ckpt_path=ckpt_path)
    best_state   = None          # in-memory fallback when ckpt_path is None
    history      = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        # Track best weights in memory (used when no ckpt_path given)
        if va_loss < early_stop.best_loss + early_stop.min_delta or best_state is None:
            if ckpt_path is None:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        stop = early_stop.step(va_loss, va_acc, model, epoch)

        tag = "  ← best" if early_stop.counter == 0 else \
              f"  (no improve {early_stop.counter}/{early_stop.patience})"
        print(f"    Epoch {epoch:03d}/{num_epochs}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}{tag}")

        if stop:
            print(f"    ✋ Early stopping at epoch {epoch} "
                  f"(best val_loss={early_stop.best_loss:.4f}  "
                  f"best val_acc={early_stop.best_acc:.4f})")
            break

    # Restore best weights so the returned model is the best checkpoint
    if ckpt_path and os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"    ✓ Best weights restored from {ckpt_path}")
    elif best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"    ✓ Best weights restored from memory")

    return history