from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from .transforms import get_transforms
import torch

def get_dataloaders(config):
    path = config["dataset"]["path"]
    img_size = config["dataset"]["img_size"]
    batch_size = config["dataset"]["batch_size"]
    num_workers = config["dataset"]["num_workers"]
    val_split = config["dataset"]["val_split"]
    seed = config["seed"]

    train_tf, val_tf = get_transforms(img_size)

    dataset_for_split = ImageFolder(root=path)

    total_size = len(dataset_for_split)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_size, generator=generator)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = ImageFolder(root=path, transform=train_tf)
    val_dataset = ImageFolder(root=path, transform=val_tf)

    train_subset = Subset(train_dataset, train_indices) # type: ignore
    val_subset = Subset(val_dataset, val_indices) # type: ignore

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"Dataset loaded: {train_size} train | {val_size} val")

    return train_loader, val_loader