from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Dict, Optional

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


@dataclass
class DataConfig:
    task: str = "xray_pneumonia"  # or "mri_brain_tumor"

    # X-ray task root (expects train/val/test)
    xray_dir: str = r"data\raw\chest_xray"

    # MRI task root (expects Training/Testing)
    mri_train_dir: str = r"data\raw\Training"
    mri_test_dir: str = r"data\raw\Testing"
    mri_val_split: float = 0.15  # split from Training

    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2  # set 0 if Windows issues


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms


def make_datasets(cfg: DataConfig):
    train_tfms, eval_tfms = build_transforms(cfg.image_size)

    if cfg.task == "xray_pneumonia":
        base = Path(cfg.xray_dir)
        train_dir = base / "train"
        val_dir = base / "val"
        test_dir = base / "test"

        train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
        val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms)
        return train_ds, val_ds, test_ds

    if cfg.task == "mri_brain_tumor":
        train_root = Path(cfg.mri_train_dir)
        test_root = Path(cfg.mri_test_dir)

        # Two dataset objects so train/val can have different transforms
        train_full_train_tfm = datasets.ImageFolder(train_root, transform=train_tfms)
        train_full_eval_tfm = datasets.ImageFolder(train_root, transform=eval_tfms)

        test_ds = datasets.ImageFolder(test_root, transform=eval_tfms)

        n = len(train_full_train_tfm)
        n_val = int(n * cfg.mri_val_split)
        n_train = n - n_val

        g = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(range(n), [n_train, n_val], generator=g)

        # Build subsets using indices
        train_ds = torch.utils.data.Subset(train_full_train_tfm, list(train_subset))
        val_ds = torch.utils.data.Subset(train_full_eval_tfm, list(val_subset))

        return train_ds, val_ds, test_ds


    raise ValueError(f"Unknown task: {cfg.task}")


def make_loaders(cfg: DataConfig):
    train_ds, val_ds, test_ds = make_datasets(cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    # Get class mapping (works for ImageFolder or Subset(ImageFolder))
    base_ds = train_ds.dataset if hasattr(train_ds, "dataset") else train_ds
    class_to_idx = base_ds.class_to_idx
    meta: Dict[str, object] = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {v: k for k, v in class_to_idx.items()},
        "num_classes": len(class_to_idx),
        "task": cfg.task,
    }
    return train_loader, val_loader, test_loader, meta
