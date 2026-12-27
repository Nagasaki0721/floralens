"""Data loading and preprocessing shared by training and evaluation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.flower_meta import CLASS_ORDER

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform(image_size: int = 224) -> transforms.Compose:
    """Augmentation used only while fitting the model."""

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(12),
            transforms.ColorJitter(
                brightness=0.18,
                contrast=0.18,
                saturation=0.15,
                hue=0.03,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic preprocessing used for validation, testing, and inference."""

    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_datasets(split_root: str | Path, image_size: int = 224) -> Tuple[datasets.ImageFolder, ...]:
    split_root = Path(split_root)
    train_set = datasets.ImageFolder(split_root / "train", transform=train_transform(image_size))
    val_set = datasets.ImageFolder(split_root / "val", transform=eval_transform(image_size))
    test_set = datasets.ImageFolder(split_root / "test", transform=eval_transform(image_size))

    for name, dataset in (("train", train_set), ("val", val_set), ("test", test_set)):
        if dataset.classes != CLASS_ORDER:
            raise ValueError(
                f"Unexpected class order in {name} split: {dataset.classes}; expected {CLASS_ORDER}"
            )
    return train_set, val_set, test_set


def build_dataloaders(
    split_root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    workers: int = 4,
    seed: int = 42,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_set, val_set, test_set = build_datasets(split_root, image_size=image_size)
    generator = torch.Generator()
    generator.manual_seed(seed)

    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        persistent_workers=workers > 0,
    )
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=generator,
        drop_last=False,
        **common,
    )
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader
