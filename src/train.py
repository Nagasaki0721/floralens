"""Train a five-class flower classifier and write TensorBoard scalars."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_dataloaders,
    seed_worker,
)
from src.flower_meta import CLASS_ORDER  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_freeze(model: nn.Module, arch: str, freeze_backbone: bool) -> None:
    if not freeze_backbone:
        return
    if arch != "resnet18":
        raise ValueError("freeze_backbone is only supported for the ResNet18 architecture")
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.backbone.fc.parameters():
        parameter.requires_grad = True


def freeze_backbone_batchnorm(model: nn.Module, arch: str, freeze_backbone: bool) -> None:
    """Keep BatchNorm running statistics fixed while training only the head."""

    if not freeze_backbone or arch != "resnet18":
        return
    for name, module in model.backbone.named_modules():
        if not name.startswith("fc") and isinstance(module, nn.BatchNorm2d):
            module.eval()


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    arch: str = "",
    freeze_backbone: bool = False,
) -> Tuple[float, float, float, float]:
    training = optimizer is not None
    model.train(training)
    if training:
        freeze_backbone_batchnorm(model, arch, freeze_backbone)
    losses: List[float] = []
    targets: List[np.ndarray] = []
    predictions: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    max_norm=5.0,
                )
                optimizer.step()
        losses.append(float(loss.detach().cpu()) * images.size(0))
        targets.append(labels.detach().cpu().numpy())
        predictions.append(logits.argmax(dim=1).detach().cpu().numpy())

    target_array = np.concatenate(targets)
    prediction_array = np.concatenate(predictions)
    accuracy = float((target_array == prediction_array).mean())
    macro_f1 = float(f1_score(target_array, prediction_array, average="macro", zero_division=0))
    loss_value = sum(losses) / len(loader.dataset)
    return loss_value, accuracy, macro_f1, loss_value


def save_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--run-name", default=None, help="Override output run name")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing run directory")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.run_name:
        config["name"] = args.run_name

    run_name = str(config["name"])
    epochs = int(config["epochs"])
    arch = str(config["arch"]).lower()
    image_size = int(config.get("image_size", 224))
    batch_size = int(config.get("batch_size", 32))
    workers = int(config.get("workers", 4))
    seed = int(config.get("seed", 42))
    freeze_backbone = bool(config.get("freeze_backbone", False))
    dropout = float(config.get("dropout", 0.3))
    learning_rate = float(config["learning_rate"])
    weight_decay = float(config.get("weight_decay", 1e-4))
    label_smoothing = float(config.get("label_smoothing", 0.05))
    threads = int(config.get("threads", min(8, os.cpu_count() or 4)))

    torch.set_num_threads(threads)
    set_seed(seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    run_dir = args.runs_dir / run_name
    if run_dir.exists():
        if args.overwrite:
            import shutil

            shutil.rmtree(run_dir)
        else:
            raise FileExistsError(f"Run directory already exists: {run_dir}. Pass --overwrite to replace it.")
    run_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.output or (PROJECT_ROOT / "models/experiments" / f"{run_name}.pth")
    output_path = output_path if output_path.is_absolute() else PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    split_root = PROJECT_ROOT / "data/splits"
    train_loader, val_loader, _ = build_dataloaders(
        split_root=split_root,
        image_size=image_size,
        batch_size=batch_size,
        workers=workers,
        seed=seed,
        pin_memory=device.type == "cuda",
    )
    if train_loader.dataset.classes != CLASS_ORDER:
        raise ValueError("Training class order does not match the shared class metadata.")

    model = build_model(
        arch=arch,
        num_classes=len(CLASS_ORDER),
        dropout=dropout,
        pretrained=bool(config.get("pretrained", False)),
    ).to(device)
    configure_freeze(model, arch, freeze_backbone)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable parameters after freezing.")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=float(config.get("min_lr", 1e-6)),
    )

    effective_config = {
        **config,
        "run_name": run_name,
        "output": output_path.relative_to(PROJECT_ROOT).as_posix()
        if output_path.is_relative_to(PROJECT_ROOT)
        else str(output_path),
        "resolved_device": str(device),
        "class_order": CLASS_ORDER,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "trainable_parameters": int(sum(parameter.numel() for parameter in trainable_parameters)),
        "total_parameters": int(count_parameters(model)),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(__import__("torchvision").__version__),
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_json(run_dir / "config.json", effective_config)
    save_json(run_dir / "history.json", {"config": effective_config, "epochs": []})

    writer = SummaryWriter(log_dir=str(run_dir), flush_secs=10)
    writer.add_text(
        "Experiment/config",
        "```yaml\n" + yaml.safe_dump(effective_config, sort_keys=False, allow_unicode=True) + "```",
        0,
    )

    start_time = time.time()
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    history: Dict = {"config": effective_config, "epochs": []}

    print(
        f"Run {run_name}: arch={arch}, pretrained={config.get('pretrained', False)}, "
        f"freeze_backbone={freeze_backbone}, image={image_size}, batch={batch_size}, "
        f"epochs={epochs}, lr={learning_rate}, device={device}",
        flush=True,
    )
    print(f"Trainable parameters: {effective_config['trainable_parameters']:,}", flush=True)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc, train_f1, _ = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            arch=arch,
            freeze_backbone=freeze_backbone,
        )
        val_loss, val_acc, val_f1, _ = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            arch=arch,
        )
        scheduler.step()
        elapsed = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "train_f1": train_f1,
            "val_f1": val_f1,
            "elapsed_seconds": elapsed,
        }
        history["epochs"].append(record)
        history["duration_seconds"] = round(time.time() - start_time, 2)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("F1/train", train_f1, epoch)
        writer.add_scalar("F1/val", val_f1, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.flush()

        improved = (val_f1 > best_val_f1 + 1e-9) or (
            abs(val_f1 - best_val_f1) <= 1e-9 and val_acc > best_val_acc + 1e-9
        )
        if improved:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                output_path,
            )
            history["best_epoch"] = best_epoch
            history["best_val_f1"] = best_val_f1
            history["best_val_accuracy"] = best_val_acc
            history["best_checkpoint"] = str(output_path)
            save_json(run_dir / "history.json", history)
            marker = " *best*"
        else:
            marker = ""
            save_json(run_dir / "history.json", history)

        print(
            f"[{run_name}] epoch {epoch:02d}/{epochs:02d} "
            f"loss {train_loss:.4f}/{val_loss:.4f} "
            f"acc {train_acc:.4f}/{val_acc:.4f} f1 {train_f1:.4f}/{val_f1:.4f} "
            f"lr {current_lr:.2e} {elapsed:.1f}s{marker}",
            flush=True,
        )

    history["duration_seconds"] = round(time.time() - start_time, 2)
    history["best_epoch"] = best_epoch
    history["best_val_f1"] = best_val_f1
    history["best_val_accuracy"] = best_val_acc
    history["best_checkpoint"] = str(output_path)
    history["finished_at"] = datetime.now().isoformat(timespec="seconds")
    save_json(run_dir / "history.json", history)
    writer.add_text(
        "Experiment/summary",
        f"Best epoch: {best_epoch}\nBest validation macro-F1: {best_val_f1:.4f}\n"
        f"Best validation accuracy: {best_val_acc:.4f}\nDuration: {history['duration_seconds']}s",
        epochs,
    )
    writer.close()
    print(
        f"Finished {run_name}: best_epoch={best_epoch}, "
        f"best_val_f1={best_val_f1:.4f}, best_val_acc={best_val_acc:.4f}, "
        f"duration={history['duration_seconds']}s, checkpoint={output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
