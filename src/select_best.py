"""Select the best validation run and export the deployable checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.flower_meta import (  # noqa: E402
    CLASS_CARE,
    CLASS_DESCRIPTIONS,
    CLASS_ORDER,
    CLASS_ZH,
)
from src.model import build_model, count_parameters  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_runs(runs_dir: Path) -> List[Dict]:
    runs = []
    for history_path in sorted(runs_dir.glob("*/history.json")):
        history = json.loads(history_path.read_text(encoding="utf-8"))
        run_dir = history_path.parent
        config_path = run_dir / "config.json"
        checkpoint_path = run_dir / "best_checkpoint.pth"
        # The training script writes the best state_dict to the configured path,
        # which is recorded in history.json. Copying it next to the history makes
        # run discovery independent of the external models/ directory.
        stored_checkpoint = Path(history.get("best_checkpoint", ""))
        if not stored_checkpoint.exists():
            stored_checkpoint = checkpoint_path
        if not stored_checkpoint.exists():
            print(f"Skip {run_dir.name}: checkpoint not found")
            continue
        run = {
            "run_name": run_dir.name,
            "history": history,
            "config": json.loads(config_path.read_text(encoding="utf-8")),
            "history_path": history_path,
            "run_dir": run_dir,
            "checkpoint": stored_checkpoint,
        }
        runs.append(run)
    return runs


def choose_best(runs: List[Dict]) -> Dict:
    if not runs:
        raise RuntimeError("No complete training runs found under runs/.")
    return sorted(
        runs,
        key=lambda run: (
            float(run["history"].get("best_val_f1", -1.0)),
            float(run["history"].get("best_val_accuracy", -1.0)),
            -int(run["history"].get("best_epoch", 0)),
        ),
        reverse=True,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/best_model.pth")
    parser.add_argument("--config-output", type=Path, default=PROJECT_ROOT / "models/model_config.json")
    parser.add_argument("--selection-report", type=Path, default=PROJECT_ROOT / "models/selection_report.json")
    args = parser.parse_args()

    runs = collect_runs(args.runs_dir)
    best = choose_best(runs)
    config = best["config"]
    history = best["history"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["checkpoint"], args.output)

    # Load once with the exact deployment architecture to fail fast on a broken checkpoint.
    model = build_model(
        arch=str(config["arch"]),
        num_classes=len(CLASS_ORDER),
        dropout=float(config.get("dropout", 0.3)),
        pretrained=False,
    )
    state = torch.load(args.output, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        sample_output = model(torch.zeros(1, 3, int(config.get("image_size", 224)), int(config.get("image_size", 224))))
    if sample_output.shape != (1, len(CLASS_ORDER)):
        raise RuntimeError(f"Unexpected model output shape: {tuple(sample_output.shape)}")

    model_config = {
        "model_name": "FlowerResNet18" if config["arch"] == "resnet18" else "SimpleFlowerCNN",
        "model_version": "1.0.0",
        "arch": config["arch"],
        "pretrained": bool(config.get("pretrained", False)),
        "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1"
        if config["arch"] == "resnet18" and config.get("pretrained")
        else None,
        "num_classes": len(CLASS_ORDER),
        "classes": CLASS_ORDER,
        "class_names_zh": {name: CLASS_ZH[name] for name in CLASS_ORDER},
        "class_descriptions": {name: CLASS_DESCRIPTIONS[name] for name in CLASS_ORDER},
        "class_care": {name: CLASS_CARE[name] for name in CLASS_ORDER},
        "image_size": int(config.get("image_size", 224)),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "dropout": float(config.get("dropout", 0.3)),
        "checkpoint": str(args.output.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if args.output.is_relative_to(PROJECT_ROOT)
        else str(args.output),
        "checkpoint_sha256": sha256_file(args.output),
        "total_parameters": int(count_parameters(model)),
        "run_name": best["run_name"],
        "best_epoch": int(history.get("best_epoch", 0)),
        "best_val_f1": float(history.get("best_val_f1", 0.0)),
        "best_val_accuracy": float(history.get("best_val_accuracy", 0.0)),
        "epochs": int(config.get("epochs", 0)),
        "batch_size": int(config.get("batch_size", 0)),
        "learning_rate": float(config.get("learning_rate", 0.0)),
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss",
        "label_smoothing": float(config.get("label_smoothing", 0.0)),
        "seed": int(config.get("seed", 42)),
        "class_order_note": "Alphabetical ImageFolder order enforced by data_utils.py",
    }
    args.config_output.write_text(json.dumps(model_config, ensure_ascii=False, indent=2), encoding="utf-8")

    selection_report = {
        "selected_run": best["run_name"],
        "selection_metric": "best validation macro-F1 (tie-break: validation accuracy)",
        "runs": [
            {
                "run_name": run["run_name"],
                "arch": run["config"].get("arch"),
                "pretrained": run["config"].get("pretrained"),
                "freeze_backbone": run["config"].get("freeze_backbone"),
                "learning_rate": run["config"].get("learning_rate"),
                "epochs": run["config"].get("epochs"),
                "best_epoch": run["history"].get("best_epoch"),
                "best_val_f1": run["history"].get("best_val_f1"),
                "best_val_accuracy": run["history"].get("best_val_accuracy"),
                "duration_seconds": run["history"].get("duration_seconds"),
            }
            for run in runs
        ],
    }
    args.selection_report.write_text(
        json.dumps(selection_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Selected {best['run_name']}: best_epoch={history.get('best_epoch')}, "
        f"val_f1={history.get('best_val_f1', 0.0):.4f}, "
        f"val_acc={history.get('best_val_accuracy', 0.0):.4f}"
    )
    print(f"Saved checkpoint: {args.output} ({args.output.stat().st_size / 1048576:.2f} MiB)")
    print(f"Saved config: {args.config_output}")
    print(f"Parameters: {model_config['total_parameters']:,}")


if __name__ == "__main__":
    main()
