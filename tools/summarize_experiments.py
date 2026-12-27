"""Aggregate the three real experiments into one table for reports and README."""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "E1": "e1_simplecnn_lr1e-3",
    "E2": "e2_resnet18_frozen_lr1e-3",
    "E3": "e3_resnet18_finetune_lr3e-4",
}


def main() -> None:
    rows = []
    for key, run_name in RUNS.items():
        history_path = PROJECT_ROOT / "runs" / run_name / "history.json"
        config_path = PROJECT_ROOT / "runs" / run_name / "config.json"
        metrics_path = PROJECT_ROOT / "artifacts/experiments" / run_name / "eval_metrics.json"
        if not history_path.exists() or not config_path.exists() or not metrics_path.exists():
            raise FileNotFoundError(f"Missing evidence for {run_name}")
        history = json.loads(history_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "experiment": key,
                "run_name": run_name,
                "arch": config["arch"],
                "pretrained": bool(config.get("pretrained")),
                "freeze_backbone": bool(config.get("freeze_backbone")),
                "epochs": config.get("epochs"),
                "image_size": config.get("image_size"),
                "batch_size": config.get("batch_size"),
                "learning_rate": config.get("learning_rate"),
                "total_parameters": config.get("total_parameters"),
                "best_epoch": history.get("best_epoch"),
                "best_val_accuracy": history.get("best_val_accuracy"),
                "best_val_f1": history.get("best_val_f1"),
                "test_accuracy": metrics.get("test_accuracy"),
                "test_top3_accuracy": metrics.get("test_top3_accuracy"),
                "test_macro_precision": metrics.get("test_macro_precision"),
                "test_macro_recall": metrics.get("test_macro_recall"),
                "test_macro_f1": metrics.get("test_macro_f1"),
                "duration_seconds": history.get("duration_seconds"),
            }
        )
    out_csv = PROJECT_ROOT / "artifacts/experiments_summary.csv"
    out_json = PROJECT_ROOT / "artifacts/experiments_summary.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(
            row["experiment"],
            row["run_name"],
            f"val_f1={row['best_val_f1']:.4f}",
            f"test_acc={row['test_accuracy']:.4f}",
            f"test_f1={row['test_macro_f1']:.4f}",
        )
    print("Wrote", out_csv, "and", out_json)


if __name__ == "__main__":
    main()
