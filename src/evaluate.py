"""Evaluate a saved checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import eval_transform  # noqa: E402
from src.flower_meta import CLASS_ORDER, CLASS_ZH  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402


def configure_chinese_font() -> None:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
            name = font_manager.FontProperties(fname=candidate).get_name()
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def image_label(item: Dict) -> str:
    return f"{CLASS_ZH[item['true']]} / {item['true']}"


def plot_confusion_matrix(matrix: np.ndarray, labels: List[str], target: Path) -> None:
    configure_chinese_font()
    fig, ax = plt.subplots(figsize=(7.3, 6.0), dpi=180)
    im = ax.imshow(matrix, interpolation="nearest", cmap="YlGn")
    ax.set_title("测试集混淆矩阵（最佳模型）", fontsize=14, color="#23412c", pad=14)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    ticks = [f"{CLASS_ZH[name]}\n{name}" for name in labels]
    ax.set_xticks(range(len(labels)), ticks, rotation=0, fontsize=9)
    ax.set_yticks(range(len(labels)), ticks, fontsize=9)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    threshold = matrix.max() / 2 if matrix.size else 1
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if value > threshold else "#263b2b",
                fontweight="bold" if row == col else "normal",
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
    colorbar.ax.set_ylabel("样本数", fontsize=9)
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_cases(items: List[Dict], target: Path, wrong: bool = False) -> None:
    configure_chinese_font()
    count = len(items)
    if count == 0:
        return
    # The report inserts these two figures at roughly 16 cm and 9 cm respectively.
    # Building the figure at the target physical width keeps the caption text legible.
    width_inches = 6.3 if count >= 4 else 3.7
    fig, axes = plt.subplots(1, count, figsize=(width_inches, 2.25), dpi=220)
    if count == 1:
        axes = [axes]
    for ax, item in zip(axes, items):
        with Image.open(item["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            patch = ImageOps.fit(image, (360, 360), Image.Resampling.LANCZOS)
        ax.imshow(patch)
        ax.axis("off")
        if wrong:
            caption = f"{CLASS_ZH[item['true']]} → {CLASS_ZH[item['pred']]} · p={item['confidence']:.2f}"
            color = "#a03c2d"
        else:
            caption = f"{CLASS_ZH[item['true']]} · p={item['confidence']:.2f}"
            color = "#294c35"
        ax.set_title(caption, fontsize=9.3, color=color, pad=4)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.88, bottom=0.02, wspace=0.1)
    fig.savefig(target, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def benchmark_latency(
    model: torch.nn.Module,
    samples: List[tuple],
    transform,
    device: torch.device,
    warmup: int = 5,
    repeats: int = 2,
    limit: int = 30,
) -> Dict:
    selected = samples[:limit]
    for path, _ in samples[:warmup]:
        with Image.open(path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            model(tensor)

    times: List[float] = []
    for repeat in range(repeats):
        for path, _ in selected:
            with Image.open(path) as image:
                image = image.convert("RGB")
            started = time.perf_counter()
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.inference_mode():
                model(tensor)
            times.append((time.perf_counter() - started) * 1000.0)
    times_array = np.asarray(times)
    return {
        "device": str(device),
        "num_images": len(selected),
        "repeats": repeats,
        "warmup": warmup,
        "mean_ms": round(float(times_array.mean()), 2),
        "median_ms": round(float(np.median(times_array)), 2),
        "p95_ms": round(float(np.percentile(times_array, 95)), 2),
        "note": "batch size=1; preprocessing (resize/center-crop/normalize) + forward; image decode excluded",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--label", default="")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    arch = str(config["arch"]).lower()
    image_size = int(config.get("image_size", 224))
    dropout = float(config.get("dropout", 0.3))
    num_classes = int(config.get("num_classes", len(CLASS_ORDER)))
    if num_classes != len(CLASS_ORDER):
        raise ValueError("Model config num_classes does not match the five-class project.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.set_num_threads(int(config.get("threads", 8)))

    test_root = PROJECT_ROOT / "data/splits/test"
    test_set = datasets.ImageFolder(test_root, transform=eval_transform(image_size))
    if test_set.classes != CLASS_ORDER:
        raise ValueError(f"Unexpected test classes: {test_set.classes}")
    test_loader = DataLoader(
        test_set,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_model(
        arch=arch,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=False,
    )
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    all_targets: List[int] = []
    all_predictions: List[int] = []
    all_confidences: List[float] = []
    all_top3: List[List[Dict]] = []
    all_top3_indices: List[List[int]] = []
    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            confidences, indices = torch.topk(probabilities, k=min(3, num_classes), dim=1)
            all_targets.extend(labels.tolist())
            all_predictions.extend(indices[:, 0].cpu().tolist())
            all_confidences.extend(confidences[:, 0].cpu().tolist())
            for row_conf, row_idx in zip(confidences.cpu().tolist(), indices.cpu().tolist()):
                all_top3.append(
                    [
                        {
                            "class": CLASS_ORDER[index],
                            "label_zh": CLASS_ZH[CLASS_ORDER[index]],
                            "score": round(float(score), 6),
                        }
                        for score, index in zip(row_conf, row_idx)
                    ]
                )
                all_top3_indices.append(row_idx)

    y_true = np.asarray(all_targets)
    y_pred = np.asarray(all_predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    accuracy = float((y_true == y_pred).mean())
    macro_precision = float(precision.mean())
    macro_recall = float(recall.mean())
    macro_f1 = float(f1.mean())
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    top3_hits = sum(
        1 for target, top3 in zip(y_true, all_top3_indices) if int(target) in top3
    )
    top3_accuracy = float(top3_hits / len(y_true))

    per_class = []
    for index, class_name in enumerate(CLASS_ORDER):
        per_class.append(
            {
                "class": class_name,
                "label_zh": CLASS_ZH[class_name],
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
        )

    test_samples = test_set.samples
    records = []
    for index, (path, class_index) in enumerate(test_samples):
        predicted_index = int(all_predictions[index])
        records.append(
            {
                "filename": Path(path).name,
                "path": path,
                "true": CLASS_ORDER[int(class_index)],
                "true_index": int(class_index),
                "pred": CLASS_ORDER[predicted_index],
                "pred_index": predicted_index,
                "confidence": float(all_confidences[index]),
                "top3": all_top3[index],
                "correct": int(class_index) == predicted_index,
            }
        )

    manifest_path = PROJECT_ROOT / "dataset/dataset_manifest.csv"
    image_id_by_name: Dict[str, str] = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                image_id_by_name[row["file_name"]] = row["image_id"]
    for record in records:
        record["image_id"] = image_id_by_name.get(record["filename"], record["filename"])

    predictions_path = output_dir / "test_predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_id",
                "file_name",
                "true_label",
                "true_label_zh",
                "predicted_label",
                "predicted_label_zh",
                "confidence",
                "correct",
                "top3_json",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record["image_id"],
                    record["filename"],
                    record["true"],
                    CLASS_ZH[record["true"]],
                    record["pred"],
                    CLASS_ZH[record["pred"]],
                    f"{record['confidence']:.6f}",
                    int(record["correct"]),
                    json.dumps(record["top3"], ensure_ascii=False),
                ]
            )

    per_class_path = output_dir / "per_class_metrics.csv"
    with per_class_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0].keys()))
        writer.writeheader()
        writer.writerows(per_class)

    latency = {
        "skipped": True,
    }
    if not args.skip_latency:
        latency = benchmark_latency(model, test_samples, eval_transform(image_size), device)

    label = args.label or config.get("run_name") or args.checkpoint.stem
    metrics = {
        "label": label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.stat().st_size,
        "model_name": "FlowerResNet18" if arch == "resnet18" else "SimpleFlowerCNN",
        "arch": arch,
        "pretrained": bool(config.get("pretrained", False)),
        "image_size": image_size,
        "num_classes": num_classes,
        "total_parameters": int(count_parameters(model)),
        "test_split": "data/splits/test",
        "test_size": len(records),
        "class_order": CLASS_ORDER,
        "device": str(device),
        "test_accuracy": round(accuracy, 6),
        "test_macro_precision": round(macro_precision, 6),
        "test_macro_recall": round(macro_recall, 6),
        "test_macro_f1": round(macro_f1, 6),
        "test_top3_accuracy": round(top3_accuracy, 6),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "latency": latency,
        "correct_count": int((y_true == y_pred).sum()),
        "error_count": int((y_true != y_pred).sum()),
        "predictions_csv": predictions_path.relative_to(PROJECT_ROOT).as_posix()
        if predictions_path.is_relative_to(PROJECT_ROOT)
        else str(predictions_path),
    }
    (output_dir / "eval_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = [
        f"Label: {label}",
        f"Checkpoint: {args.checkpoint}",
        f"Test size: {len(records)}",
        f"Accuracy: {accuracy:.4f} ({int((y_true == y_pred).sum())}/{len(records)})",
        f"Macro precision: {macro_precision:.4f}",
        f"Macro recall: {macro_recall:.4f}",
        f"Macro F1: {macro_f1:.4f}",
        f"Top-3 accuracy: {top3_accuracy:.4f}",
        f"Latency (preprocess+forward): {latency.get('median_ms', 'n/a')} ms median",
        "",
        "Confusion matrix (rows=true, cols=pred):",
    ]
    for row in matrix:
        summary.append("  " + " ".join(f"{int(value):4d}" for value in row))
    (output_dir / "eval_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))

    if not args.no_plots:
        plot_confusion_matrix(matrix, CLASS_ORDER, output_dir / "confusion_matrix.png")
        correct_cases = []
        for class_index, class_name in enumerate(CLASS_ORDER):
            candidates = [
                record
                for record in records
                if record["correct"] and record["true_index"] == class_index
            ]
            if candidates:
                correct_cases.append(max(candidates, key=lambda row: row["confidence"]))
        wrong_cases = sorted(
            [record for record in records if not record["correct"]],
            key=lambda row: row["confidence"],
            reverse=True,
        )[:2]
        plot_cases(correct_cases, output_dir / "correct_examples.png")
        plot_cases(wrong_cases, output_dir / "error_examples.png", wrong=True)
        correct_json = [
            {
                "image_id": record["image_id"],
                "filename": record["filename"],
                "true": record["true"],
                "confidence": record["confidence"],
            }
            for record in correct_cases
        ]
        wrong_json = [
            {
                "image_id": record["image_id"],
                "filename": record["filename"],
                "true": record["true"],
                "predicted": record["pred"],
                "confidence": record["confidence"],
                "top3": record["top3"],
            }
            for record in wrong_cases
        ]
        (output_dir / "correct_examples.json").write_text(
            json.dumps(correct_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output_dir / "error_examples.json").write_text(
            json.dumps(wrong_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
