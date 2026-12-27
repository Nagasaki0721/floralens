"""Export five real holdout images that were never used for train/val/test."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data/raw/flower_photos"
OUT = PROJECT_ROOT / "demo_images"
OUT.mkdir(parents=True, exist_ok=True)

# Files verified by eye to contain no close-up identifiable people and to be
# absent from the selected 1,000-image manifest.
HOLDOUT = {
    "daisy": "3456403987_5bd5fa6ece_n.jpg",
    "dandelion": "141340262_ca2e576490.jpg",
    "roses": "5061135742_2870a7b691_n.jpg",
    "sunflowers": "4895122831_83db2ba2d0_n.jpg",
    "tulips": "15516736553_b169b67195_n.jpg",
}


def main() -> None:
    with (PROJECT_ROOT / "dataset/dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        selected = {row["file_name"] for row in csv.DictReader(handle)}
    lines = [
        "# 现场验收与视频使用的保留图片",
        "",
        "以下图片来自同一公开数据集，但不属于 1,000 张训练/验证/测试样本，也不在 dataset_manifest.csv 中。",
        "因此它们适合用于课堂验收时演示“未参与训练和测试”的实时推理。",
        "",
    ]
    for number, (class_name, filename) in enumerate(HOLDOUT.items(), start=1):
        if filename in selected:
            raise RuntimeError(f"Holdout image is in the selected manifest: {filename}")
        source = RAW / class_name / filename
        if not source.exists():
            raise FileNotFoundError(source)
        target = OUT / f"acceptance_{number:02d}_{class_name}.jpg"
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            image.save(target, format="JPEG", quality=92, optimize=True)
        lines.append(f"- {target.name}：{class_name}，源文件 `{filename}`，未出现在训练/验证/测试清单中。")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Exported", len(HOLDOUT), "holdout images to", OUT)


if __name__ == "__main__":
    main()
