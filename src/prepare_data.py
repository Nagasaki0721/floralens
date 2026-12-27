"""Download, audit, deduplicate, split, and export the flower dataset.

The source archive is the TensorFlow "flower_photos" collection:
https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
All images are licensed CC-BY 2.0; the creator list is in the LICENSE.txt file
inside the archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import tarfile
import textwrap
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.flower_meta import CLASS_ORDER, CLASS_ZH  # noqa: E402

DEFAULT_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
)
ARCHIVE_SHA256 = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"
LICENSE_LABEL = "CC-BY 2.0"

# Test-split images chosen for the report after a privacy/legibility review.
# The complete test split is still used for evaluation; this list only controls
# which three examples per class are exported to dataset/samples/.
CURATED_SAMPLE_FILES = {
    "daisy": [
        "144099102_bf63a41e4f_n.jpg",
        "3625257860_33efeef614_m.jpg",
        "813445367_187ecf080a_n.jpg",
    ],
    "dandelion": [
        "17077940105_d2cd7b9ec4_n.jpg",
        "480621885_4c8b50fa11_m.jpg",
        "8935477500_89f22cca03_n.jpg",
    ],
    "roses": [
        "15184419268_7230e9728e.jpg",
        "160954292_6c2b4fda65_n.jpg",
        "6950609394_c53b8c6ac0_m.jpg",
    ],
    "sunflowers": [
        "1217254584_4b3028b93d.jpg",
        "4664737020_b4c61aacd3_n.jpg",
        "7510285306_ba8f80c382_n.jpg",
    ],
    "tulips": [
        "2249756775_02e693beda_n.jpg",
        "4582198748_20fa7caaa1.jpg",
        "8681825637_837a63513a_n.jpg",
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\rDownloading: {done / 1048576:.1f}/{total / 1048576:.1f} MiB", end="")
        print()


def verify_archive(archive: Path) -> str:
    digest = sha256_file(archive)
    if ARCHIVE_SHA256 and digest.lower() != ARCHIVE_SHA256.lower():
        raise ValueError(
            f"Archive SHA-256 mismatch: got {digest}, expected {ARCHIVE_SHA256}."
        )
    return digest


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not str(target).startswith(str(destination.resolve())):
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                continue
        tar.extractall(destination)


def inspect_image(path: Path) -> Dict:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            raw_format = image.format
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "width": width,
        "height": height,
        "format": raw_format,
        "sha256": sha256_file(path),
    }


def select_and_split(
    raw_root: Path,
    max_per_class: int,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[List[Dict], Dict[str, int], Dict[str, int], Dict[str, int], List[str]]:
    rng = random.Random(seed)
    selected: List[Dict] = []
    raw_counts: Dict[str, int] = {}
    invalid: List[str] = []
    duplicates: List[str] = []
    seen_hashes: Dict[str, str] = {}

    for class_name in CLASS_ORDER:
        class_dir = raw_root / class_name
        files = sorted(path for path in class_dir.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        raw_counts[class_name] = len(files)
        valid: List[Dict] = []
        for path in files:
            info = inspect_image(path)
            if not info["ok"]:
                invalid.append(f"{class_name}/{path.name}: {info['error']}")
                continue
            if info["format"] != "JPEG":
                invalid.append(f"{class_name}/{path.name}: unexpected format {info['format']}")
                continue
            duplicate_of = seen_hashes.get(info["sha256"])
            if duplicate_of is not None:
                duplicates.append(f"{class_name}/{path.name} duplicates {duplicate_of}")
                continue
            seen_hashes[info["sha256"]] = f"{class_name}/{path.name}"
            valid.append(
                {
                    "class_name": class_name,
                    "source_path": path,
                    "relative_path": path.relative_to(raw_root).as_posix(),
                    "file_name": path.name,
                    "width": info["width"],
                    "height": info["height"],
                    "sha256": info["sha256"],
                }
            )

        if len(valid) < 50:
            raise RuntimeError(f"Class {class_name} has fewer than 50 valid images: {len(valid)}")
        if max_per_class > 0 and len(valid) > max_per_class:
            chosen = rng.sample(valid, max_per_class)
        else:
            chosen = valid
        rng.shuffle(chosen)

        count = len(chosen)
        n_val = int(round(count * val_ratio))
        n_test = int(round(count * (1.0 - train_ratio - val_ratio)))
        n_train = count - n_val - n_test
        assignments = (
            ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        )
        for index, (item, split) in enumerate(zip(chosen, assignments), start=1):
            item["split"] = split
            item["image_id"] = f"{class_name}_{index:04d}"
            selected.append(item)

    split_counts: Dict[str, int] = {}
    per_class_split: Dict[str, int] = defaultdict(int)
    for item in selected:
        split_counts[item["split"]] = split_counts.get(item["split"], 0) + 1
        per_class_split[f"{item['split']}/{item['class_name']}"] += 1

    # Hard guarantee against identical files crossing split boundaries.
    split_hashes = defaultdict(set)
    for item in selected:
        split_hashes[item["split"]].add(item["sha256"])
    splits = list(split_hashes)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            overlap = split_hashes[left] & split_hashes[right]
            if overlap:
                raise RuntimeError(f"Data leakage: {len(overlap)} duplicate hashes across {left}/{right}")

    return selected, raw_counts, split_counts, per_class_split, invalid + duplicates


def write_split_files(selected: Iterable[Dict], split_dir: Path) -> None:
    for item in selected:
        target = split_dir / item["split"] / item["class_name"] / item["file_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["source_path"], target)


def write_manifest(selected: List[Dict], manifest_path: Path, source_url: str) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image_id",
        "class_name",
        "class_zh",
        "split",
        "file_name",
        "source_relpath",
        "stored_relpath",
        "width",
        "height",
        "sha256",
        "license",
        "source_url",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in sorted(selected, key=lambda row: (row["class_name"], row["image_id"])):
            writer.writerow(
                {
                    "image_id": item["image_id"],
                    "class_name": item["class_name"],
                    "class_zh": CLASS_ZH[item["class_name"]],
                    "split": item["split"],
                    "file_name": item["file_name"],
                    "source_relpath": item["relative_path"],
                    "stored_relpath": f"data/splits/{item['split']}/{item['class_name']}/{item['file_name']}",
                    "width": item["width"],
                    "height": item["height"],
                    "sha256": item["sha256"],
                    "license": f"{LICENSE_LABEL} (see dataset/licenses/flower_photos_LICENSE.txt)",
                    "source_url": source_url,
                }
            )


def remove_exif_and_resize(source: Path, target: Path, max_side: int = 900) -> None:
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, format="JPEG", quality=90, optimize=True)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def write_sample_contact_sheet(samples: List[Dict], target: Path) -> None:
    """Create a labelled contact sheet with one column per flower class."""

    tile = 300
    label_h = 68
    cols = len(CLASS_ORDER)
    rows = max(1, (len(samples) + cols - 1) // cols)
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    for sample in samples:
        by_class[sample["class_name"]].append(sample)
    ordered: List[Dict] = []
    for number in range(max(len(items) for items in by_class.values())):
        for class_name in CLASS_ORDER:
            if number < len(by_class[class_name]):
                ordered.append(by_class[class_name][number])

    canvas = Image.new("RGB", (cols * tile, rows * (tile + label_h)), "#f7f3ea")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(23)
    small_font = _font(14)
    for index, sample in enumerate(ordered):
        row, col = divmod(index, cols)
        x, y = col * tile, row * (tile + label_h)
        with Image.open(sample["sample_path"]) as image:
            thumb = ImageOps.fit(image.convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x, y))
        draw.rectangle([x, y + tile, x + tile, y + tile + label_h], fill="#ffffff")
        draw.text(
            (x + 12, y + tile + 7),
            f"{CLASS_ZH[sample['class_name']]}  {sample['class_name']}",
            fill="#23442d",
            font=title_font,
        )
        draw.text(
            (x + 12, y + tile + 41),
            f"测试集样例 · {sample['image_id']}",
            fill="#6d7168",
            font=small_font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, quality=92)


def export_samples(selected: List[Dict], samples_dir: Path, per_class: int = 3) -> List[Dict]:
    by_class: Dict[str, List[Dict]] = defaultdict(list)
    for item in selected:
        if item["split"] == "test":
            by_class[item["class_name"]].append(item)

    exported: List[Dict] = []
    for class_name in CLASS_ORDER:
        candidates = sorted(by_class[class_name], key=lambda row: row["image_id"])
        by_file = {item["file_name"]: item for item in candidates}
        curated = [
            by_file[name]
            for name in CURATED_SAMPLE_FILES[class_name]
            if name in by_file
        ]
        if len(curated) >= per_class:
            chosen = curated[:per_class]
        elif len(candidates) >= per_class:
            # Fallback if the curated filenames are not present in a rebuilt split.
            indices = [round(i * (len(candidates) - 1) / (per_class - 1)) for i in range(per_class)]
            chosen = [candidates[index] for index in indices]
        else:
            chosen = candidates[:per_class]
        for number, item in enumerate(chosen, start=1):
            target = samples_dir / f"{class_name}_{number:02d}.jpg"
            remove_exif_and_resize(item["source_path"], target)
            exported.append(
                {
                    "image_id": item["image_id"],
                    "class_name": class_name,
                    "sample_no": number,
                    "sample_path": target,
                    "original_path": item["source_path"],
                }
            )
    contact_sheet = samples_dir / "contact_sheet.jpg"
    write_sample_contact_sheet(exported, contact_sheet)
    return exported


def write_class_distribution_plot(per_class_split: Dict[str, int], target: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    labels = [f"{CLASS_ZH[name]} ({name})" for name in CLASS_ORDER]
    train = [per_class_split[f"train/{name}"] for name in CLASS_ORDER]
    val = [per_class_split[f"val/{name}"] for name in CLASS_ORDER]
    test = [per_class_split[f"test/{name}"] for name in CLASS_ORDER]

    fig, ax = plt.subplots(figsize=(8.4, 4.9), dpi=180)
    y = range(len(CLASS_ORDER))
    left = [0] * len(CLASS_ORDER)
    for values, color, label in (
        (train, "#2f6b45", "训练集"),
        (val, "#9fbf6c", "验证集"),
        (test, "#e7b75c", "测试集"),
    ):
        ax.barh(list(y), values, left=left, color=color, height=0.58, label=label)
        for index, value in enumerate(values):
            ax.text(
                left[index] + value / 2,
                index,
                str(value),
                ha="center",
                va="center",
                fontsize=9,
                color="#ffffff" if label == "训练集" else "#27372a",
            )
        left = [a + b for a, b in zip(left, values)]
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("样本数")
    ax.set_title("五类花卉数据的训练 / 验证 / 测试划分", pad=12, fontsize=13, color="#23442d")
    for index, total in enumerate(left):
        ax.text(total + 3, index, str(total), va="center", fontsize=10, color="#444444")
    ax.set_xlim(0, max(left) + 26)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        handlelength=1.4,
        columnspacing=1.8,
    )
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def write_source_info(
    destination: Path,
    source_url: str,
    archive_sha: str,
    selected_total: int,
    selected_per_class: int,
) -> None:
    content = f"""# 数据来源与授权说明

- 数据集：TensorFlow Flowers（`flower_photos`，五类花卉照片）
- 官方下载地址：{source_url}
- 镜像/说明页：https://www.tensorflow.org/datasets/catalog/tf_flowers
- 下载日期：{date.today().isoformat()}
- 归档文件 SHA-256：`{archive_sha or '见 dataset/dataset_metadata.json'}`
- 许可：{LICENSE_LABEL}。原归档内 `LICENSE.txt` 列出逐图作者署名与 CC-BY 2.0 许可地址；本项目仅将图片用于非商业课程学习与模型研究，并在提交材料中保留原始许可文件。
- 处理：校验可读性；按 SHA-256 去重；固定随机种子分层抽样；按 70%/15%/15% 独立划分。
- 本课程项目选取：{selected_total} 张（每类 {selected_per_class} 张）。完整官方数据为 3,670 张，未提交全部原图，仅保留 manifest 与 15 张样例。
- 样例与隐私：报告的 15 张样例经过人工复核，优先选择无近景人物的测试图片；样例导出时去除 EXIF。公开数据集中仍可能存在少量背景人物，本项目不进行人脸识别或身份推断，也不将全部原始图片再次公开。

> 说明：该数据集由 Google 团队从公开渠道收集供教程使用，图片版权归原摄影者，原归档中的 LICENSE.txt 为逐图署名凭证。请不要将本项目图片用于商业发布或再次分发。
"""
    destination.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT_ROOT / "data/raw/flower_photos.tgz")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw/flower_photos")
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    source_url = DEFAULT_URL
    if args.download or not args.archive.exists():
        download_archive(source_url, args.archive)
    archive_sha = verify_archive(args.archive)

    raw_root = args.raw_dir
    if not (raw_root / CLASS_ORDER[0]).exists():
        safe_extract(args.archive, raw_root.parent)
    if not raw_root.exists():
        raise FileNotFoundError(f"Expected extracted dataset at {raw_root}")

    license_source = raw_root / "LICENSE.txt"
    license_dir = args.dataset_dir / "licenses"
    license_dir.mkdir(parents=True, exist_ok=True)
    if license_source.exists():
        shutil.copy2(license_source, license_dir / "flower_photos_LICENSE.txt")

    selected, raw_counts, split_counts, per_class_split, audit_records = select_and_split(
        raw_root=raw_root,
        max_per_class=args.max_per_class,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    if args.split_dir.exists():
        shutil.rmtree(args.split_dir)
    write_split_files(selected, args.split_dir)
    write_manifest(selected, args.dataset_dir / "dataset_manifest.csv", source_url)

    samples_dir = args.dataset_dir / "samples"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    exported = export_samples(selected, samples_dir)
    write_class_distribution_plot(per_class_split, args.dataset_dir / "class_distribution.png")
    write_source_info(
        args.dataset_dir / "source_info.md",
        source_url,
        archive_sha,
        len(selected),
        args.max_per_class,
    )

    metadata = {
        "dataset": "TensorFlow Flowers (flower_photos)",
        "source_url": source_url,
        "license": LICENSE_LABEL,
        "license_file": "dataset/licenses/flower_photos_LICENSE.txt",
        "download_date": date.today().isoformat(),
        "archive_sha256": archive_sha,
        "archive_bytes": args.archive.stat().st_size,
        "raw_counts_by_class": raw_counts,
        "raw_total": sum(raw_counts.values()),
        "selected_total": len(selected),
        "selected_per_class": {name: sum(1 for item in selected if item["class_name"] == name) for name in CLASS_ORDER},
        "split_totals": split_counts,
        "split_by_class": {
            name: {
                split: per_class_split[f"{split}/{name}"]
                for split in ("train", "val", "test")
            }
            for name in CLASS_ORDER
        },
        "max_per_class": args.max_per_class,
        "seed": args.seed,
        "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15},
        "invalid_images": [entry for entry in audit_records if "duplicates " not in entry],
        "duplicate_images": [entry for entry in audit_records if "duplicates " in entry],
        "leakage_check": "passed: SHA-256 sets are disjoint across splits",
        "exif_removed_from_samples": True,
        "sample_selection": "curated from test split after privacy/legibility review (3 per class)",
        "sample_count": len(exported),
        "sample_contact_sheet": "dataset/samples/contact_sheet.jpg",
    }
    (args.dataset_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.dataset_dir / "audit_log.txt").write_text(
        textwrap.dedent(
            f"""\
            Dataset audit
            -------------
            Source: {source_url}
            Archive SHA-256: {archive_sha}
            Raw images: {sum(raw_counts.values())} ({raw_counts})
            Invalid/unsupported: {sum(1 for entry in audit_records if 'duplicates ' not in entry)}
            Exact duplicates removed: {sum(1 for entry in audit_records if 'duplicates ' in entry)}
            Selected: {len(selected)}
            Split totals: {split_counts}
            Sample contact sheet: dataset/samples/contact_sheet.jpg
            Leakage check: passed (SHA-256 disjoint across train/val/test)
            """
        ),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
