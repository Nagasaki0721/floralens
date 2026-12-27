"""Write SHA-256 manifests for model files and final deliverables."""

from __future__ import annotations

import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    model_files = [
        "models/best_model.pth",
        "models/model_config.json",
        "models/selection_report.json",
    ]
    lines = ["SHA-256  File"]
    for relative in model_files:
        path = PROJECT_ROOT / relative
        lines.append(f"{sha256(path)}  {relative}")
    (PROJECT_ROOT / "models/checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    deliverables = [
        "models/best_model.pth",
        "models/model_config.json",
        "dataset/dataset_manifest.csv",
        "report/项目设计报告.docx",
        "report/项目设计报告.pdf",
        "video/演示视频.mp4",
    ]
    lines = ["SHA-256  File"]
    for relative in deliverables:
        path = PROJECT_ROOT / relative
        if path.exists():
            lines.append(f"{sha256(path)}  {relative}")
    (PROJECT_ROOT / "checksums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote models/checksums.txt and checksums.txt")


if __name__ == "__main__":
    main()
