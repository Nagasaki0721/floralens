"""Small helpers for reading project evidence files consistently."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: str | Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_manifest_summary(path: str | Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = f"{row['split']}/{row['class_name']}"
            counts[key] = counts.get(key, 0) + 1
    return counts
