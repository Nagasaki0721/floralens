"""Verify that the submitted manifest and sample evidence are internally consistent."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_manifest():
    path = PROJECT_ROOT / "dataset/dataset_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_manifest_size_and_balance():
    rows = load_manifest()
    assert len(rows) == 1000
    assert Counter(row["split"] for row in rows) == {"train": 700, "val": 150, "test": 150}
    assert all(count == 200 for count in Counter(row["class_name"] for row in rows).values())


def test_no_cross_split_hash_leakage():
    rows = load_manifest()
    split_hashes = defaultdict(set)
    for row in rows:
        split_hashes[row["split"]].add(row["sha256"])
    assert split_hashes["train"].isdisjoint(split_hashes["val"])
    assert split_hashes["train"].isdisjoint(split_hashes["test"])
    assert split_hashes["val"].isdisjoint(split_hashes["test"])


def test_license_samples_and_metadata_exist():
    metadata = json.loads((PROJECT_ROOT / "dataset/dataset_metadata.json").read_text(encoding="utf-8"))
    assert metadata["license"] == "CC-BY 2.0"
    assert metadata["leakage_check"].startswith("passed")
    assert metadata["sample_count"] >= 10
    assert (PROJECT_ROOT / "dataset/licenses/flower_photos_LICENSE.txt").exists()
    assert (PROJECT_ROOT / "dataset/samples/contact_sheet.jpg").exists()
    samples = list((PROJECT_ROOT / "dataset/samples").glob("*_??.jpg"))
    assert len(samples) == 15
