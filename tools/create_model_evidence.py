"""Generate model-loading and live-API evidence for the report."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app import app  # noqa: E402
from src.flower_meta import CLASS_ORDER  # noqa: E402
from src.model import build_model, count_parameters  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    checkpoint = PROJECT_ROOT / "models/best_model.pth"
    config_path = PROJECT_ROOT / "models/model_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device("cpu")
    model = build_model(
        arch=str(config["arch"]),
        num_classes=len(CLASS_ORDER),
        dropout=float(config.get("dropout", 0.3)),
        pretrained=False,
    )
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    parameters = count_parameters(model)
    if parameters != int(config["total_parameters"]):
        raise RuntimeError("Parameter count does not match model_config.json")

    holdout = PROJECT_ROOT / "demo_images/acceptance_03_roses.jpg"
    test_client = app.test_client()
    with holdout.open("rb") as handle:
        response = test_client.post(
            "/predict",
            data={"file": (handle, holdout.name)},
            content_type="multipart/form-data",
        )
    payload = response.get_json()
    if response.status_code != 200:
        raise RuntimeError(f"API inference failed: {response.status_code} {payload}")
    (PROJECT_ROOT / "artifacts/api_example.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "Model loading and one real inference check",
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Checkpoint: models/best_model.pth",
        f"Checkpoint SHA-256: {sha256_file(checkpoint)}",
        f"Config: models/model_config.json",
        f"Architecture: {config['arch']} (dropout={config.get('dropout')})",
        f"Input: 3 x {config['image_size']} x {config['image_size']}",
        f"Classes ({len(CLASS_ORDER)}): {', '.join(CLASS_ORDER)}",
        f"Parameters: {parameters:,}",
        "torch.load(..., map_location='cpu', weights_only=True): OK",
        "model.load_state_dict(state, strict=True): OK",
        "model.eval(): OK",
        f"Image: {holdout.relative_to(PROJECT_ROOT).as_posix()} (not in train/val/test manifest)",
        f"HTTP status: {response.status_code}",
        "Prediction JSON:",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    (PROJECT_ROOT / "artifacts/model_load_check.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("Wrote artifacts/model_load_check.txt and artifacts/api_example.json")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
