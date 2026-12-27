"""Run the final model on the five holdout images used for classroom acceptance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import FlowerPredictor  # noqa: E402


def main() -> None:
    predictor = FlowerPredictor(
        PROJECT_ROOT / "models/best_model.pth",
        PROJECT_ROOT / "models/model_config.json",
        device="cpu",
    )
    rows = []
    for path in sorted((PROJECT_ROOT / "demo_images").glob("acceptance_*.jpg")):
        expected = path.stem.split("_")[-1]
        result = predictor.predict_path(path)
        rows.append(
            {
                "image": path.name,
                "expected": expected,
                "prediction": result["prediction"],
                "label_zh": result["label_zh"],
                "confidence": result["confidence"],
                "latency_ms": result["latency_ms"],
                "correct": expected == result["prediction"],
            }
        )
    out = PROJECT_ROOT / "artifacts/holdout_predictions.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Correct: {sum(row['correct'] for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
