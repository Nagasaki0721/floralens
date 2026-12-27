"""Load best_model.pth and perform single-image PyTorch inference."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import eval_transform  # noqa: E402
from src.flower_meta import CLASS_ORDER  # noqa: E402
from src.model import build_model  # noqa: E402

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 30_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class PredictionError(ValueError):
    """User-facing validation/inference error."""


class FlowerPredictor:
    def __init__(
        self,
        checkpoint: str | Path,
        config_path: str | Path,
        device: str = "auto",
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.config_path = Path(config_path)
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint}")
        if not self.config_path.exists():
            raise FileNotFoundError(f"Model config not found: {self.config_path}")
        self.config: Dict = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.config.get("classes") != CLASS_ORDER:
            raise ValueError(
                f"Model config class order {self.config.get('classes')} does not match {CLASS_ORDER}."
            )
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.image_size = int(self.config.get("image_size", 224))
        self.transform = eval_transform(self.image_size)
        self.model = build_model(
            arch=self.config["arch"],
            num_classes=int(self.config["num_classes"]),
            dropout=float(self.config.get("dropout", 0.3)),
            pretrained=False,
        )
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.class_names: List[str] = list(self.config["classes"])
        self.class_names_zh: Dict[str, str] = self.config.get("class_names_zh", {})
        self.class_descriptions: Dict[str, str] = self.config.get("class_descriptions", {})
        self.class_care: Dict[str, str] = self.config.get("class_care", {})

    def metadata(self) -> Dict:
        return {
            "model_name": self.config.get("model_name"),
            "model_version": self.config.get("model_version"),
            "arch": self.config.get("arch"),
            "pretrained": self.config.get("pretrained"),
            "pretrained_weights": self.config.get("pretrained_weights"),
            "device": str(self.device),
            "image_size": self.image_size,
            "num_classes": len(self.class_names),
            "classes": [
                {
                    "name": name,
                    "label_zh": self.class_names_zh.get(name, name),
                    "description": self.class_descriptions.get(name, ""),
                    "care": self.class_care.get(name, ""),
                }
                for name in self.class_names
            ],
            "run_name": self.config.get("run_name"),
            "best_epoch": self.config.get("best_epoch"),
            "best_val_f1": self.config.get("best_val_f1"),
            "best_val_accuracy": self.config.get("best_val_accuracy"),
            "total_parameters": self.config.get("total_parameters"),
            "checkpoint": self.config.get("checkpoint"),
            "checkpoint_sha256": self.config.get("checkpoint_sha256"),
            "loss": self.config.get("loss"),
            "optimizer": self.config.get("optimizer"),
            "input_mean": self.config.get("mean"),
            "input_std": self.config.get("std"),
            "disclaimer": "模型仅支持五种指定花卉，结果仅供课程研究与辅助参考，请勿替代专业植物学鉴定。",
        }

    @staticmethod
    def validate_image_bytes(data: bytes) -> None:
        if not data:
            raise PredictionError("文件为空，请重新选择一张有效图片。")
        if len(data) > MAX_IMAGE_BYTES:
            raise PredictionError(
                f"图片大小 {len(data) / 1048576:.1f} MB 超过 {MAX_IMAGE_BYTES // 1048576} MB 限制。"
            )

    def decode_image(self, data: bytes) -> Image.Image:
        self.validate_image_bytes(data)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as raw:
                    image_format = raw.format
                    raw.load()
                    if image_format not in ALLOWED_IMAGE_FORMATS:
                        raise PredictionError(
                            f"不支持的图片格式（{image_format}），仅支持 JPG、PNG、WEBP。"
                        )
                    image = ImageOps.exif_transpose(raw).convert("RGB")
        except PredictionError:
            raise
        except Image.DecompressionBombError as exc:
            raise PredictionError("图片分辨率过大，请压缩后重新上传。") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise PredictionError("无法读取图片，文件可能已损坏或不是有效图片。") from exc
        return image

    def predict_pil(self, image: Image.Image) -> Dict:
        if image.width * image.height > MAX_PIXELS:
            raise PredictionError("图片分辨率过大，请压缩后重新上传。")
        started = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        top_scores, top_indices = torch.topk(probabilities, k=min(3, len(self.class_names)))
        latency_ms = (time.perf_counter() - started) * 1000.0
        top3 = [
            {
                "class": self.class_names[int(index)],
                "label_zh": self.class_names_zh.get(self.class_names[int(index)], ""),
                "score": round(float(score), 6),
            }
            for score, index in zip(top_scores.tolist(), top_indices.tolist())
        ]
        best = top3[0]
        return {
            "prediction": best["class"],
            "label_zh": best["label_zh"],
            "confidence": best["score"],
            "top3": top3,
            "latency_ms": round(latency_ms, 2),
            "description": self.class_descriptions.get(best["class"], ""),
            "care": self.class_care.get(best["class"], ""),
            "model_name": self.config.get("model_name"),
            "model_version": self.config.get("model_version"),
            "model_run": self.config.get("run_name"),
        }

    def predict_bytes(self, data: bytes) -> Dict:
        return self.predict_pil(self.decode_image(data))

    def predict_path(self, path: str | Path) -> Dict:
        path = Path(path)
        if not path.exists() or not path.is_file():
            raise PredictionError(f"找不到图片文件：{path}")
        return self.predict_bytes(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/best_model.pth")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "models/model_config.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    try:
        predictor = FlowerPredictor(args.model, args.config, device=args.device)
        result = predictor.predict_path(args.image)
    except (PredictionError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
