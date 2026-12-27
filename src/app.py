"""Flask API and static frontend for real-time flower inference."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    MAX_IMAGE_BYTES,
    FlowerPredictor,
    PredictionError,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_MODEL = PROJECT_ROOT / "models/best_model.pth"
DEFAULT_CONFIG = PROJECT_ROOT / "models/model_config.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("flower-vision")

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 2 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False
_inference_lock = threading.Lock()

try:
    predictor = FlowerPredictor(DEFAULT_MODEL, DEFAULT_CONFIG)
except Exception as exc:  # Fail fast: serving without a model would be misleading.
    logger.exception("Model failed to load; the API will not start.")
    raise RuntimeError(
        "无法加载 models/best_model.pth 和 models/model_config.json。"
        "请先完成训练并运行 python src/select_best.py。"
    ) from exc

logger.info(
    "Loaded %s (%s), %s classes, device=%s",
    predictor.config.get("model_name"),
    predictor.config.get("run_name"),
    len(predictor.class_names),
    predictor.device,
)


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "model_name": predictor.config.get("model_name"),
            "model_version": predictor.config.get("model_version"),
            "device": str(predictor.device),
        }
    )


@app.get("/model-info")
def model_info():
    return jsonify(predictor.metadata())


@app.get("/dataset-info")
def dataset_info():
    metadata_path = PROJECT_ROOT / "dataset/dataset_metadata.json"
    if not metadata_path.exists():
        return jsonify({"error": "数据集元信息尚未生成，请运行 python src/prepare_data.py。"}), 404
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return jsonify(
        {
            "selected_total": metadata.get("selected_total"),
            "selected_per_class": metadata.get("selected_per_class"),
            "split_totals": metadata.get("split_totals"),
            "split_by_class": metadata.get("split_by_class"),
            "license": metadata.get("license"),
            "source_url": metadata.get("source_url"),
            "leakage_check": metadata.get("leakage_check"),
            "sample_count": metadata.get("sample_count"),
        }
    )


@app.post("/predict")
def predict():
    if "file" not in request.files:
        return jsonify({"error": "未收到图片文件，请选择一张 JPG、PNG 或 WEBP 图片。"}), 400
    upload = request.files["file"]
    if not upload or not upload.filename:
        return jsonify({"error": "图片文件名为空，请重新选择。"}), 400

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return (
            jsonify(
                {"error": "不支持的文件类型，仅支持 JPG、JPEG、PNG、WEBP 图片。"}
            ),
            400,
        )
    data = upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        return (
            jsonify({"error": f"图片超过 {MAX_IMAGE_BYTES // 1048576} MB 限制。"}),
            413,
        )
    if not data:
        return jsonify({"error": "文件为空，请重新选择一张有效图片。"}), 400

    try:
        with _inference_lock:
            result = predictor.predict_bytes(data)
    except PredictionError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected inference failure")
        return jsonify({"error": "推理服务异常，请稍后重试或查看服务端日志。"}), 500

    result["model_name"] = predictor.config.get("model_name")
    result["model_version"] = predictor.config.get("model_version")
    result["device"] = str(predictor.device)
    result["warning"] = (
        "Top-1 置信度低于 0.65，结果仅供参考，建议人工复核或更换更清晰的图片。"
        if result["confidence"] < 0.65
        else None
    )
    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_error):
    return (
        jsonify(
            {"error": "上传内容过大，单张图片不能超过 8 MB，请压缩后重试。"}
        ),
        413,
    )


@app.errorhandler(404)
def handle_not_found(_error):
    if request.path.startswith("/predict"):
        return jsonify({"error": "接口不存在。"}), 404
    return "Not Found", 404


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    logger.info("Starting Flask server on http://%s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
