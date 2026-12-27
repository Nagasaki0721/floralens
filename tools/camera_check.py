"""Exercise the camera-capture path with Chromium's fake media stream."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="msedge",
            headless=True,
            args=[
                "--disable-gpu",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            locale="zh-CN",
            permissions=["camera"],
        )
        page = context.new_page()
        page.goto("http://127.0.0.1:5000/", wait_until="networkidle", timeout=60000)
        page.wait_for_selector(".service-pill--ready", timeout=45000)
        page.evaluate("() => document.getElementById('workspace').scrollIntoView({block: 'start'})")
        page.click("#cameraBtn")
        page.wait_for_selector("#cameraPanel:not([hidden])", timeout=20000)
        page.wait_for_timeout(1200)
        result["camera_panel_opened"] = True
        result["video_ready"] = page.locator("#cameraVideo").evaluate(
            "v => Boolean(v.videoWidth && v.videoHeight)"
        )
        page.click("#captureBtn")
        page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
        result["prediction_after_capture"] = page.locator("#predictionZh").inner_text()
        result["confidence_after_capture"] = page.locator("#confidenceValue").inner_text()
        result["camera_panel_closed"] = page.locator("#cameraPanel").get_attribute("hidden") is not None
        context.close()
        browser.close()

    (PROJECT_ROOT / "artifacts/camera_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
