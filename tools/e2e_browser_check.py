"""Browser-level smoke tests against a running Flask instance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5000/")
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "demo_images/acceptance_03_roses.jpg")
    parser.add_argument("--browser-channel", default="msedge")
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    results = {}

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=args.browser_channel,
            headless=True,
            args=["--disable-gpu"],
        )
        context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="zh-CN")
        page = context.new_page()
        page.goto(args.url, wait_until="networkidle", timeout=60000)
        page.wait_for_selector(".service-pill--ready", timeout=45000)
        results["service_ready"] = page.locator("#headerStatusText").inner_text()

        # Client-side rejection of a text file renamed as an image.
        bad_file = ARTIFACTS / "_browser_invalid.txt"
        bad_file.write_text("this is not an image", encoding="utf-8")
        page.set_input_files("#fileInput", str(bad_file))
        page.wait_for_selector("#uploadError:not([hidden])", timeout=5000)
        results["invalid_upload_error"] = page.locator("#uploadError").inner_text()
        bad_file.unlink(missing_ok=True)

        page.set_input_files("#fileInput", str(args.image))
        page.wait_for_selector("#previewWrap:not([hidden])")
        page.click("#predictBtn")
        page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
        results["prediction"] = {
            "label": page.locator("#predictionZh").inner_text(),
            "latin": page.locator("#predictionEn").inner_text(),
            "confidence": page.locator("#confidenceValue").inner_text(),
            "latency": page.locator("#latencyValue").inner_text(),
            "top3_rows": page.locator("#top3List .top3-row").count(),
        }

        # Again: the same image is sent to /predict a second time.
        prediction_calls = []
        page.on("response", lambda response: prediction_calls.append(response.status) if response.url.endswith("/predict") else None)
        page.click("#tryAgainBtn")
        page.wait_for_timeout(1000)
        page.wait_for_selector("#resultSuccess:not([hidden])", timeout=30000)
        results["again_button_prediction_http"] = prediction_calls

        # Camera without a device or permission must produce a visible message,
        # not an unhandled exception.
        page.click("#cameraBtn")
        page.wait_for_timeout(1500)
        if page.locator("#cameraError:not([hidden])").count():
            results["camera_error"] = page.locator("#cameraError").inner_text()
        elif page.locator("#cameraPanel:not([hidden])").count():
            results["camera_panel"] = "opened (a camera device was available in this environment)"
            page.click("#closeCameraBtn")
        else:
            results["camera_state"] = "no camera error and no camera panel"

        # Reset opens the file chooser; choose another valid image and verify
        # the preview is visible again.
        with page.expect_file_chooser(timeout=10000) as chooser_info:
            page.click("#resetBtn")
        chooser_info.value.set_files(str(PROJECT_ROOT / "demo_images/acceptance_01_daisy.jpg"))
        page.wait_for_selector("#previewWrap:not([hidden])", timeout=10000)
        results["reset_and_reselect"] = page.locator("#previewName").inner_text()

        page.on("pageerror", lambda error: results.setdefault("page_errors", []).append(str(error)))
        context.close()
        browser.close()

    (ARTIFACTS / "browser_check.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
