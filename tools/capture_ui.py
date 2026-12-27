"""Capture real frontend screenshots with a real image and a live model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT_ROOT / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5000/")
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "demo_images/acceptance_03_roses.jpg")
    parser.add_argument("--browser-channel", default="msedge")
    args = parser.parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Need an image to upload: {args.image}")
    FIGURES.mkdir(parents=True, exist_ok=True)

    console_errors = []
    page_errors = []
    predictions = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=args.browser_channel,
            headless=True,
            args=["--disable-gpu", "--force-color-profile=srgb"],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 1230},
            device_scale_factor=1.5,
            locale="zh-CN",
            color_scheme="light",
        )
        page = context.new_page()
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.goto(args.url, wait_until="networkidle", timeout=60000)
        page.wait_for_selector(".service-pill--ready", timeout=45000)
        page.wait_for_function(
            "() => document.querySelectorAll('#sampleStrip .sample-item').length === 5",
            timeout=45000,
        )
        page.wait_for_timeout(800)
        page.screenshot(path=str(FIGURES / "frontend_home.png"))

        page.set_input_files("#fileInput", str(args.image))
        page.wait_for_selector("#previewWrap:not([hidden])", timeout=15000)
        page.wait_for_timeout(500)
        page.click("#predictBtn")
        page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
        page.wait_for_timeout(1000)
        predictions.append(
            {
                "image": str(args.image),
                "label": page.locator("#predictionZh").inner_text(),
                "latin": page.locator("#predictionEn").inner_text(),
                "confidence": page.locator("#confidenceValue").inner_text(),
                "latency": page.locator("#latencyValue").inner_text(),
            }
        )
        page.evaluate(
            "() => { const y = document.getElementById('workspace').getBoundingClientRect().top + window.scrollY; window.scrollTo(0, Math.max(0, y - 88)); }"
        )
        page.wait_for_timeout(600)
        page.screenshot(path=str(FIGURES / "frontend_result.png"))
        page.evaluate("() => document.getElementById('workspace').scrollIntoView({block: 'start'})")
        page.wait_for_timeout(400)
        page.locator("#workspace").screenshot(path=str(FIGURES / "frontend_workspace.png"))

        # Validate the client-side "unsupported file" state using a real file input change.
        bad_file = FIGURES / "_e2e_invalid.txt"
        bad_file.write_text("not an image", encoding="utf-8")
        try:
            page.set_input_files("#fileInput", str(bad_file))
            page.wait_for_selector("#uploadError:not([hidden])", timeout=5000)
        finally:
            bad_file.unlink(missing_ok=True)

        (FIGURES / "ui_capture_log.json").write_text(
            json.dumps(
                {
                    "predictions": predictions,
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        browser.close()

    if console_errors or page_errors:
        print(json.dumps({"console_errors": console_errors, "page_errors": page_errors}, ensure_ascii=False, indent=2))
        sys.exit(1)
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
