"""Capture real TensorBoard SCALARS screenshots for Loss and Accuracy."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT_ROOT / "figures"


def prepare_page(context, url: str):
    page = context.new_page()
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(10000)
    page.wait_for_selector("text=e3_resnet18_finetune_lr3e-4", timeout=30000)
    # Show raw per-epoch values rather than a smoothed curve.
    page.locator("input[type=number]").fill("0")
    page.locator("input[type=number]").press("Tab")
    page.wait_for_timeout(800)
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:6006/#scalars")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu", "--force-color-profile=srgb"],
        )
        # Launch a fresh context for each screenshot so the default card state is known.
        context = browser.new_context(
            viewport={"width": 1600, "height": 760},
            device_scale_factor=1,
            color_scheme="light",
            locale="zh-CN",
        )
        page = prepare_page(context, args.url)
        page.locator("button").filter(has_text="Accuracy").first.click()
        page.locator("button").filter(has_text="F1").first.click()
        page.locator("button").filter(has_text="Loss").first.click()
        page.wait_for_timeout(2500)
        page.screenshot(path=str(FIGURES / "tensorboard_loss.png"))
        context.close()

        context = browser.new_context(
            viewport={"width": 1600, "height": 760},
            device_scale_factor=1,
            color_scheme="light",
            locale="zh-CN",
        )
        page = prepare_page(context, args.url)
        page.locator("button").filter(has_text="F1").first.click()
        page.wait_for_timeout(2000)
        page.screenshot(path=str(FIGURES / "tensorboard_accuracy.png"))
        context.close()
        browser.close()

    (FIGURES / "tensorboard_capture_log.json").write_text(
        json.dumps(
            {
                "url": args.url,
                "captured_at": datetime.now().isoformat(timespec="seconds"),
                "files": ["tensorboard_loss.png", "tensorboard_accuracy.png"],
                "note": "Loss/Accuracy from runs/e1, e2, e3; smoothing=0; all runs enabled.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Captured TensorBoard screenshots at", FIGURES)


if __name__ == "__main__":
    main()
