"""Record live TensorBoard and frontend screen footage with Playwright."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "videos_work"
OUT.mkdir(parents=True, exist_ok=True)


def record_tensorboard(browser) -> tuple[Path, dict]:
    context = browser.new_context(
        viewport={"width": 1600, "height": 900},
        record_video_dir=str(OUT),
        record_video_size={"width": 1600, "height": 900},
        color_scheme="light",
        locale="zh-CN",
        device_scale_factor=1,
    )
    page = context.new_page()
    start = time.perf_counter()
    page.goto("http://127.0.0.1:6006/#scalars", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("text=e3_resnet18_finetune_lr3e-4", timeout=45000)
    page.wait_for_timeout(1200)
    ready = time.perf_counter() - start

    # Visual timeline (seconds after the page is ready).
    def wait_to(target: float) -> None:
        remaining = target - (time.perf_counter() - start - ready)
        if remaining > 0:
            page.wait_for_timeout(int(remaining * 1000))

    wait_to(9.1)
    page.locator("input[type=number]").fill("0")
    page.locator("input[type=number]").press("Tab")
    wait_to(14.7)
    page.locator("button").filter(has_text="Loss").first.click()
    page.wait_for_timeout(700)
    page.locator("button").filter(has_text="Accuracy").first.click()
    page.wait_for_timeout(400)
    page.locator("button").filter(has_text="F1").first.click()
    wait_to(35.5)
    page.locator("button").filter(has_text="Loss").first.click()
    page.wait_for_timeout(500)
    page.locator("button").filter(has_text="Accuracy").first.click()
    wait_to(64.0)
    video = page.video
    context.close()
    path = video.path()
    recorded = {
        "ready_seconds": ready,
        "trim_start": ready,
        "video_path": str(path),
        "actions": [
            {"relative_s": 9.1, "action": "smoothing=0"},
            {"relative_s": 14.7, "action": "open Loss; collapse Accuracy/F1"},
            {"relative_s": 35.5, "action": "switch to Accuracy"},
        ],
    }
    return Path(path), recorded


def record_frontend(browser) -> tuple[Path, dict]:
    context = browser.new_context(
        viewport={"width": 1600, "height": 900},
        record_video_dir=str(OUT),
        record_video_size={"width": 1600, "height": 900},
        color_scheme="light",
        locale="zh-CN",
        device_scale_factor=1,
    )
    page = context.new_page()
    start = time.perf_counter()
    page.goto("http://127.0.0.1:5000/", wait_until="networkidle", timeout=60000)
    page.wait_for_selector(".service-pill--ready", timeout=45000)
    page.wait_for_function(
        "() => document.querySelectorAll('#sampleStrip .sample-item').length === 5",
        timeout=45000,
    )
    page.wait_for_timeout(1000)
    ready = time.perf_counter() - start

    def wait_to(target: float) -> None:
        remaining = target - (time.perf_counter() - start - ready)
        if remaining > 0:
            page.wait_for_timeout(int(remaining * 1000))

    wait_to(3.0)
    page.evaluate(
        "() => { const y = document.getElementById('workspace').getBoundingClientRect().top + window.scrollY; window.scrollTo(0, Math.max(0, y - 86)); }"
    )
    wait_to(13.0)
    page.set_input_files("#fileInput", str(PROJECT_ROOT / "demo_images/acceptance_03_roses.jpg"))
    page.wait_for_selector("#previewWrap:not([hidden])")
    wait_to(20.5)
    page.click("#predictBtn")
    page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
    wait_to(50.0)
    page.click("#tryAgainBtn")
    page.wait_for_timeout(800)
    page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
    wait_to(56.0)
    page.set_input_files("#fileInput", str(PROJECT_ROOT / "demo_images/acceptance_04_sunflowers.jpg"))
    page.wait_for_selector("#previewWrap:not([hidden])")
    wait_to(60.5)
    page.click("#predictBtn")
    page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
    wait_to(65.0)
    page.set_input_files("#fileInput", str(PROJECT_ROOT / "demo_images/acceptance_01_daisy.jpg"))
    page.wait_for_selector("#previewWrap:not([hidden])")
    wait_to(68.5)
    page.click("#predictBtn")
    page.wait_for_selector("#resultSuccess:not([hidden])", timeout=60000)
    wait_to(76.0)
    page.click("#cameraBtn")
    page.wait_for_timeout(800)
    wait_to(91.0)
    video = page.video
    context.close()
    path = video.path()
    recorded = {
        "ready_seconds": ready,
        "trim_start": ready,
        "video_path": str(path),
        "actions": [
            {"relative_s": 3.0, "action": "scroll to workspace"},
            {"relative_s": 13.0, "action": "choose holdout roses"},
            {"relative_s": 20.5, "action": "predict roses"},
            {"relative_s": 50.0, "action": "predict again"},
            {"relative_s": 56.0, "action": "choose holdout sunflowers"},
            {"relative_s": 60.5, "action": "predict sunflowers"},
            {"relative_s": 65.0, "action": "choose holdout daisy"},
            {"relative_s": 68.5, "action": "predict daisy"},
            {"relative_s": 76.0, "action": "open camera / show no-camera hint"},
        ],
    }
    return Path(path), recorded


def main() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu", "--force-color-profile=srgb"],
        )
        tb_path, tb_log = record_tensorboard(browser)
        front_path, front_log = record_frontend(browser)
        browser.close()

    shutil.copy2(tb_path, OUT / "raw_tensorboard.webm")
    shutil.copy2(front_path, OUT / "raw_frontend.webm")
    log = {"tensorboard": tb_log, "frontend": front_log}
    (OUT / "recording_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
