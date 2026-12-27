"""Assemble the narrated 1600x900 MP4 demonstration from real recordings."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path
from typing import Dict

import imageio_ffmpeg

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "videos_work"
SEGMENTS = WORK / "segments"
FINAL = PROJECT_ROOT / "video/演示视频.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def duration(path: Path) -> float:
    with wave.open(str(path)) as handle:
        return handle.getnframes() / handle.getframerate()


def run(args: list[str]) -> None:
    print(" ".join(str(item) for item in args))
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def static_segment(name: str, slide: Path, audio: Path, fade: float = 0.5) -> Path:
    audio_len = duration(audio)
    lead = 0.5
    tail = 0.8
    total = round(audio_len + lead + tail, 2)
    out = SEGMENTS / f"{name}.mp4"
    run(
        [
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(slide),
            "-i",
            str(audio),
            "-filter_complex",
            f"[1:a]adelay={int(lead * 1000)}|{int(lead * 1000)},apad[a]",
            "-vf",
            f"fade=t=in:st=0:d={fade},fade=t=out:st={max(0.0, total - fade):.2f}:d={fade},format=yuv420p",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-t",
            f"{total}",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out),
        ]
    )
    return out


def live_segment(
    name: str,
    raw_video: Path,
    audio: Path,
    trim_start: float,
    total: float,
    lead: float = 1.5,
    fade: float = 0.4,
) -> Path:
    out = SEGMENTS / f"{name}.mp4"
    run(
        [
            "-ss",
            f"{trim_start}",
            "-t",
            f"{total}",
            "-i",
            str(raw_video),
            "-i",
            str(audio),
            "-filter_complex",
            f"[1:a]adelay={int(lead * 1000)}|{int(lead * 1000)},apad[a]",
            "-vf",
            f"fps=30,fade=t=in:st=0:d={fade},fade=t=out:st={max(0.0, total - fade):.2f}:d={fade},format=yuv420p",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-t",
            f"{total}",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out),
        ]
    )
    return out


def main() -> None:
    SEGMENTS.mkdir(parents=True, exist_ok=True)
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    recording = json.loads((WORK / "recording_log.json").read_text(encoding="utf-8"))

    scene_specs = [
        ("01_intro", "slide_01_intro.png", "audio_intro.wav"),
        ("02_dataset", "slide_02_dataset.png", "audio_dataset.wav"),
        ("03_model", "slide_03_model.png", "audio_model.wav"),
    ]
    segments = []
    for name, slide_name, audio_name in scene_specs:
        segments.append(
            static_segment(name, WORK / "slides" / slide_name, WORK / audio_name)
        )

    segments.append(
        live_segment(
            "04_tensorboard",
            WORK / "raw_tensorboard.webm",
            WORK / "audio_tb.wav",
            float(recording["tensorboard"]["trim_start"]),
            64.0,
        )
    )
    segments.append(
        live_segment(
            "05_frontend",
            WORK / "raw_frontend.webm",
            WORK / "audio_frontend.wav",
            float(recording["frontend"]["trim_start"]),
            90.0,
        )
    )

    scene_specs_tail = [
        ("06_results", "slide_04_results.png", "audio_results.wav"),
        ("07_summary", "slide_05_summary.png", "audio_summary.wav"),
    ]
    for name, slide_name, audio_name in scene_specs_tail:
        segments.append(
            static_segment(name, WORK / "slides" / slide_name, WORK / audio_name)
        )

    concat_file = SEGMENTS / "concat.txt"
    concat_file.write_text(
        "\n".join(f"file '{path.as_posix()}'" for path in segments) + "\n",
        encoding="utf-8",
    )
    joined = SEGMENTS / "joined.mp4"
    run(["-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(joined)])
    run(
        [
            "-i",
            str(joined),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(FINAL),
        ]
    )
    print("Wrote", FINAL)


if __name__ == "__main__":
    main()
