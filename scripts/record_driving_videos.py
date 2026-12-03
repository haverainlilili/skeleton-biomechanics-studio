"""Record 8 clean 768x1024 @ 24fps driving MP4 videos from the live dual-engine UI.

Requires:
  - Vite dev server running on http://localhost:5173/ (with window.__OSTEOFIT_COMPARE__)
  - Playwright + Pillow in /opt/homebrew/Caskroom/miniconda/base/bin/python
  - ffmpeg / ffprobe on PATH

Outputs (video-only H.264 yuv420p CRF 16, exact 17n+5 frame alignment for MiniMax-H3 ref2va):
  - outputs/h3_squat_experiment/driving_videos/scheme{1,3}_{standard,fault}_{front,side}.mp4
  - outputs/h3_squat_experiment/contact_sheets/driving_8_overview.png
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "h3_squat_experiment"
DRIVING_DIR = OUT_DIR / "driving_videos"
SHEETS_DIR = OUT_DIR / "contact_sheets"

VIEWPORT_W = 1348
VIEWPORT_H = 1078
FPS = 24


@dataclass(frozen=True)
class DrivingSpec:
    name: str
    engine: str  # 'opensim' | 'mhr'
    condition: str  # 'standard' | 'fault'
    view: str  # 'front' | 'side'
    clip_id: str
    fault_clip_id: str | None
    blend: float
    frame_count: int
    cycle_sec: float


SPECS: list[DrivingSpec] = [
    DrivingSpec("scheme1_standard_front", "opensim", "standard", "front", "opensim_squat", None, 0.0, 107, 1.30),
    DrivingSpec("scheme1_standard_side", "opensim", "standard", "side", "opensim_squat", None, 0.0, 107, 1.30),
    DrivingSpec("scheme1_fault_front", "opensim", "fault", "front", "opensim_squat", "uiprmd_squat_inc", 1.0, 124, 2.90),
    DrivingSpec("scheme1_fault_side", "opensim", "fault", "side", "opensim_squat", "uiprmd_squat_inc", 1.0, 124, 2.90),
    DrivingSpec("scheme3_standard_front", "mhr", "standard", "front", "opensim_squat", None, 0.0, 107, 1.30),
    DrivingSpec("scheme3_standard_side", "mhr", "standard", "side", "opensim_squat", None, 0.0, 107, 1.30),
    DrivingSpec("scheme3_fault_front", "mhr", "fault", "front", "opensim_squat", "uiprmd_squat_inc", 1.0, 124, 2.90),
    DrivingSpec("scheme3_fault_side", "mhr", "fault", "side", "opensim_squat", "uiprmd_squat_inc", 1.0, 124, 2.90),
]


def ffprobe_summary(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True)
    return json.loads(raw)


def encode_png_stream_to_mp4(png_bytes_list: list[bytes], out_path: Path, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for b in png_bytes_list:
        proc.stdin.write(b)
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path.name}: {stderr}")


def build_overview_sheet(thumbs: dict[str, list[tuple[str, bytes]]], out_path: Path) -> None:
    """Create 8-row x 4-phase overview grid of all recorded driving videos."""
    thumb_w, thumb_h = 192, 256
    label_w = 240
    pad = 10
    header_h = 34
    cols = 4
    rows = len(SPECS)
    canvas_w = label_w + cols * (thumb_w + pad) + pad
    canvas_h = header_h + rows * (thumb_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 23))
    draw = ImageDraw.Draw(sheet)

    draw.text((14, 10), "Driving Videos Overview (768x1024 @ 24fps, 0%/25%/50%/75% phase)", fill=(226, 232, 240))
    for r, spec in enumerate(SPECS):
        y = header_h + r * (thumb_h + pad)
        info = f"{spec.name}\n{spec.engine} | {spec.condition} | {spec.view}\n{spec.frame_count}f ({spec.frame_count / FPS:.2f}s)"
        draw.text((14, y + 84), info, fill=(203, 213, 225))
        for c, (phase_lbl, png_b) in enumerate(thumbs[spec.name]):
            x = label_w + c * (thumb_w + pad)
            im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 56, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), phase_lbl, fill=(248, 250, 252))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 8 clean squat driving videos")
    parser.add_argument("--url", default="http://localhost:5173/", help="Frontend URL")
    parser.add_argument("--only", default="", help="Optional comma-separated spec names")
    args = parser.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    DRIVING_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    thumbs: dict[str, list[tuple[str, bytes]]] = {}
    t_all = time.time()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H})
        console_errors: list[str] = []
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_function("() => window.__OSTEOFIT_COMPARE__ && window.__OSTEOFIT_COMPARE__.isReady()", timeout=30000)

        for spec in SPECS:
            if only and spec.name not in only:
                continue
            t0 = time.time()
            page.evaluate(
                """(cfg) => {
                    const api = window.__OSTEOFIT_COMPARE__;
                    api.setPaused(true);
                    api.setClip(cfg.clipId);
                    api.setViewMode(cfg.engine);
                    if (cfg.engine === 'mhr') api.setMhrStyle('translucent');
                    api.setCameraPreset(cfg.view);
                    api.setOverlays({ showLabels: false, showGroundRing: false });
                    api.setRealFault({ variantClipId: cfg.faultClipId, blend: cfg.blend });
                }""",
                {
                    "clipId": spec.clip_id,
                    "engine": spec.engine,
                    "view": spec.view,
                    "faultClipId": spec.fault_clip_id,
                    "blend": spec.blend,
                },
            )
            page.wait_for_timeout(120)

            frames_png: list[bytes] = []
            for fi in range(spec.frame_count):
                t_norm = ((fi / FPS) / spec.cycle_sec) % 1.0
                data_url = page.evaluate(
                    """(tn) => {
                        const api = window.__OSTEOFIT_COMPARE__;
                        api.seekNormTime(tn);
                        return api.getCanvasDataUrl('image/png');
                    }""",
                    t_norm,
                )
                _, b64 = data_url.split(",", 1)
                frames_png.append(base64.b64decode(b64))

            # Sample 4 keyframes over the first rep cycle for the overview contact sheet
            sample_list: list[tuple[str, bytes]] = []
            for pct in (0, 25, 50, 75):
                idx = min(spec.frame_count - 1, round((pct / 100.0) * spec.cycle_sec * FPS))
                sample_list.append((f"{pct}%", frames_png[idx]))
            thumbs[spec.name] = sample_list

            out_mp4 = DRIVING_DIR / f"{spec.name}.mp4"
            encode_png_stream_to_mp4(frames_png, out_mp4, fps=FPS)
            probe = ffprobe_summary(out_mp4)
            st = probe["streams"][0]
            print(
                f"  [{spec.name:24s}] {st['width']}x{st['height']} {st['r_frame_rate']} "
                f"frames={st['nb_frames']} dur={float(st['duration']):.3f}s "
                f"size={out_mp4.stat().st_size / 1024:.1f}KB ({time.time() - t0:.1f}s)"
            )

        browser.close()
        if console_errors:
            raise RuntimeError(f"Page errors detected during capture: {console_errors}")

    if len(thumbs) == len(SPECS):
        sheet_path = SHEETS_DIR / "driving_8_overview.png"
        build_overview_sheet(thumbs, sheet_path)
        print(f"Saved overview sheet: {sheet_path} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
