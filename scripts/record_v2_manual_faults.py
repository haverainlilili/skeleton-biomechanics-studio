"""Record 8 manual-fault 768x1024 @ 24fps (107f / 4.458s) driving MP4s and build the 12-clip V2 overview sheet.

Manual faults captured for BOTH Scheme 1 (OpenSim) & Scheme 3 (Meta MHR):
  1. manual_valgus       : dynamic knee valgus inward collapse (kneeValgusDeg=22, dynamicCoupling=True)
  2. manual_good_morning : excessive forward torso lean + lumbar rounding (trunkLeanDeg=22, lumbarFlexDeg=18, dynamicCoupling=True)

Standard 4 clips (`scheme{1,3}_standard_{front,side}.mp4`, 107f) are also loaded into the 12-row overview sheet.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
V1_DRIVING_DIR = ROOT / "outputs" / "h3_squat_experiment" / "driving_videos"
OUT_DIR = ROOT / "outputs" / "h3_realphoto_experiment"
DRIVING_DIR = OUT_DIR / "driving_videos"
SHEETS_DIR = OUT_DIR / "contact_sheets"

VIEWPORT_W = 1348
VIEWPORT_H = 1078
FPS = 24
FRAME_COUNT = 107
CYCLE_SEC = 1.30


@dataclass(frozen=True)
class ManualDrivingSpec:
    name: str
    engine: str  # 'opensim' | 'mhr'
    condition: str  # 'standard' | 'manual_valgus' | 'manual_good_morning'
    view: str  # 'front' | 'side'
    patch: dict[str, float] | None


ALL_12_SPECS: list[ManualDrivingSpec] = [
    ManualDrivingSpec("scheme1_standard_front", "opensim", "standard", "front", None),
    ManualDrivingSpec("scheme1_standard_side", "opensim", "standard", "side", None),
    ManualDrivingSpec("scheme3_standard_front", "mhr", "standard", "front", None),
    ManualDrivingSpec("scheme3_standard_side", "mhr", "standard", "side", None),
    ManualDrivingSpec("scheme1_manual_valgus_front", "opensim", "manual_valgus", "front", {"kneeValgusDeg": 22}),
    ManualDrivingSpec("scheme1_manual_valgus_side", "opensim", "manual_valgus", "side", {"kneeValgusDeg": 22}),
    ManualDrivingSpec("scheme3_manual_valgus_front", "mhr", "manual_valgus", "front", {"kneeValgusDeg": 22}),
    ManualDrivingSpec("scheme3_manual_valgus_side", "mhr", "manual_valgus", "side", {"kneeValgusDeg": 22}),
    ManualDrivingSpec(
        "scheme1_manual_good_morning_front",
        "opensim",
        "manual_good_morning",
        "front",
        {"trunkLeanDeg": 22, "lumbarFlexDeg": 18},
    ),
    ManualDrivingSpec(
        "scheme1_manual_good_morning_side",
        "opensim",
        "manual_good_morning",
        "side",
        {"trunkLeanDeg": 22, "lumbarFlexDeg": 18},
    ),
    ManualDrivingSpec(
        "scheme3_manual_good_morning_front",
        "mhr",
        "manual_good_morning",
        "front",
        {"trunkLeanDeg": 22, "lumbarFlexDeg": 18},
    ),
    ManualDrivingSpec(
        "scheme3_manual_good_morning_side",
        "mhr",
        "manual_good_morning",
        "side",
        {"trunkLeanDeg": 22, "lumbarFlexDeg": 18},
    ),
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
    return json.loads(subprocess.check_output(cmd, text=True))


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


def extract_mp4_phase_thumbs(mp4_path: Path, pcts: tuple[int, ...] = (0, 25, 50, 75)) -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    for pct in pcts:
        idx = min(FRAME_COUNT - 1, round((pct / 100.0) * CYCLE_SEC * FPS))
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            f"select=eq(n\\,{idx})",
            "-vframes",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        out.append((f"{pct}%", subprocess.check_output(cmd)))
    return out


def build_overview_sheet(thumbs: dict[str, list[tuple[str, bytes]]], out_path: Path) -> None:
    thumb_w, thumb_h = 180, 240
    label_w = 270
    pad = 8
    header_h = 34
    cols = 4
    rows = len(ALL_12_SPECS)
    canvas_w = label_w + cols * (thumb_w + pad) + pad
    canvas_h = header_h + rows * (thumb_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 17, 23))
    draw = ImageDraw.Draw(sheet)

    draw.text(
        (14, 10),
        "V2 Driving Overview: 12 Clips (Standard + 2 Manual Faults, 768x1024 @ 24fps, 107f / 4.46s)",
        fill=(226, 232, 240),
    )
    for r, spec in enumerate(ALL_12_SPECS):
        y = header_h + r * (thumb_h + pad)
        info = f"{spec.name}\n{spec.engine} | {spec.condition}\nview={spec.view} | 107f (4.46s)"
        draw.text((14, y + 80), info, fill=(203, 213, 225))
        for c, (phase_lbl, png_b) in enumerate(thumbs[spec.name]):
            x = label_w + c * (thumb_w + pad)
            im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 52, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), phase_lbl, fill=(248, 250, 252))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 8 manual-fault squat driving videos (107f)")
    parser.add_argument("--url", default="http://localhost:5173/", help="Frontend URL")
    args = parser.parse_args()

    DRIVING_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    thumbs: dict[str, list[tuple[str, bytes]]] = {}
    t_all = time.time()

    # Copy verified 107f standard clips if needed
    for spec in ALL_12_SPECS:
        if spec.patch is None:
            dst = DRIVING_DIR / f"{spec.name}.mp4"
            src = V1_DRIVING_DIR / f"{spec.name}.mp4"
            if not dst.exists():
                shutil.copy2(src, dst)
            thumbs[spec.name] = extract_mp4_phase_thumbs(dst)
            print(f"  [reused {spec.name:28s}] {dst.stat().st_size / 1024:.1f}KB")

    manual_specs = [s for s in ALL_12_SPECS if s.patch is not None]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H})
        console_errors: list[str] = []
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_function("() => window.__OSTEOFIT_COMPARE__ && window.__OSTEOFIT_COMPARE__.isReady()", timeout=30000)

        for spec in manual_specs:
            t0 = time.time()
            page.evaluate(
                """(cfg) => {
                    const api = window.__OSTEOFIT_COMPARE__;
                    api.setPaused(true);
                    api.setClip('opensim_squat');
                    api.setViewMode(cfg.engine);
                    if (cfg.engine === 'mhr') api.setMhrStyle('translucent');
                    api.setCameraPreset(cfg.view);
                    api.setOverlays({ showLabels: false, showGroundRing: false });
                    api.setManualFaults(cfg.patch, true);
                }""",
                {"engine": spec.engine, "view": spec.view, "patch": spec.patch},
            )
            page.wait_for_timeout(120)

            frames_png: list[bytes] = []
            for fi in range(FRAME_COUNT):
                t_norm = ((fi / FPS) / CYCLE_SEC) % 1.0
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

            sample_list: list[tuple[str, bytes]] = []
            for pct in (0, 25, 50, 75):
                idx = min(FRAME_COUNT - 1, round((pct / 100.0) * CYCLE_SEC * FPS))
                sample_list.append((f"{pct}%", frames_png[idx]))
            thumbs[spec.name] = sample_list

            out_mp4 = DRIVING_DIR / f"{spec.name}.mp4"
            encode_png_stream_to_mp4(frames_png, out_mp4, fps=FPS)
            probe = ffprobe_summary(out_mp4)
            st = probe["streams"][0]
            print(
                f"  [{spec.name:34s}] {st['width']}x{st['height']} {st['r_frame_rate']} "
                f"frames={st['nb_frames']} dur={float(st['duration']):.3f}s "
                f"size={out_mp4.stat().st_size / 1024:.1f}KB ({time.time() - t0:.1f}s)"
            )

        browser.close()
        if console_errors:
            raise RuntimeError(f"Page errors detected during capture: {console_errors}")

    sheet_path = SHEETS_DIR / "v2_driving_12_overview.png"
    build_overview_sheet(thumbs, sheet_path)
    print(f"Saved V2 driving overview sheet: {sheet_path} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
