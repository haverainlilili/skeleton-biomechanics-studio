"""Resumable MiniMax-H3 (ref2va) batch runner & contact-sheet builder on gpu-server:30012.

Workflow:
  1. Stage driving MP4s to gpu-server:/tmp/osteofit_h3_inputs/ via scp.
  2. Submit POST /v1/videos over ssh -> poll GET /v1/videos/{id} -> stream /content to local MP4.
  3. Build smoke-test comparison & final 8+8 grids + manifest.json.

Examples:
  python scripts/run_h3_squat_batch.py --smoke-test --skip-existing
  python scripts/run_h3_squat_batch.py --skip-existing
  python scripts/run_h3_squat_batch.py --build-grids
"""

from __future__ import annotations

import os
import argparse
import io
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "outputs" / "h3_squat_experiment"
DRIVING_DIR = EXP_DIR / "driving_videos"
GEN_DIR = EXP_DIR / "generated_videos"
SHEETS_DIR = EXP_DIR / "contact_sheets"
MANIFEST_PATH = EXP_DIR / "manifest.json"

SSH_HOST = os.environ.get("H3_SSH_HOST", "gpu-server")
REMOTE_INPUT_DIR = "/tmp/osteofit_h3_inputs"
H3_BASE_URL = "http://127.0.0.1:30012"

ATHLETE_SLOTS = {
    "white": {
        "short": "White male fitness athlete",
        "desc": (
            "A fit Caucasian male athlete in his late 20s with short light-brown hair, "
            "wearing a fitted charcoal moisture-wicking t-shirt, dark navy athletic shorts, "
            "and white-soled training shoes."
        ),
    },
    "black": {
        "short": "Black male fitness athlete",
        "desc": (
            "A fit Black male athlete in his late 20s with short fade hair, "
            "wearing a fitted slate-grey athletic t-shirt, black training shorts, "
            "and clean athletic cross-training shoes."
        ),
    },
}

VIEW_SLOTS = {
    "front": {
        "label": "eye-level front-facing",
        "desc": "eye-level straight-on front",
    },
    "side": {
        "label": "eye-level side-profile",
        "desc": "eye-level 90-degree lateral side-profile",
    },
}

FAULT_SLOTS = {
    "standard": {
        "retention": "clean symmetric knee tracking and neutral spine,",
        "visual": ", maintaining balanced weight over midfoot and upright chest posture",
    },
    "fault": {
        "retention": (
            "including the exact raised-arm counterbalance, asymmetric knee tracking, compensatory forward trunk lean, "
            "and imperfect depth/shift of <Video 1>,"
        ),
        "visual": (
            ", visibly reproducing the imperfect form from <Video 1> with arms raised overhead/forward as compensatory "
            "counterbalance, slight inward knee collapse, uneven hip shift, and forward torso lean during descent"
        ),
    },
}


@dataclass(frozen=True)
class JobSpec:
    name: str
    driving_name: str
    scheme: str
    condition: str
    view: str
    athlete: str
    duration_seconds: float
    seed: int


def build_all_jobs() -> list[JobSpec]:
    jobs: list[JobSpec] = []
    # Keep matching seed per (condition, view, athlete) across Scheme 1 and Scheme 3 for controlled comparison
    base_seeds = {
        ("standard", "front", "white"): 1101,
        ("standard", "front", "black"): 1102,
        ("standard", "side", "white"): 1103,
        ("standard", "side", "black"): 1104,
        ("fault", "front", "white"): 1105,
        ("fault", "front", "black"): 1106,
        ("fault", "side", "white"): 1107,
        ("fault", "side", "black"): 1108,
    }
    for scheme in ("scheme1", "scheme3"):
        for condition in ("standard", "fault"):
            dur = 4.0 if condition == "standard" else 5.0
            for view in ("front", "side"):
                for athlete in ("white", "black"):
                    driving_name = f"{scheme}_{condition}_{view}"
                    name = f"{driving_name}_{athlete}"
                    jobs.append(
                        JobSpec(
                            name=name,
                            driving_name=driving_name,
                            scheme=scheme,
                            condition=condition,
                            view=view,
                            athlete=athlete,
                            duration_seconds=dur,
                            seed=base_seeds[(condition, view, athlete)],
                        )
                    )
    return jobs


def build_prompt(job: JobSpec) -> str:
    ath = ATHLETE_SLOTS[job.athlete]
    vw = VIEW_SLOTS[job.view]
    flt = FAULT_SLOTS[job.condition]
    return (
        "subject_definitions:\n"
        "<Video 1> is a 3D biomechanical motion-capture reference video showing the exact full-body squat kinematics, "
        "joint trajectory, rep tempo, and static camera angle.\n\n"
        "summary:\n"
        "[motion transfer + full visual restyling] Transfer the exact full-body human movement, squat depth, "
        f"joint angles, stance timing, and static camera angle from <Video 1> onto a photorealistic {ath['short']} "
        "performing squats in a real modern gym. Completely replace the 3D anatomical/CGI rendering and dark background "
        "with 100% live-action photography.\n\n"
        "retention_analysis:\n"
        "<Video 1> (motion_reference): motion_and_camera_only - strictly preserve the exact squat cadence, "
        f"hip/knee/ankle flexion trajectory, torso angle, {flt['retention']} and static {vw['label']} camera framing "
        "from <Video 1>; completely discard and replace the 3D skeleton, translucent mesh, wireframe, markers, "
        "and black studio background.\n\n"
        "detailed_description:\n"
        "The target video is in realistic photographic live-action style, shot on a 50mm cinema lens with natural skin "
        "texture, realistic fabric folds, and authentic physical weight.\n"
        f"[Shot 1] Static {vw['desc']} full-body shot from head to toe with slight floor and headroom margin in a bright, "
        "spacious modern strength-training gym (matte black rubber floor, squat racks, barbell plates, soft daylight "
        f"from tall windows mixed with overhead LED fixtures). {ath['desc']} The athlete performs continuous bodyweight "
        "squats strictly following the exact timing, knee/hip flexion depth, torso inclination, and subtle movement "
        f"asymmetries of <Video 1>{flt['visual']}. No 3D skeleton, no translucent overlay, no CGI grid, no floating text.\n\n"
        "overall_soundscape:\n"
        "Authentic quiet gym room tone with subtle rhythmic breathing during each squat descent and exhale on ascent, "
        "faint rubber-sole shoe contact pressure on the gym mat, and distant muted ambient gym acoustics.\n\n"
        "non_diegetic_music:\n"
        "None."
    )


def ssh_run(remote_cmd: str, stdin_bytes: bytes | None = None, capture: bool = True) -> bytes:
    proc = subprocess.run(
        ["ssh", SSH_HOST, remote_cmd],
        input=stdin_bytes,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"ssh command failed ({proc.returncode}): {remote_cmd}\n{err}")
    return proc.stdout or b""


def check_h3_health() -> dict:
    raw = ssh_run(f"curl -sSf {H3_BASE_URL}/health")
    return json.loads(raw.decode("utf-8"))


def stage_driving_videos(jobs: list[JobSpec]) -> None:
    needed = sorted({job.driving_name for job in jobs})
    ssh_run(f"mkdir -p {REMOTE_INPUT_DIR}")
    local_paths = [DRIVING_DIR / f"{name}.mp4" for name in needed]
    for lp in local_paths:
        if not lp.exists():
            raise FileNotFoundError(f"Missing driving video: {lp}")
    cmd = ["scp", "-q", *[str(p) for p in local_paths], f"{SSH_HOST}:{REMOTE_INPUT_DIR}/"]
    subprocess.run(cmd, check=True)
    print(f"Staged {len(local_paths)} driving MP4(s) to {SSH_HOST}:{REMOTE_INPUT_DIR}/")


def submit_and_wait_job(job: JobSpec, out_path: Path, poll_sec: float = 10.0) -> dict:
    prompt = build_prompt(job)
    payload = {
        "prompt": prompt,
        "task": "ref2va",
        "conditions": [
            {
                "type": "video",
                "uri": f"file://{REMOTE_INPUT_DIR}/{job.driving_name}.mp4",
                "role": "reference",
            }
        ],
        "target": {
            "short_edge": 768,
            "aspect_ratio": "3:4",
            "duration_seconds": job.duration_seconds,
        },
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "num_inference_steps": 50,
        "seed": job.seed,
    }
    t0 = time.time()
    resp_raw = ssh_run(
        f"curl -sS -X POST {H3_BASE_URL}/v1/videos -H 'Content-Type: application/json' --data-binary @-",
        stdin_bytes=json.dumps(payload).encode("utf-8"),
    )
    created = json.loads(resp_raw.decode("utf-8"))
    vid = created.get("id")
    if not vid:
        raise RuntimeError(f"Unexpected POST /v1/videos response for {job.name}: {created}")

    print(f"  [{job.name}] submitted id={vid} (seed={job.seed}, dur={job.duration_seconds}s)")
    last_status = ""
    while True:
        poll_raw = ssh_run(f"curl -sS {H3_BASE_URL}/v1/videos/{vid}")
        info = json.loads(poll_raw.decode("utf-8"))
        status = info.get("status", "")
        if status != last_status:
            print(f"    [{job.name}] status={status} ({time.time() - t0:.1f}s)")
            last_status = status
        if status == "completed":
            break
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"H3 job {vid} ({job.name}) failed: {info}")
        time.sleep(poll_sec)

    mp4_bytes = ssh_run(f"curl -sSf {H3_BASE_URL}/v1/videos/{vid}/content")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(mp4_bytes)
    elapsed = time.time() - t0
    probe = ffprobe_video(out_path)
    print(
        f"  [{job.name}] DONE in {elapsed:.1f}s -> {out_path.name} "
        f"({probe.get('width')}x{probe.get('height')}, {probe.get('nb_frames')}f, "
        f"{probe.get('duration_s', 0):.2f}s, audio={probe.get('has_audio')}, "
        f"{out_path.stat().st_size / 1024:.1f}KB)"
    )
    return {
        "job_id": vid,
        "elapsed_sec": round(elapsed, 2),
        "prompt": prompt,
        "probe": probe,
    }


def ffprobe_video(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    streams = json.loads(raw).get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "width": v_stream.get("width"),
        "height": v_stream.get("height"),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "nb_frames": int(v_stream.get("nb_frames") or 0),
        "duration_s": round(float(v_stream.get("duration") or 0.0), 3),
        "video_codec": v_stream.get("codec_name"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "size_kb": round(path.stat().st_size / 1024.0, 1),
    }


def extract_phase_frames(mp4_path: Path, phases: list[float], thumb_size: tuple[int, int] = (192, 256)) -> list[Image.Image]:
    """Decode normalized phase timestamps [0.0..1.0] into resized PIL thumbnails."""
    probe = ffprobe_video(mp4_path)
    dur = max(0.1, float(probe["duration_s"]) - 0.06)
    frames: list[Image.Image] = []
    for p in phases:
        ts = max(0.0, min(dur, p * dur))
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(mp4_path),
                "-vframes",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
        )
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize(thumb_size, Image.Resampling.LANCZOS)
        frames.append(im)
    return frames


def build_smoke_comparison_sheet(out_path: Path) -> None:
    """5-frame strip (0/25/50/75/100%) comparing Driving vs H3 for the 2 smoke-test clips."""
    pairs = [
        ("scheme1_standard_front (Driving)", DRIVING_DIR / "scheme1_standard_front.mp4"),
        ("scheme1_standard_front_white (H3)", GEN_DIR / "scheme1_standard_front_white.mp4"),
        ("scheme3_standard_front (Driving)", DRIVING_DIR / "scheme3_standard_front.mp4"),
        ("scheme3_standard_front_white (H3)", GEN_DIR / "scheme3_standard_front_white.mp4"),
    ]
    phases = [0.0, 0.25, 0.50, 0.75, 1.0]
    tw, th = 192, 256
    label_w = 270
    pad = 10
    header_h = 34
    sheet = Image.new("RGB", (label_w + len(phases) * (tw + pad) + pad, header_h + len(pairs) * (th + pad) + pad), (14, 17, 23))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), "MiniMax-H3 Ref2VA Smoke Test: Driving vs Generated (0% / 25% / 50% / 75% / 100%)", fill=(226, 232, 240))

    for r, (label, mp4) in enumerate(pairs):
        y = header_h + r * (th + pad)
        draw.text((14, y + 110), label, fill=(203, 213, 225))
        imgs = extract_phase_frames(mp4, phases, (tw, th))
        for c, (ph, im) in enumerate(zip(phases, imgs)):
            x = label_w + c * (tw + pad)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 52, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), f"{int(ph * 100)}%", fill=(248, 250, 252))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    print(f"Saved smoke-test comparison sheet: {out_path}")


def build_condition_grid(condition: str, jobs: list[JobSpec], out_path: Path) -> None:
    """8-row x 5-phase grid for standard (cycle-aligned bottoms) or fault."""
    cond_jobs = [j for j in jobs if j.condition == condition]
    phases = [0.0, 0.16, 0.40, 0.64, 0.88] if condition == "standard" else [0.0, 0.25, 0.50, 0.75, 1.0]
    tw, th = 156, 208
    label_w = 250
    pad = 8
    header_h = 36
    sheet = Image.new("RGB", (label_w + len(phases) * (tw + pad) + pad, header_h + len(cond_jobs) * (th + pad) + pad), (14, 17, 23))
    draw = ImageDraw.Draw(sheet)
    lbl = "/".join(f"{int(p*100)}%" for p in phases)
    draw.text((14, 10), f"H3 Squat Grid: {condition.upper()} (8 clips x 5 phases: {lbl})", fill=(226, 232, 240))

    for r, job in enumerate(cond_jobs):
        y = header_h + r * (th + pad)
        mp4 = GEN_DIR / f"{job.name}.mp4"
        draw.text((14, y + 84), f"{job.name}\n{job.scheme} | {job.view} | {job.athlete}", fill=(203, 213, 225))
        if not mp4.exists():
            draw.text((label_w + 20, y + 100), "MISSING", fill=(248, 113, 113))
            continue
        imgs = extract_phase_frames(mp4, phases, (tw, th))
        for c, (ph, im) in enumerate(zip(phases, imgs)):
            x = label_w + c * (tw + pad)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 50, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), f"{int(ph * 100)}%", fill=(248, 250, 252))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)
    print(f"Saved {condition} grid: {out_path}")


def update_manifest(all_jobs: list[JobSpec], extra_records: dict[str, dict]) -> None:
    prev: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for item in old.get("generated", []):
                prev[item["name"]] = item
        except Exception:
            pass
    prev.update(extra_records)

    driving_records = []
    for dname in sorted({j.driving_name for j in all_jobs}):
        dp = DRIVING_DIR / f"{dname}.mp4"
        if dp.exists():
            driving_records.append({"name": dname, "path": str(dp), "probe": ffprobe_video(dp)})

    gen_records = []
    for job in all_jobs:
        gp = GEN_DIR / f"{job.name}.mp4"
        rec = dict(asdict(job))
        rec["path"] = str(gp)
        if job.name in prev:
            rec.update({k: v for k, v in prev[job.name].items() if k in ("job_id", "elapsed_sec", "prompt")})
        if gp.exists():
            rec["exists"] = True
            rec["probe"] = ffprobe_video(gp)
        else:
            rec["exists"] = False
        gen_records.append(rec)

    manifest = {
        "service": {"sshHost": SSH_HOST, "url": H3_BASE_URL, "task": "ref2va", "shortEdge": 768, "aspectRatio": "3:4"},
        "drivingVideos": driving_records,
        "generated": gen_records,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniMax-H3 ref2va squat batch on gpu-server")
    parser.add_argument("--smoke-test", action="store_true", help="Run ONLY the 2 smoke-test clips")
    parser.add_argument("--only", default="", help="Comma-separated output clip names")
    parser.add_argument("--skip-existing", action="store_true", help="Skip clips whose MP4 already exists")
    parser.add_argument("--build-grids", action="store_true", help="Only build contact sheets & manifest from existing files")
    parser.add_argument("--poll-sec", type=float, default=10.0, help="Polling interval seconds")
    args = parser.parse_args()

    all_jobs = build_all_jobs()
    if args.build_grids:
        build_condition_grid("standard", all_jobs, SHEETS_DIR / "standard_squat_grid.png")
        build_condition_grid("fault", all_jobs, SHEETS_DIR / "fault_squat_grid.png")
        update_manifest(all_jobs, {})
        return

    if args.smoke_test:
        target_names = {"scheme1_standard_front_white", "scheme3_standard_front_white"}
    elif args.only:
        target_names = {s.strip() for s in args.only.split(",") if s.strip()}
    else:
        target_names = {j.name for j in all_jobs}

    selected = [j for j in all_jobs if j.name in target_names]
    if args.skip_existing:
        selected = [j for j in selected if not (GEN_DIR / f"{j.name}.mp4").exists()]

    extra_records: dict[str, dict] = {}
    if selected:
        health = check_h3_health()
        print(f"H3 service health on {SSH_HOST}: {health}")
        stage_driving_videos(selected)
        for idx, job in enumerate(selected, start=1):
            out_path = GEN_DIR / f"{job.name}.mp4"
            print(f"[{idx}/{len(selected)}] Generating {job.name} ...")
            rec = submit_and_wait_job(job, out_path, poll_sec=args.poll_sec)
            extra_records[job.name] = rec
            update_manifest(all_jobs, extra_records)

    if args.smoke_test or (
        (GEN_DIR / "scheme1_standard_front_white.mp4").exists()
        and (GEN_DIR / "scheme3_standard_front_white.mp4").exists()
    ):
        build_smoke_comparison_sheet(SHEETS_DIR / "smoke_test_comparison.png")

    if not args.smoke_test and all((GEN_DIR / f"{j.name}.mp4").exists() for j in all_jobs):
        build_condition_grid("standard", all_jobs, SHEETS_DIR / "standard_squat_grid.png")
        build_condition_grid("fault", all_jobs, SHEETS_DIR / "fault_squat_grid.png")
        update_manifest(all_jobs, extra_records)


if __name__ == "__main__":
    main()
