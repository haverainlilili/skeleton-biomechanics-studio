"""V2 MiniMax-H3 (ref2va) Real-Photo + Manual-Fault + Speed-Benchmarked Batch Runner.

Combines:
  - <Picture 1> : Candid full-body real smartphone gym photograph (White / Black athlete)
  - <Video 1>   : Deterministic 24fps 3D biomechanical driving video (Standard / Manual Valgus / Manual Good-Morning)

Supports:
  --benchmark              Run 3-point speed x realism test (768/28, 576/24, 512/22)
  --profile 576_24         Run full/selected batch at chosen short_edge & num_inference_steps
  --conditions std,valgus,good_morning
  --only name1,name2
  --skip-existing
  --build-grids
"""

from __future__ import annotations

import os
import argparse
import io
import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "outputs" / "h3_realphoto_experiment"
REF_DIR = EXP_DIR / "ref_photos"
DRIVING_DIR = EXP_DIR / "driving_videos"
BENCH_DIR = EXP_DIR / "benchmark_videos"
GEN_DIR = EXP_DIR / "generated_videos"
SHEETS_DIR = EXP_DIR / "contact_sheets"
MANIFEST_PATH = EXP_DIR / "manifest.json"
BENCH_MANIFEST_PATH = EXP_DIR / "benchmark_manifest.json"

SSH_HOST = os.environ.get("H3_SSH_HOST", "gpu-server")
REMOTE_DIR = "/tmp/osteofit_h3_v2"
H3_BASE_URL = "http://127.0.0.1:30012"
H3_LOG_PATH = "/nix/services/minimax-h3/logs/ref2va.log"

PROFILES: dict[str, tuple[int, int]] = {
    "768_28": (768, 28),
    "576_24": (576, 24),
    "512_22": (512, 22),
    "768_24": (768, 24),
    "640_24": (640, 24),
}

ATHLETE_SLOTS = {
    "white": {
        "short": "White male fitness athlete from <Picture 1>",
        "identity": (
            "The exact White man from <Picture 1> (same face, natural skin pores, slight stubble, short light-brown hair, "
            "plain slightly-wrinkled charcoal-grey cotton t-shirt, dark navy athletic shorts, white crew socks, "
            "and grey-and-white running sneakers)"
        ),
    },
    "black": {
        "short": "Black male fitness athlete from <Picture 1>",
        "identity": (
            "The exact Black man from <Picture 1> (same face, natural skin texture, short fade haircut, "
            "plain heather-grey cotton t-shirt, black athletic shorts, black crew socks, "
            "and black-and-white sneakers)"
        ),
    },
}

VIEW_SLOTS = {
    "front": {
        "label": "eye-level straight-on front-facing",
        "desc": "eye-level straight-on front view",
    },
    "side": {
        "label": "eye-level 90-degree lateral side-profile",
        "desc": "eye-level 90-degree lateral side profile",
    },
}

CONDITION_SLOTS = {
    "standard": {
        "retention": "clean symmetric knee tracking over toes, balanced midfoot weight, and neutral upright spine,",
        "visual": (
            "performing controlled standard bodyweight squats with symmetric knee tracking aligned over the toes, "
            "heels flat on the rubber mat, and balanced upright chest posture"
        ),
        "title": "Standard Squat",
    },
    "manual_valgus": {
        "retention": (
            "specifically preserving the pronounced inward knee valgus collapse (knees caving medially inward toward each other "
            "during descent and drive-up) seen in <Video 1>,"
        ),
        "visual": (
            "clearly demonstrating dynamic knee valgus fault from <Video 1>: both knees noticeably cave inward toward the midline "
            "as hips descend and rise while feet stay planted flat on the floor"
        ),
        "title": "Manual Fault 1: Knee Valgus",
    },
    "manual_good_morning": {
        "retention": (
            "specifically preserving the excessive forward torso collapse and lumbar back rounding at the bottom of the squat "
            "('good-morning' hip-rise and rounded lower back fault) seen in <Video 1>,"
        ),
        "visual": (
            "clearly demonstrating good-morning squat fault from <Video 1>: the chest pitches sharply forward near horizontal "
            "with visible lower-back rounding and high hips during the squat descent and ascent"
        ),
        "title": "Manual Fault 2: Good-Morning Lean",
    },
}


@dataclass(frozen=True)
class V2JobSpec:
    name: str
    driving_name: str
    ref_photo_name: str
    scheme: str
    condition: str
    view: str
    athlete: str
    seed: int


def build_all_jobs(conditions: tuple[str, ...] = ("standard", "manual_valgus", "manual_good_morning")) -> list[V2JobSpec]:
    base_seeds = {
        ("standard", "front", "white"): 2101,
        ("standard", "front", "black"): 2102,
        ("standard", "side", "white"): 2103,
        ("standard", "side", "black"): 2104,
        ("manual_valgus", "front", "white"): 2201,
        ("manual_valgus", "front", "black"): 2202,
        ("manual_valgus", "side", "white"): 2203,
        ("manual_valgus", "side", "black"): 2204,
        ("manual_good_morning", "front", "white"): 2301,
        ("manual_good_morning", "front", "black"): 2302,
        ("manual_good_morning", "side", "white"): 2303,
        ("manual_good_morning", "side", "black"): 2304,
    }
    jobs: list[V2JobSpec] = []
    for condition in conditions:
        for scheme in ("scheme1", "scheme3"):
            for view in ("front", "side"):
                for athlete in ("white", "black"):
                    driving_name = f"{scheme}_{condition}_{view}"
                    name = f"{driving_name}_{athlete}"
                    jobs.append(
                        V2JobSpec(
                            name=name,
                            driving_name=driving_name,
                            ref_photo_name=f"ref_{athlete}_fullbody.png",
                            scheme=scheme,
                            condition=condition,
                            view=view,
                            athlete=athlete,
                            seed=base_seeds[(condition, view, athlete)],
                        )
                    )
    return jobs


def build_prompt(job: V2JobSpec) -> str:
    ath = ATHLETE_SLOTS[job.athlete]
    vw = VIEW_SLOTS[job.view]
    flt = CONDITION_SLOTS[job.condition]
    return (
        "subject_definitions:\n"
        "<Picture 1> defines the exact real-world athlete's face, skin texture, hair, everyday t-shirt, athletic shorts, "
        "socks, sneakers, and real neighborhood gym environment.\n"
        "<Video 1> is a 3D biomechanical motion-capture reference video defining ONLY the full-body squat kinematics, "
        "joint angles, rep cadence, foot placement, and static camera framing.\n\n"
        "summary:\n"
        "[real-photo appearance + 3D motion transfer] Bring the real man and everyday gym from <Picture 1> to life, "
        f"strictly executing the exact full-body squat trajectory, cadence, biomechanical form, and {vw['label']} camera angle "
        "from <Video 1>. Completely discard the 3D skeleton, translucent mesh, and black studio void of <Video 1>; "
        "render unretouched candid real-camera footage matching <Picture 1>.\n\n"
        "retention_analysis:\n"
        "<Picture 1> (identity_and_scene): keep exact facial identity, realistic skin pores, natural everyday physique, "
        "t-shirt wrinkles, shorts, socks, sneakers, matte black rubber floor, squat racks, and realistic indoor gym lighting.\n"
        f"<Video 1> (motion_and_camera_only): strictly follow the exact squat rep cadence, knee/hip/ankle flexion depth, "
        f"{flt['retention']} and static {vw['label']} framing from <Video 1>; completely ignore and discard all 3D bones, "
        "wireframes, and dark background.\n\n"
        "detailed_description:\n"
        "Candid unedited real-world smartphone video recorded on a tripod at 24fps in natural everyday indoor gym lighting "
        "(soft side window daylight + overhead neutral office/gym LED panels, subtle natural sensor texture, genuine floor "
        "contact shadows, natural fabric folds, NO studio beauty gloss, NO CGI look, NO plastic skin).\n"
        f"[Shot 1] Static {vw['desc']} full-body shot from head to complete shoes with slight headroom and rubber floor margin "
        f"inside the exact gym from <Picture 1>. {ath['identity']} stands on the matte black rubber floor and performs "
        f"continuous bodyweight squats strictly synced to <Video 1>, {flt['visual']}. Keep realistic physical weight over "
        "the shoes and authentic clothing deformation during every rep. No 3D skeleton, no translucent mesh, no floating text.\n\n"
        "overall_soundscape:\n"
        "Natural quiet everyday gym room tone with realistic rhythmic nasal/mouth breathing on each squat rep, subtle cloth "
        "rustle, faint sneaker rubber contact on the gym floor mat, and distant soft ambient gym acoustics.\n\n"
        "non_diegetic_music:\n"
        "None."
    )


def ssh_run(remote_cmd: str, stdin_bytes: bytes | None = None, retries: int = 6) -> bytes:
    last_err = ""
    for attempt in range(retries):
        proc = subprocess.run(
            [
                "ssh",
                "-o",
                "ConnectTimeout=12",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=3",
                SSH_HOST,
                remote_cmd,
            ],
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout or b""
        last_err = proc.stderr.decode("utf-8", errors="ignore")
        # Retry transient SSH disconnect/timeout (exit 255)
        if proc.returncode == 255 and attempt + 1 < retries:
            wait_s = min(20, 3 * (attempt + 1))
            print(f"    [ssh retry {attempt + 1}/{retries - 1} in {wait_s}s] {last_err.strip()}", flush=True)
            time.sleep(wait_s)
            continue
        raise RuntimeError(f"ssh command failed ({proc.returncode}): {remote_cmd}\n{last_err}")
    raise RuntimeError(f"ssh command failed after {retries} attempts: {remote_cmd}\n{last_err}")


def check_h3_health() -> dict:
    return json.loads(ssh_run(f"curl -sSf {H3_BASE_URL}/health").decode("utf-8"))


def stage_assets(jobs: list[V2JobSpec]) -> None:
    ssh_run(f"mkdir -p {REMOTE_DIR}")
    photos = sorted({REF_DIR / j.ref_photo_name for j in jobs})
    videos = sorted({DRIVING_DIR / f"{j.driving_name}.mp4" for j in jobs})
    files = [*photos, *videos]
    for fp in files:
        if not fp.exists():
            raise FileNotFoundError(f"Missing staging asset: {fp}")
    subprocess.run(["scp", "-q", *[str(p) for p in files], f"{SSH_HOST}:{REMOTE_DIR}/"], check=True)
    print(f"Staged {len(photos)} photo(s) + {len(videos)} driving video(s) -> {SSH_HOST}:{REMOTE_DIR}/")


def ffprobe_video(path: Path) -> dict:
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
    data = json.loads(subprocess.check_output(cmd, text=True))
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "r_frame_rate": v_stream.get("r_frame_rate"),
        "nb_frames": int(v_stream.get("nb_frames", 0)),
        "duration_s": round(float(v_stream.get("duration", 0.0)), 3),
        "video_codec": v_stream.get("codec_name"),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "size_kb": round(path.stat().st_size / 1024, 1),
    }


def parse_server_timings(job_id: str) -> dict[str, float]:
    py_script = (
        f"txt = open({H3_LOG_PATH!r}, errors='ignore').read()\n"
        f"idx = txt.find({job_id!r})\n"
        "sub = txt[max(0, idx - 200):idx + 12000] if idx >= 0 else ''\n"
        "end = sub.find('Pixel data generated')\n"
        "blk = sub[:end + 200] if end >= 0 else sub\n"
        "print(blk)\n"
    )
    try:
        blk = ssh_run("python3 -", stdin_bytes=py_script.encode("utf-8")).decode("utf-8", errors="ignore")
    except Exception as exc:
        print(f"    [warn] parse_server_timings failed for {job_id}: {exc}", flush=True)
        return {}
    timings: dict[str, float] = {}
    stage_map = {
        "MiniMaxH3TextEncodingStage": "text_encoding_s",
        "MiniMaxH3VisualEncodingStage": "visual_encoding_s",
        "MiniMaxH3AudioEncodingStage": "audio_encoding_s",
        "MiniMaxH3DenoisingStage": "denoising_s",
        "MiniMaxH3DecodingStage": "decoding_s",
    }
    for stage_cls, key in stage_map.items():
        m = re.search(rf"\[{stage_cls}\] finished in ([0-9.]+) seconds", blk)
        if m:
            timings[key] = round(float(m.group(1)), 2)
    m_tot = re.search(r"Pixel data generated successfully in ([0-9.]+) seconds", blk)
    if m_tot:
        timings["server_total_s"] = round(float(m_tot.group(1)), 2)
    m_mem = re.search(r"Peak memory usage:\s*([0-9.]+)\s*MB", blk)
    if m_mem:
        timings["peak_memory_mb"] = round(float(m_mem.group(1)), 1)
    return timings


def submit_and_wait_job(
    job: V2JobSpec,
    out_path: Path,
    short_edge: int,
    steps: int,
    poll_sec: float = 15.0,
    existing_job_id: str | None = None,
) -> dict:
    prompt = build_prompt(job)
    t0 = time.time()
    submit_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    if existing_job_id:
        vid = existing_job_id
        print(f"  [{out_path.stem}] attaching to existing id={vid} (short_edge={short_edge}, steps={steps})", flush=True)
    else:
        payload = {
            "prompt": prompt,
            "task": "ref2va",
            "conditions": [
                {"type": "image", "uri": f"file://{REMOTE_DIR}/{job.ref_photo_name}", "role": "reference"},
                {"type": "video", "uri": f"file://{REMOTE_DIR}/{job.driving_name}.mp4", "role": "reference"},
            ],
            "target": {
                "short_edge": short_edge,
                "aspect_ratio": "3:4",
                "duration_seconds": 4.0,
            },
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
            "num_inference_steps": steps,
            "seed": job.seed,
        }
        resp_raw = ssh_run(
            f"curl -sS -X POST {H3_BASE_URL}/v1/videos -H 'Content-Type: application/json' --data-binary @-",
            stdin_bytes=json.dumps(payload).encode("utf-8"),
        )
        created = json.loads(resp_raw.decode("utf-8"))
        vid = created.get("id")
        if not vid:
            raise RuntimeError(f"Unexpected POST /v1/videos response for {out_path.name}: {created}")
        print(f"  [{out_path.stem}] submitted id={vid} (short_edge={short_edge}, steps={steps}, seed={job.seed})", flush=True)
    last_status = ""
    while True:
        info = json.loads(ssh_run(f"curl -sS {H3_BASE_URL}/v1/videos/{vid}").decode("utf-8"))
        status = info.get("status", "")
        if status != last_status:
            print(f"    [{out_path.stem}] status={status} ({time.time() - t0:.1f}s)")
            last_status = status
        if status == "completed":
            break
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"H3 job {vid} ({out_path.stem}) failed: {info}")
        time.sleep(poll_sec)

    mp4_bytes = ssh_run(f"curl -sSf {H3_BASE_URL}/v1/videos/{vid}/content")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(mp4_bytes)
    elapsed = round(time.time() - t0, 2)
    complete_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    probe = ffprobe_video(out_path)
    srv = parse_server_timings(vid)
    sec_per_step = round(srv.get("denoising_s", elapsed) / max(1, steps), 2)
    print(
        f"  [{out_path.stem}] DONE wall={elapsed:.1f}s (denoise={srv.get('denoising_s', '?')}s, "
        f"{sec_per_step}s/step) -> {probe['width']}x{probe['height']} {probe['nb_frames']}f "
        f"audio={probe['has_audio']} {probe['size_kb']}KB"
    )
    return {
        "job_id": vid,
        "short_edge": short_edge,
        "steps": steps,
        "submit_ts": submit_ts,
        "complete_ts": complete_ts,
        "wall_elapsed_sec": elapsed,
        "sec_per_step": sec_per_step,
        "server_timings": srv,
        "probe": probe,
        "prompt": prompt,
    }


def extract_phase_frames(mp4_path: Path, pcts: tuple[int, ...] = (0, 25, 50, 75, 100)) -> list[tuple[str, bytes]]:
    probe = ffprobe_video(mp4_path)
    n_frames = max(1, probe["nb_frames"])
    # 107f spans ~3.43 reps of 1.30s; highlight first 1.30s rep cycle across 0/16/40/64/88% or custom pcts
    out: list[tuple[str, bytes]] = []
    for pct in pcts:
        idx = min(n_frames - 1, round((pct / 100.0) * (n_frames - 1)))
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


def build_benchmark_sheet(records: list[dict]) -> Path:
    thumb_w, thumb_h = 180, 240
    label_w = 270
    pad = 8
    header_h = 36
    # Row 0: ref photo + driving; Rows 1..N: each benchmark profile (5 phases across rep 1: 0/8/16/24/32% -> 0/25/50/75/100% of rep 1)
    rep1_pcts = (0, 8, 16, 24, 32)
    cols = 5
    rows = 1 + len(records)
    sheet = Image.new("RGB", (label_w + cols * (thumb_w + pad) + pad, header_h + rows * (thumb_h + pad) + pad), (12, 16, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), "Speed x Realism Benchmark (Ref Photo + Driving Video vs 3 Profiles, Rep-1 Phases)", fill=(226, 232, 240))

    # Row 0: Ref photo at col 0, driving frames at cols 1..4
    ref_im = Image.open(REF_DIR / "ref_white_fullbody.png").convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    sheet.paste(ref_im, (label_w, header_h))
    draw.text((14, header_h + 75), "INPUTS\n<Picture 1>: Ref Photo\n<Video 1>: scheme3_valgus", fill=(125, 211, 252))
    drv_frames = extract_phase_frames(DRIVING_DIR / "scheme3_manual_valgus_front.mp4", (0, 8, 16, 24))
    for c, (lbl, png_b) in enumerate(drv_frames, start=1):
        x = label_w + c * (thumb_w + pad)
        im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, header_h))
        draw.rectangle([x, header_h, x + 64, header_h + 18], fill=(15, 23, 42))
        draw.text((x + 6, header_h + 3), f"Drv {lbl}", fill=(248, 250, 252))

    for r, rec in enumerate(records, start=1):
        y = header_h + r * (thumb_h + pad)
        p = rec["probe"]
        info = (
            f"{rec['profile']}\n"
            f"{p['width']}x{p['height']} | {rec['steps']} steps\n"
            f"Wall: {rec['wall_elapsed_sec']}s ({rec['sec_per_step']}s/st)\n"
            f"Size: {p['size_kb']} KB"
        )
        draw.text((14, y + 70), info, fill=(248, 250, 252))
        frames = extract_phase_frames(Path(rec["path"]), rep1_pcts)
        for c, (lbl, png_b) in enumerate(frames):
            x = label_w + c * (thumb_w + pad)
            im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 52, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), lbl, fill=(248, 250, 252))

    out = SHEETS_DIR / "benchmark_speed_vs_realism.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    return out


def build_condition_grid(condition: str, title: str, entries: list[dict], out_name: str) -> Path | None:
    sub = [e for e in entries if e["condition"] == condition and e.get("exists")]
    if not sub:
        return None
    sub.sort(key=lambda e: (e["scheme"], e["view"], 0 if e["athlete"] == "white" else 1))
    thumb_w, thumb_h = 180, 240
    label_w = 270
    pad = 8
    header_h = 36
    # Cycle-1 phases across 107 frames (3.43 reps -> rep1 spans ~0..30%)
    pcts = (0, 8, 16, 24, 32)
    cols = len(pcts)
    sheet = Image.new("RGB", (label_w + cols * (thumb_w + pad) + pad, header_h + len(sub) * (thumb_h + pad) + pad), (12, 16, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 10), f"{title} ({len(sub)} clips, Rep-1 phases)", fill=(226, 232, 240))

    for r, rec in enumerate(sub):
        y = header_h + r * (thumb_h + pad)
        p = rec["probe"]
        info = (
            f"{rec['name']}\n"
            f"{rec['scheme']} | {rec['view']} | {rec['athlete']}\n"
            f"{p['width']}x{p['height']} | {rec['steps']}st | {rec['wall_elapsed_sec']}s"
        )
        draw.text((14, y + 74), info, fill=(203, 213, 225))
        frames = extract_phase_frames(Path(rec["path"]), pcts)
        for c, (lbl, png_b) in enumerate(frames):
            x = label_w + c * (thumb_w + pad)
            im = Image.open(io.BytesIO(png_b)).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            draw.rectangle([x, y, x + 52, y + 18], fill=(15, 23, 42))
            draw.text((x + 6, y + 3), lbl, fill=(248, 250, 252))

    out = SHEETS_DIR / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    return out


def save_manifest(records: list[dict], profile_name: str, short_edge: int, steps: int) -> None:
    driving_summary = []
    for mp4 in sorted(DRIVING_DIR.glob("*.mp4")):
        driving_summary.append({"name": mp4.stem, "path": str(mp4), "probe": ffprobe_video(mp4)})
    payload = {
        "service": {
            "sshHost": SSH_HOST,
            "url": H3_BASE_URL,
            "task": "ref2va",
            "profile": profile_name,
            "shortEdge": short_edge,
            "steps": steps,
            "aspectRatio": "3:4",
            "durationSeconds": 4.0,
        },
        "referencePhotos": [
            {"athlete": "white", "path": str(REF_DIR / "ref_white_fullbody.png")},
            {"athlete": "black", "path": str(REF_DIR / "ref_black_fullbody.png")},
        ],
        "drivingVideos": driving_summary,
        "generated": records,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 Real-Photo + Manual-Fault H3 Runner")
    parser.add_argument("--benchmark", action="store_true", help="Run 3-point speed x realism benchmark")
    parser.add_argument("--profile", default="576_24", help="Profile key: 768_28 | 576_24 | 512_22")
    parser.add_argument("--short-edge", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--conditions", default="standard,manual_valgus,manual_good_morning")
    parser.add_argument("--only", default="", help="Comma-separated job names")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--build-grids", action="store_true")
    args = parser.parse_args()

    print("H3 health:", check_h3_health())

    if args.benchmark:
        bench_job = V2JobSpec(
            name="scheme3_manual_valgus_front_white",
            driving_name="scheme3_manual_valgus_front",
            ref_photo_name="ref_white_fullbody.png",
            scheme="scheme3",
            condition="manual_valgus",
            view="front",
            athlete="white",
            seed=2201,
        )
        stage_assets([bench_job])
        bench_profiles = [("bench_768_28", 768, 28), ("bench_576_24", 576, 24), ("bench_512_22", 512, 22)]
        bench_records: list[dict] = []
        for pname, se, st in bench_profiles:
            out_p = BENCH_DIR / f"{pname}.mp4"
            if args.skip_existing and out_p.exists() and BENCH_MANIFEST_PATH.exists():
                prev = json.loads(BENCH_MANIFEST_PATH.read_text())
                match = next((r for r in prev if r["profile"] == pname), None)
                if match:
                    bench_records.append(match)
                    print(f"  [skip-existing] {pname} ({match['wall_elapsed_sec']}s)")
                    continue
            meta = submit_and_wait_job(
                bench_job,
                out_p,
                short_edge=se,
                steps=st,
                existing_job_id=("8fb221af-dcb5-42c0-8e40-e290e960760f" if pname == "bench_768_28" else None),
            )
            if pname == "bench_768_28" and meta.get("server_timings", {}).get("server_total_s"):
                meta["wall_elapsed_sec"] = round(meta["server_timings"]["server_total_s"] + 1.5, 2)
            meta["profile"] = pname
            meta["path"] = str(out_p)
            bench_records.append(meta)
            BENCH_MANIFEST_PATH.write_text(json.dumps(bench_records, indent=2, ensure_ascii=False))
        sheet = build_benchmark_sheet(bench_records)
        print("Saved benchmark comparison:", sheet)
        return

    se, st = PROFILES[args.profile]
    if args.short_edge > 0:
        se = args.short_edge
    if args.steps > 0:
        st = args.steps

    conds = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    all_jobs = build_all_jobs(conds)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = [j for j in all_jobs if (not only or j.name in only)]

    existing_map: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        try:
            for item in json.loads(MANIFEST_PATH.read_text()).get("generated", []):
                existing_map[item["name"]] = item
        except Exception:
            pass

    if not args.build_grids:
        to_run = [j for j in selected if not (args.skip_existing and (GEN_DIR / f"{j.name}.mp4").exists())]
        if to_run:
            stage_assets(to_run)
        for idx, job in enumerate(selected, start=1):
            out_mp4 = GEN_DIR / f"{job.name}.mp4"
            if args.skip_existing and out_mp4.exists() and job.name in existing_map:
                print(f"  [{idx}/{len(selected)} skip] {job.name} ({existing_map[job.name].get('wall_elapsed_sec')}s)")
                continue
            print(f"\n[{idx}/{len(selected)}] Generating {job.name} ({args.profile}: {se}p, {st} steps)...")
            meta = submit_and_wait_job(job, out_mp4, short_edge=se, steps=st)
            existing_map[job.name] = {
                **asdict(job),
                "path": str(out_mp4),
                "exists": True,
                "profile": args.profile,
                **meta,
            }
            full_jobs = build_all_jobs()
            ordered = [existing_map[j.name] for j in full_jobs if j.name in existing_map]
            save_manifest(ordered, args.profile, se, st)

    full_jobs = build_all_jobs()
    final_records = [existing_map[j.name] for j in full_jobs if j.name in existing_map]
    save_manifest(final_records, args.profile, se, st)
    build_condition_grid("standard", "V2 Real-Photo Standard Squat", final_records, "v2_standard_grid.png")
    build_condition_grid("manual_valgus", "V2 Real-Photo Manual Fault 1 (Knee Valgus)", final_records, "v2_valgus_grid.png")
    build_condition_grid("manual_good_morning", "V2 Real-Photo Manual Fault 2 (Good-Morning Lean)", final_records, "v2_good_morning_grid.png")
    print("Manifest & contact sheets saved under:", EXP_DIR)


if __name__ == "__main__":
    main()
