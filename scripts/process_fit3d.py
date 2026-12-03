"""Batch converter for Fit3D 47-exercise optical MoCap dataset -> Scheme 1 (OpenSim) & Scheme 3 (Meta MHR).

Expected Fit3D layout:
  data/fit3d/train/<subject>/
    ├── joints3d_25/<exercise>.json
    ├── smplx/<exercise>.json
    └── rep_ann/<exercise>.json  (optional)

Usage:
  conda run -n osteofit_bio python scripts/process_fit3d.py --fit3d-root data/fit3d --subject s03 --exercises all --engines opensim,mhr
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OSIM_DIR = ROOT / "data" / "opensim"
PUBLIC_MODELS = ROOT / "public" / "models"

# Fit3D Human3.6M-25 / OpenPose-style 25-joint layout mapping (0..24):
# 0: pelvis, 1: l_hip, 2: l_knee, 3: l_ankle, 4: r_hip, 5: r_knee, 6: r_ankle,
# 7: spine, 8: thorax, 9: neck, 10: head, 11: l_shoulder, 12: l_elbow, 13: l_wrist,
# 14: r_shoulder, 15: r_elbow, 16: r_wrist, ... 17..24: hands/toes (varies by release)
FIT3D_TO_TARGET_MAP = {
    "pelvis": 0,
    "hip_l": 1,
    "knee_l": 2,
    "ankle_l": 3,
    "hip_r": 4,
    "knee_r": 5,
    "ankle_r": 6,
    "lumbar": 7,
    "chest": 8,
    "head": 10,
    "shoulder_l": 11,
    "elbow_l": 12,
    "wrist_l": 13,
    "shoulder_r": 14,
    "elbow_r": 15,
    "wrist_r": 16,
}

VIRTUAL_MARKER_NAMES = [
    ("pelvis", "pelvis", [0.0, 0.0, 0.0]),
    ("hip_r", "pelvis", [-0.07, -0.09, 0.10]),
    ("hip_l", "pelvis", [-0.07, -0.09, -0.10]),
    ("knee_r", "femur_r", [0.0, -0.40, 0.0]),
    ("knee_l", "femur_l", [0.0, -0.40, 0.0]),
    ("ankle_r", "tibia_r", [0.0, -0.40, 0.0]),
    ("ankle_l", "tibia_l", [0.0, -0.40, 0.0]),
    ("lumbar", "torso", [0.0, 0.05, 0.0]),
    ("chest", "torso", [0.0, 0.30, 0.0]),
    ("shoulder_r", "torso", [0.0, 0.38, 0.18]),
    ("shoulder_l", "torso", [0.0, 0.38, -0.18]),
    ("elbow_r", "humerus_r", [0.0, -0.32, 0.0]),
    ("elbow_l", "humerus_l", [0.0, -0.32, 0.0]),
    ("wrist_r", "radius_r", [0.0, -0.25, 0.0]),
    ("wrist_l", "radius_l", [0.0, -0.25, 0.0]),
]


def slice_single_repetition(
    j3d: np.ndarray,
    rep_ann_path: Path,
    fps_src: float = 50.0,
    target_fps: float = 30.0,
) -> tuple[np.ndarray, float]:
    """Slice one clean exercise cycle using Fit3D rep_ann if available, resampled to target_fps."""
    n_total = len(j3d)
    start_f, end_f = 0, min(n_total - 1, 150)

    if rep_ann_path.exists():
        ann = json.loads(rep_ann_path.read_text(encoding="utf-8"))
        reps = ann if isinstance(ann, list) else ann.get("reps", [])
        if reps:
            mid_rep = reps[len(reps) // 2]
            if isinstance(mid_rep, (list, tuple)) and len(mid_rep) >= 2:
                start_f, end_f = int(mid_rep[0]), int(mid_rep[1])
            elif isinstance(mid_rep, dict):
                start_f = int(mid_rep.get("start", 0))
                end_f = int(mid_rep.get("end", min(n_total - 1, 150)))

    start_f = max(0, min(start_f, n_total - 2))
    end_f = max(start_f + 10, min(end_f, n_total - 1))
    seg = j3d[start_f : end_f + 1]
    dur = float(len(seg) - 1) / fps_src
    out_frames = max(24, int(round(dur * target_fps)))
    src_idx = np.linspace(0, len(seg) - 1, out_frames)
    resampled = np.zeros((out_frames, seg.shape[1], 3), dtype=np.float64)
    for j in range(seg.shape[1]):
        for d in range(3):
            resampled[:, j, d] = np.interp(src_idx, np.arange(len(seg)), seg[:, j, d])
    return resampled, dur


def fit3d_to_threejs_coords(pts: np.ndarray) -> np.ndarray:
    """Convert Fit3D Z-up (Vicon world: X right, Y forward, Z up) to Three.js Y-up (+Z fwd)."""
    out = np.empty_like(pts)
    out[..., 0] = -pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = pts[..., 1]
    return out


def extract_target_frames(j3d_three: np.ndarray) -> list[dict[str, list[float]]]:
    """Build 18-joint target frame dicts compatible with build_opensim_assets & build_mhr_assets."""
    frames: list[dict[str, list[float]]] = []
    # Ground rigidly so min ankle/foot height is near 0.075 m
    min_ankle_y = float(min(j3d_three[:, 3, 1].min(), j3d_three[:, 6, 1].min()))
    dy = 0.075 - min_ankle_y
    p0 = j3d_three[0, 0]
    shift = np.array([-p0[0], dy, -p0[2]], dtype=np.float64)

    for f in range(len(j3d_three)):
        pts = j3d_three[f] + shift[None, :]
        d: dict[str, list[float]] = {}
        for k, idx in FIT3D_TO_TARGET_MAP.items():
            d[k] = [round(float(x), 5) for x in pts[idx]]
        # Estimate toe_r/toe_l forward (+Z) of ankles if 25-joint toes aren't indexed
        for side, ank_k in (("r", "ankle_r"), ("l", "ankle_l")):
            ank = np.array(d[ank_k])
            d[f"toe_{side}"] = [round(float(ank[0]), 5), round(float(max(0.02, ank[1] - 0.045)), 5), round(float(ank[2] + 0.145), 5)]
        frames.append(d)
    return frames


def write_trc(target_frames: list[dict[str, list[float]]], fps: float, trc_path: Path) -> None:
    """Write virtual markers in OpenSim (+X fwd, +Y up, +Z right) .trc format."""
    m_names = [m[0] for m in VIRTUAL_MARKER_NAMES]
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{trc_path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{fps:.1f}\t{fps:.1f}\t{len(target_frames)}\t{len(m_names)}\tm\t{fps:.1f}\t1\t{len(target_frames)}",
        "Frame#\tTime\t" + "\t\t\t".join(m_names) + "\t\t",
        "\t\t" + "\t".join([f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(len(m_names))]),
        "",
    ]
    for f, fr in enumerate(target_frames):
        t = f / fps
        vals = [f"{f + 1}", f"{t:.5f}"]
        for mname in m_names:
            x, y, z = fr[mname]
            # Inverse of R_OSIM_TO_THREE: osim_x = z, osim_y = y, osim_z = -x
            vals.extend([f"{z:.5f}", f"{y:.5f}", f"{-x:.5f}"])
        lines.append("\t".join(vals))
    trc_path.write_text("\n".join(lines), encoding="utf-8")


def run_opensim_ik_on_fit3d(
    exercises: list[tuple[str, Path, Path]],
    fps: float = 30.0,
) -> list[dict]:
    import opensim
    from build_opensim_assets import MODEL_PATH, BODY_PARENTS, evaluate_clip, export_opensim_skeleton_glb

    opensim.Logger.setLevelString("Error")
    tmp_dir = OSIM_DIR / "fit3d_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Ensure model has virtual marker set for Fit3D joint IK
    base_model = opensim.Model(str(MODEL_PATH))
    mset = base_model.updMarkerSet()
    for mname, bname, loc in VIRTUAL_MARKER_NAMES:
        if not mset.contains(mname):
            mk = opensim.Marker(mname, base_model.getBodySet().get(bname), opensim.Vec3(*loc))
            mset.cloneAndAppend(mk)
    marked_osim = tmp_dir / "fit3d_marked.osim"
    base_model.printToXML(str(marked_osim))

    body_meshes = export_opensim_skeleton_glb(MODEL_PATH, PUBLIC_MODELS / "opensim-skeleton.glb")
    model = opensim.Model(str(MODEL_PATH))
    state = model.initSystem()

    out_clips = []
    for ex_name, j3d_path, rep_path in exercises:
        j3d_raw = np.array(json.loads(j3d_path.read_text(encoding="utf-8"))["joints3d_25"], dtype=np.float64)
        seg, dur = slice_single_repetition(j3d_raw, rep_path, fps_src=50.0, target_fps=fps)
        tframes = extract_target_frames(fit3d_to_threejs_coords(seg))
        trc_path = tmp_dir / f"{ex_name}.trc"
        mot_path = tmp_dir / f"{ex_name}.mot"
        write_trc(tframes, fps, trc_path)

        ik = opensim.InverseKinematicsTool()
        ik_model = opensim.Model(str(marked_osim))
        ik.setModel(ik_model)
        ik.setMarkerDataFileName(str(trc_path))
        ik.setStartTime(0.0)
        ik.setEndTime(max(0.1, (len(tframes) - 1) / fps))
        ik.setOutputMotionFileName(str(mot_path))
        task_set = ik.getIKTaskSet()
        for mname, _, _ in VIRTUAL_MARKER_NAMES:
            task = opensim.IKMarkerTask()
            task.setName(mname)
            task.setApply(True)
            task.setWeight(2.0 if "ankle" in mname or "knee" in mname else 1.0)
            task_set.cloneAndAppend(task)
        ik.run()

        spec = {
            "id": f"fit3d_{ex_name}",
            "name": f"{ex_name}（Fit3D 光学动捕）",
            "enName": ex_name.replace("_", " ").title(),
            "sourceLabel": f"Fit3D Vicon 12-Cam MoCap ({ex_name})",
            "description": "Fit3D 实验室 12 机位光学动捕切片，经 OpenSim InverseKinematicsTool 求解。",
            "mot_path": mot_path,
            "mode": "fit3d",
        }
        c_json, _ = evaluate_clip(model, state, body_meshes, spec, target_fps=fps)
        out_clips.append(c_json)
        print(f"  [OpenSim Fit3D] {ex_name}: {c_json['frameCount']} frames, footSlide={c_json['metrics']['footSlideMm']}mm")
    return out_clips


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Fit3D exercises to OpenSim & Meta MHR studio assets.")
    parser.add_argument("--fit3d-root", type=Path, default=ROOT / "data" / "fit3d")
    parser.add_argument("--subject", type=str, default="s03")
    parser.add_argument("--exercises", type=str, default="all", help="'all' or comma-separated action names")
    parser.add_argument("--engines", type=str, default="opensim,mhr", help="Comma-separated: opensim,mhr")
    args = parser.parse_args()

    subj_dir = args.fit3d_root / "train" / args.subject
    j3d_dir = subj_dir / "joints3d_25"
    rep_dir = subj_dir / "rep_ann"
    if not j3d_dir.exists():
        raise SystemExit(
            f"Fit3D directory not found: {j3d_dir}\n"
            "Download Fit3D Training Set from https://fit3d.imar.ro/download and extract into data/fit3d/"
        )

    files = sorted(j3d_dir.glob("*.json"))
    if args.exercises.strip().lower() != "all":
        wanted = {x.strip() for x in args.exercises.split(",") if x.strip()}
        files = [f for f in files if f.stem in wanted]
    if not files:
        raise SystemExit(f"No matching Fit3D exercise JSON files in {j3d_dir}")

    exercises = [(f.stem, f, rep_dir / f"{f.stem}.json") for f in files]
    engines = {e.strip().lower() for e in args.engines.split(",")}
    print(f"Found {len(exercises)} Fit3D exercises for subject {args.subject}; engines={sorted(engines)}")

    if "opensim" in engines:
        clips = run_opensim_ik_on_fit3d(exercises)
        bundle_path = PUBLIC_MODELS / "opensim-motions.json"
        existing = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else {"schemaVersion": 1, "clips": []}
        by_id = {c["id"]: c for c in existing.get("clips", [])}
        for c in clips:
            by_id[c["id"]] = c
        existing["clips"] = list(by_id.values())
        bundle_path.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")

    if "mhr" in engines:
        import torch
        torch.set_num_threads(1)
        from mhr import MHR
        from build_mhr_assets import (
            MHR_ASSETS_DIR,
            fit_sequence_to_targets,
            fit_subject_proportions,
            mat4_to_local8_np,
            measure_frame_angles,
            state8_to_mat4_np,
        )

        model = MHR.from_files(MHR_ASSETS_DIR, device="cpu", lod=4, wants_pose_correctives=False)
        names = list(model.character_torch.skeleton.joint_names)
        parents = [int(p) for p in model.character_torch.skeleton.joint_parents.tolist()]
        name_to_idx = {n: i for i, n in enumerate(names)}
        J = len(names)

        # Extract target frames for each Fit3D exercise
        all_targets = []
        for ex_name, j3d_path, rep_path in exercises:
            j3d_raw = np.array(json.loads(j3d_path.read_text(encoding="utf-8"))["joints3d_25"], dtype=np.float64)
            seg, dur = slice_single_repetition(j3d_raw, rep_path, fps_src=50.0, target_fps=30.0)
            tframes = extract_target_frames(fit3d_to_threejs_coords(seg))
            all_targets.append((ex_name, dur, tframes))

        identity, base_scale = fit_subject_proportions(model, name_to_idx, all_targets[0][2][0])
        mhr_manifest_path = PUBLIC_MODELS / "mhr-motions.json"
        mhr_bin_path = PUBLIC_MODELS / "mhr-motions.bin"
        manifest = json.loads(mhr_manifest_path.read_text(encoding="utf-8"))
        bin_bytes = bytearray(mhr_bin_path.read_bytes())

        existing_ids = {c["id"]: i for i, c in enumerate(manifest["clips"])}
        for ex_name, dur, tframes in all_targets:
            verts_seq, st_seq, mpjpe_mm, solve_sec = fit_sequence_to_targets(
                model, name_to_idx, identity, base_scale, tframes, is_walking=False, steps=350
            )
            verts_m = verts_seq.numpy() * 0.01
            min_y = float(verts_m[:, :, 1].min())
            max_y = float(verts_m[:, :, 1].max())
            dy = -min_y
            T = len(tframes)
            packed = np.zeros((T, J, 8), dtype=np.float32)
            angles = []
            for f in range(T):
                st_f = st_seq[f].numpy().copy()
                st_f[:, 1] += dy * 100.0
                Mw = state8_to_mat4_np(st_f)
                packed[f] = mat4_to_local8_np(Mw, parents)
                angles.append(measure_frame_angles(Mw[:, :3, 3], name_to_idx))

            raw = np.ascontiguousarray(packed.reshape(-1), dtype=np.float32).tobytes()
            cid = f"fit3d_{ex_name}"
            byte_offset = len(bin_bytes)
            bin_bytes.extend(raw)
            entry = {
                "id": cid,
                "name": f"{ex_name}（Fit3D 光学动捕）",
                "fps": 30.0,
                "duration": round(dur, 3),
                "frameCount": T,
                "byteOffset": byte_offset,
                "jointCount": J,
                "metrics": {
                    "statureM": round(max_y - min_y, 3),
                    "mpjpeMm": round(mpjpe_mm, 1),
                    "footSlideMm": 0.0,
                    "footVerticalMm": 0.0,
                    "minKneeFlexDeg": round(min(a["kneeFlexR"] for a in angles), 1),
                    "maxKneeFlexDeg": round(max(a["kneeFlexR"] for a in angles), 1),
                    "maxHipFlexDeg": round(max(a["hipFlexR"] for a in angles), 1),
                    "jointCount": J,
                    "paramCount": 204,
                    "vertexCount": int(verts_m.shape[1]),
                    "faceCount": int(len(model.character_torch.mesh.faces)),
                    "solveTimeSec": round(solve_sec, 2),
                },
                "angles": angles,
            }
            if cid in existing_ids:
                manifest["clips"][existing_ids[cid]] = entry
            else:
                manifest["clips"].append(entry)
            print(f"  [MHR Fit3D] {ex_name}: MPJPE={mpjpe_mm:.1f}mm, solve={solve_sec:.2f}s")

        mhr_bin_path.write_bytes(bytes(bin_bytes))
        mhr_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
