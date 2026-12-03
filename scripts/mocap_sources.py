"""Extract standardized 3D virtual-marker trajectories from CMU MoCap BVH & Mesh2Motion GLB.

All output joint coordinates and orientation vectors are in Three.js world frame:
  +Z = forward, +Y = up, -X = subject right, +X = subject left, meters.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation, Slerp


# ---------------------------------------------------------------------------
# CMU BVH Parser & FK
# ---------------------------------------------------------------------------

def parse_bvh(path: Path) -> tuple[list[dict], float, np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    joints: list[dict] = []
    stack: list[int] = []
    motion_idx = -1

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s == "MOTION":
            motion_idx = idx
            break
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            ji = len(joints)
            joints.append(
                {
                    "name": s.split()[1],
                    "parent": stack[-1] if stack else -1,
                    "offset": np.zeros(3, dtype=np.float64),
                    "channels": [],
                }
            )
            stack.append(ji)
        elif s.startswith("End Site"):
            p = stack[-1]
            ji = len(joints)
            joints.append(
                {
                    "name": f"{joints[p]['name']}_End",
                    "parent": p,
                    "offset": np.zeros(3, dtype=np.float64),
                    "channels": [],
                }
            )
            stack.append(ji)
        elif s.startswith("OFFSET "):
            joints[stack[-1]]["offset"] = np.array([float(x) for x in s.split()[1:4]], dtype=np.float64)
        elif s.startswith("CHANNELS "):
            joints[stack[-1]]["channels"] = s.split()[2:]
        elif s == "}":
            stack.pop()

    if motion_idx < 0:
        raise RuntimeError(f"Invalid BVH file (missing MOTION): {path}")

    frame_time = float(lines[motion_idx + 2].split(":")[1])
    rows = [[float(x) for x in l.strip().split()] for l in lines[motion_idx + 3 :] if l.strip()]
    return joints, frame_time, np.array(rows, dtype=np.float64)


def _eval_bvh_fk(joints: list[dict], rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(rows)
    J = len(joints)
    pos = np.zeros((T, J, 3), dtype=np.float64)
    rot = np.zeros((T, J, 3, 3), dtype=np.float64)
    for f in range(T):
        col = 0
        for j, jt in enumerate(joints):
            p = jt["parent"]
            tr = jt["offset"].copy()
            axes = ""
            vals: list[float] = []
            for ch in jt["channels"]:
                v = float(rows[f, col])
                col += 1
                if ch == "Xposition":
                    tr[0] = v
                elif ch == "Yposition":
                    tr[1] = v
                elif ch == "Zposition":
                    tr[2] = v
                elif ch == "Xrotation":
                    axes += "X"
                    vals.append(v)
                elif ch == "Yrotation":
                    axes += "Y"
                    vals.append(v)
                elif ch == "Zrotation":
                    axes += "Z"
                    vals.append(v)
            R_loc = Rotation.from_euler(axes, vals, degrees=True).as_matrix() if axes else np.eye(3)
            if p < 0:
                pos[f, j] = tr
                rot[f, j] = R_loc
            else:
                pos[f, j] = pos[f, p] + rot[f, p] @ tr
                rot[f, j] = rot[f, p] @ R_loc
    return pos, rot


def _unit(v: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array(fallback, dtype=np.float64)
    return v / n


def _yaw_align_to_plus_z(pos: np.ndarray, rot: np.ndarray, fwd_xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate all 3D positions and orientation matrices around +Y so fwd_xz aligns with Three.js +Z."""
    f = np.array([fwd_xz[0], 0.0, fwd_xz[2]], dtype=np.float64)
    fn = float(np.linalg.norm(f))
    if fn < 1e-6:
        return pos.copy(), rot.copy()
    f /= fn
    yaw = math.atan2(-f[0], f[2])
    R_yaw = Rotation.from_rotvec([0.0, yaw, 0.0]).as_matrix()
    pos_out = pos @ R_yaw.T
    rot_out = np.einsum("ij,fjkab->fikab" if rot.ndim == 5 else "ij,fjk->fik", R_yaw, rot) if False else None
    rot_out = R_yaw[None, None, :, :] @ rot
    return pos_out, rot_out


def extract_cmu_bvh_markers(
    bvh_path: Path,
    t_start: float,
    t_end: float,
    target_fps: float = 30.0,
    opensim_scale_ref_m: float = 1.43,
    is_airborne: bool = False,
) -> tuple[list[dict[str, list[float]]], float]:
    """Extract 18-joint + orientation marker trajectories from CMU BVH in Three.js coordinates."""
    joints, frame_time, raw_data = parse_bvh(bvh_path)
    jm = {j["name"]: i for i, j in enumerate(joints)}

    # Frame 0 in cgspeed BVH is T-pose; frame 1+ is capture. Measure anatomical height from T-pose or standing.
    i0 = max(1, int(round(t_start / frame_time)))
    i1 = min(len(raw_data) - 1, int(round(t_end / frame_time)))
    if i1 <= i0 + 5:
        raise RuntimeError(f"BVH window [{t_start}, {t_end}] too short for {bvh_path.name}")

    duration = (i1 - i0) * frame_time
    n_out = max(24, int(round(duration * target_fps)))
    src_times = np.arange(i0, i1 + 1) * frame_time
    out_times = np.linspace(src_times[0], src_times[-1], n_out, endpoint=True)

    # Evaluate FK on the slice, then resample joint positions & key bone orientations cleanly
    pos_slice, rot_slice = _eval_bvh_fk(joints, raw_data[i0 : i1 + 1])

    # Low-pass filter 120Hz positions at 6 Hz before resampling to suppress optical jitter
    src_fps = 1.0 / frame_time
    if len(pos_slice) > 18:
        b, a = butter(4, min(0.85, 6.0 / (0.5 * src_fps)), btype="low")
        for j in range(pos_slice.shape[1]):
            for d in range(3):
                pos_slice[:, j, d] = filtfilt(b, a, pos_slice[:, j, d])

    pos_30 = np.zeros((n_out, pos_slice.shape[1], 3), dtype=np.float64)
    for j in range(pos_slice.shape[1]):
        for d in range(3):
            pos_30[:, j, d] = np.interp(out_times, src_times, pos_slice[:, j, d])

    rot_30 = np.zeros((n_out, pos_slice.shape[1], 3, 3), dtype=np.float64)
    for jname in ("Hips", "Spine1", "Spine"):
        if jname in jm:
            ji = jm[jname]
            slerp = Slerp(src_times, Rotation.from_matrix(rot_slice[:, ji]))
            rot_30[:, ji] = slerp(np.clip(out_times, src_times[0], src_times[-1])).as_matrix()

    # Scale uniformly to match LaiUhlrich2022 anatomical ankle_mid -> shoulder_mid + leg span
    p0 = pos_30[0]
    hip_r0, knee_r0, ank_r0 = p0[jm["RightUpLeg"]], p0[jm["RightLeg"]], p0[jm["RightFoot"]]
    hip_l0, knee_l0, ank_l0 = p0[jm["LeftUpLeg"]], p0[jm["LeftLeg"]], p0[jm["LeftFoot"]]
    sh_r0, sh_l0 = p0[jm["RightArm"]], p0[jm["LeftArm"]]
    leg_r = float(np.linalg.norm(knee_r0 - hip_r0) + np.linalg.norm(ank_r0 - knee_r0))
    leg_l = float(np.linalg.norm(knee_l0 - hip_l0) + np.linalg.norm(ank_l0 - knee_l0))
    trunk_h = float(np.linalg.norm(0.5 * (sh_r0 + sh_l0) - 0.5 * (hip_r0 + hip_l0)))
    raw_ref = 0.5 * (leg_r + leg_l) + trunk_h
    scale = opensim_scale_ref_m / max(raw_ref, 1e-4)
    pos_m = pos_30 * scale

    # Rotate around +Y so frame-0 BVH Hips forward (+Z) faces Three.js +Z
    fwd0 = rot_30[0, jm["Hips"], :, 2]
    pos_m, rot_m = _yaw_align_to_plus_z(pos_m, rot_30, fwd0)

    # Center XZ at frame-0 pelvis & ground lowest foot sole (~0.025m above ground at ankle/toe)
    p0_pelv = 0.5 * (pos_m[0, jm["RightUpLeg"]] + pos_m[0, jm["LeftUpLeg"]])
    pos_m[:, :, 0] -= p0_pelv[0]
    pos_m[:, :, 2] -= p0_pelv[2]

    toe_r_k = "RightToeBase_End" if "RightToeBase_End" in jm else "RightToeBase"
    toe_l_k = "LeftToeBase_End" if "LeftToeBase_End" in jm else "LeftToeBase"
    min_foot_y = float(
        min(
            pos_m[:, jm["RightFoot"], 1].min(),
            pos_m[:, jm["LeftFoot"], 1].min(),
            pos_m[:, jm[toe_r_k], 1].min(),
            pos_m[:, jm[toe_l_k], 1].min(),
        )
    )
    if is_airborne:
        pos_m[:, :, 1] += 0.015 - min_foot_y
    else:
        pos_m[:, :, 1] += 0.015 - min_foot_y

    # Build marker frame dicts
    frames: list[dict[str, list[float]]] = []
    for f in range(n_out):
        pf = pos_m[f]
        hr, hl = pf[jm["RightUpLeg"]], pf[jm["LeftUpLeg"]]
        kr, kl = pf[jm["RightLeg"]], pf[jm["LeftLeg"]]
        ar, al = pf[jm["RightFoot"]], pf[jm["LeftFoot"]]
        tr, tl = pf[jm["RightToeBase"]], pf[jm["LeftToeBase"]]
        sr, sl = pf[jm["RightArm"]], pf[jm["LeftArm"]]
        er, el = pf[jm["RightForeArm"]], pf[jm["LeftForeArm"]]
        wr, wl = pf[jm["RightHand"]], pf[jm["LeftHand"]]
        pelv = 0.5 * (hr + hl)
        chest = 0.5 * (sr + sl) * 0.75 + pelv * 0.25
        # Use anatomical lumbar blend between mid-hip and chest so CMU Hips sacral offset does not tilt pelvis backward
        lumb = 0.72 * pelv + 0.28 * chest
        head = pf[jm["Head"]] if "Head" in jm else 0.5 * (sr + sl) + np.array([0.0, 0.28, 0.0])

        pelv_fwd = _unit(rot_m[f, jm["Hips"], :, 2])
        torso_key = "Spine1" if "Spine1" in jm else ("Spine" if "Spine" in jm else "Hips")
        torso_fwd = _unit(rot_m[f, jm[torso_key], :, 2])
        foot_r_fwd = _unit(np.array([tr[0] - ar[0], 0.0, tr[2] - ar[2]]))
        foot_l_fwd = _unit(np.array([tl[0] - al[0], 0.0, tl[2] - al[2]]))

        frames.append(
            {
                "pelvis": pelv.tolist(),
                "hip_r": hr.tolist(),
                "knee_r": kr.tolist(),
                "ankle_r": ar.tolist(),
                "toe_r": tr.tolist(),
                "hip_l": hl.tolist(),
                "knee_l": kl.tolist(),
                "ankle_l": al.tolist(),
                "toe_l": tl.tolist(),
                "lumbar": lumb.tolist(),
                "chest": chest.tolist(),
                "head": head.tolist(),
                "shoulder_r": sr.tolist(),
                "elbow_r": er.tolist(),
                "wrist_r": wr.tolist(),
                "shoulder_l": sl.tolist(),
                "elbow_l": el.tolist(),
                "wrist_l": wl.tolist(),
                "pelvis_fwd": pelv_fwd.tolist(),
                "torso_fwd": torso_fwd.tolist(),
                "foot_r_fwd": foot_r_fwd.tolist(),
                "foot_l_fwd": foot_l_fwd.tolist(),
            }
        )
    return frames, float(duration)




# ---------------------------------------------------------------------------
# Mesh2Motion GLB Extractor (for CC0 Pushup)
# ---------------------------------------------------------------------------

def extract_glb_markers(
    glb_path: Path,
    anim_name: str,
    target_fps: float = 30.0,
    opensim_scale_ref_m: float = 1.43,
) -> tuple[list[dict[str, list[float]]], float]:
    """Extract 18-joint + orientation marker trajectories from Mesh2Motion GLB in Three.js coords."""
    raw = glb_path.read_bytes()
    clen = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + clen])
    blen = struct.unpack("<I", raw[20 + clen : 24 + clen])[0]
    bin_data = raw[28 + clen : 28 + clen + blen]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        cnt = acc["count"]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(bin_data, dtype=np.float32, count=cnt * k, offset=off).astype(np.float64)
        return arr.reshape(cnt, k) if k > 1 else arr

    nodes = gltf["nodes"]
    parents = [-1] * len(nodes)
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parents[c] = i
    nm = {nd.get("name"): i for i, nd in enumerate(nodes)}

    anim = next(a for a in gltf["animations"] if a["name"] == anim_name)
    samplers = anim["samplers"]
    t_min = min(float(read_acc(s["input"])[0]) for s in samplers)
    t_max = max(float(read_acc(s["input"])[-1]) for s in samplers)
    duration = t_max - t_min
    n_out = max(24, int(round(duration * target_fps)))
    out_times = np.linspace(t_min, t_max, n_out, endpoint=True)

    ch_map: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    for ch in anim["channels"]:
        ni = ch["target"]["node"]
        path = ch["target"]["path"]
        s = samplers[ch["sampler"]]
        ch_map[(ni, path)] = (read_acc(s["input"]), read_acc(s["output"]))

    order: list[int] = []

    def dfs(u: int) -> None:
        order.append(u)
        for c in nodes[u].get("children", []):
            dfs(c)

    for i, p in enumerate(parents):
        if p < 0:
            dfs(i)

    world_pos = np.zeros((n_out, len(nodes), 3), dtype=np.float64)
    world_rot = np.zeros((n_out, len(nodes), 3, 3), dtype=np.float64)

    for fi, t in enumerate(out_times):
        mats: list[np.ndarray] = [np.eye(4)] * len(nodes)
        for u in order:
            nd = nodes[u]
            tr = np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            rq = np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
            sc = np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
            if (u, "translation") in ch_map:
                ti, vo = ch_map[(u, "translation")]
                tr = np.array([np.interp(t, ti, vo[:, d]) for d in range(3)])
            if (u, "rotation") in ch_map:
                ti, vo = ch_map[(u, "rotation")]
                if len(ti) >= 2:
                    tc = float(np.clip(t, ti[0], ti[-1]))
                    slerp = Slerp(ti, Rotation.from_quat(vo))
                    rq = slerp([tc])[0].as_quat()
                else:
                    rq = vo[0]
            if (u, "scale") in ch_map:
                ti, vo = ch_map[(u, "scale")]
                sc = np.array([np.interp(t, ti, vo[:, d]) for d in range(3)])
            M = np.eye(4)
            M[:3, :3] = Rotation.from_quat(rq).as_matrix() * sc[None, :]
            M[:3, 3] = tr
            p = parents[u]
            mats[u] = M if p < 0 else mats[p] @ M
            world_pos[fi, u] = mats[u][:3, 3]
            world_rot[fi, u] = mats[u][:3, :3]

    # Uniformly scale to match OpenSim LaiUhlrich2022 proportions
    p0 = world_pos[0]
    leg_r = float(np.linalg.norm(p0[nm["calf_r"]] - p0[nm["thigh_r"]]) + np.linalg.norm(p0[nm["foot_r"]] - p0[nm["calf_r"]]))
    leg_l = float(np.linalg.norm(p0[nm["calf_l"]] - p0[nm["thigh_l"]]) + np.linalg.norm(p0[nm["foot_l"]] - p0[nm["calf_l"]]))
    sh_mid0 = 0.5 * (p0[nm["upperarm_r"]] + p0[nm["upperarm_l"]])
    hip_mid0 = 0.5 * (p0[nm["thigh_r"]] + p0[nm["thigh_l"]])
    trunk_h = float(np.linalg.norm(sh_mid0 - hip_mid0))
    if anim_name.lower() == "pushup":
        # Mesh2Motion rig is already in real meters (arm=0.576m matching OpenSim 0.576m)
        scale = 1.0
    else:
        scale = opensim_scale_ref_m / max(0.5 * (leg_r + leg_l) + trunk_h, 1e-4)
    pos_m = world_pos * scale

    # Center XZ at frame-0 pelvis & ground lowest contact point (hands/toes)
    pelv0 = 0.5 * (pos_m[0, nm["thigh_r"]] + pos_m[0, nm["thigh_l"]])
    pos_m[:, :, 0] -= pelv0[0]
    pos_m[:, :, 2] -= pelv0[2]
    min_y = float(
        min(
            pos_m[:, nm["hand_r"], 1].min(),
            pos_m[:, nm["hand_l"], 1].min(),
            pos_m[:, nm["ball_r"], 1].min(),
            pos_m[:, nm["ball_l"], 1].min(),
            pos_m[:, nm["foot_r"], 1].min(),
            pos_m[:, nm["foot_l"], 1].min(),
        )
    )
    pos_m[:, :, 1] += 0.015 - min_y

    frames: list[dict[str, list[float]]] = []
    for f in range(n_out):
        pf = pos_m[f]
        hr, hl = pf[nm["thigh_r"]], pf[nm["thigh_l"]]
        kr, kl = pf[nm["calf_r"]], pf[nm["calf_l"]]
        ar, al = pf[nm["foot_r"]], pf[nm["foot_l"]]
        tr, tl = pf[nm["ball_r"]], pf[nm["ball_l"]]
        sr, sl = pf[nm["upperarm_r"]], pf[nm["upperarm_l"]]
        er, el = pf[nm["lowerarm_r"]], pf[nm["lowerarm_l"]]
        wr, wl = pf[nm["hand_r"]], pf[nm["hand_l"]]
        pelv = 0.5 * (hr + hl)
        lumb = pf[nm["spine_01"]]
        chest = 0.5 * (sr + sl) * 0.75 + pelv * 0.25
        head = pf[nm["head"]]

        pelv_up = _unit(chest - pelv, (0.0, 0.0, 1.0))
        pelv_fwd = _unit(np.cross(hl - hr, pelv_up), (0.0, -1.0, 0.0))
        torso_fwd = _unit(np.cross(sl - sr, pelv_up), (0.0, -1.0, 0.0))
        foot_r_fwd = _unit(tr - ar, (0.0, -1.0, 0.0))
        foot_l_fwd = _unit(tl - al, (0.0, -1.0, 0.0))

        frames.append(
            {
                "pelvis": pelv.tolist(),
                "hip_r": hr.tolist(),
                "knee_r": kr.tolist(),
                "ankle_r": ar.tolist(),
                "toe_r": tr.tolist(),
                "hip_l": hl.tolist(),
                "knee_l": kl.tolist(),
                "ankle_l": al.tolist(),
                "toe_l": tl.tolist(),
                "lumbar": lumb.tolist(),
                "chest": chest.tolist(),
                "head": head.tolist(),
                "shoulder_r": sr.tolist(),
                "elbow_r": er.tolist(),
                "wrist_r": wr.tolist(),
                "shoulder_l": sl.tolist(),
                "elbow_l": el.tolist(),
                "wrist_l": wl.tolist(),
                "pelvis_fwd": pelv_fwd.tolist(),
                "torso_fwd": torso_fwd.tolist(),
                "foot_r_fwd": foot_r_fwd.tolist(),
                "foot_l_fwd": foot_l_fwd.tolist(),
            }
        )
    return frames, float(duration)




# ---------------------------------------------------------------------------
# IntelliRehabDS (Kinect v2 25-joint Simplified CSV, CC-BY-4.0)
# ---------------------------------------------------------------------------

def extract_intellirehabds_markers(
    zip_path: Path,
    member_path: str,
    target_fps: float = 30.0,
    opensim_scale_ref_m: float = 1.43,
    max_duration_sec: float = 3.2,
) -> tuple[list[dict[str, list[float]]], float]:
    """Extract 18-joint + orientation marker trajectories from IntelliRehabDS Simplified CSV."""
    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        raw = np.loadtxt(zf.open(member_path), delimiter=",", dtype=np.float64)

    pts = raw.reshape(-1, 25, 3)
    # Convert Kinect (+X sensor-right, +Y up, +Z away) -> Three.js (+X subject-left, +Y up, +Z toward sensor)
    pts_three = np.empty_like(pts)
    pts_three[..., 0] = -pts[..., 0]
    pts_three[..., 1] = pts[..., 1]
    pts_three[..., 2] = -pts[..., 2]

    src_fps = 30.0
    n_src = len(pts_three)
    if n_src > 18:
        b, a = butter(4, min(0.85, 4.5 / (0.5 * src_fps)), btype="low")
        for j in range(25):
            for d in range(3):
                pts_three[:, j, d] = filtfilt(b, a, pts_three[:, j, d])

    raw_dur = (n_src - 1) / src_fps
    out_dur = min(raw_dur, max_duration_sec)
    n_out = max(24, int(round(out_dur * target_fps)))
    src_t = np.linspace(0.0, 1.0, n_src)
    out_t = np.linspace(0.0, 1.0, n_out)
    pts_out = np.zeros((n_out, 25, 3), dtype=np.float64)
    for j in range(25):
        for d in range(3):
            pts_out[:, j, d] = np.interp(out_t, src_t, pts_three[:, j, d])

    p0 = pts_out[0]
    leg_r = float(np.linalg.norm(p0[17] - p0[16]) + np.linalg.norm(p0[18] - p0[17]))
    leg_l = float(np.linalg.norm(p0[13] - p0[12]) + np.linalg.norm(p0[14] - p0[13]))
    trunk_h = float(np.linalg.norm(0.5 * (p0[8] + p0[4]) - 0.5 * (p0[16] + p0[12])))
    scale = opensim_scale_ref_m / max(0.5 * (leg_r + leg_l) + trunk_h, 1e-4)
    pos_m = pts_out * scale

    lr0 = pos_m[0, 12] - pos_m[0, 16]
    if float(np.linalg.norm(lr0)) < 0.05:
        lr0 = pos_m[0, 4] - pos_m[0, 8]
    fwd0 = np.cross(lr0, np.array([0.0, 1.0, 0.0]))
    f = np.array([fwd0[0], 0.0, fwd0[2]], dtype=np.float64)
    if float(np.linalg.norm(f)) > 1e-6:
        f /= float(np.linalg.norm(f))
        yaw = math.atan2(-f[0], f[2])
        R_yaw = Rotation.from_rotvec([0.0, yaw, 0.0]).as_matrix()
        pos_m = pos_m @ R_yaw.T

    pelv0 = 0.5 * (pos_m[0, 16] + pos_m[0, 12])
    pos_m[:, :, 0] -= pelv0[0]
    pos_m[:, :, 2] -= pelv0[2]
    min_ank_y = float(min(pos_m[:, 18, 1].min(), pos_m[:, 14, 1].min()))
    pos_m[:, :, 1] += 0.060 - min_ank_y

    frames: list[dict[str, list[float]]] = []
    for f_i in range(n_out):
        pf = pos_m[f_i]
        hr, hl = pf[16], pf[12]
        kr, kl = pf[17], pf[13]
        ar, al = pf[18], pf[14]
        sr, sl = pf[8], pf[4]
        er, el = pf[9], pf[5]
        wr, wl = pf[10], pf[6]
        pelv = 0.5 * (hr + hl)
        chest = 0.75 * 0.5 * (sr + sl) + 0.25 * pelv
        lumb = 0.72 * pelv + 0.28 * chest
        head = pf[3]

        pelv_up = _unit(chest - pelv, (0.0, 1.0, 0.0))
        pelv_fwd = _unit(np.cross(hl - hr, pelv_up))
        torso_fwd = _unit(np.cross(sl - sr, pelv_up))
        foot_r_fwd = _unit(np.array([pelv_fwd[0], 0.0, pelv_fwd[2]]))
        foot_l_fwd = foot_r_fwd
        tr = ar + np.array([foot_r_fwd[0] * 0.14, -0.042, foot_r_fwd[2] * 0.14])
        tl = al + np.array([foot_l_fwd[0] * 0.14, -0.042, foot_l_fwd[2] * 0.14])

        frames.append(
            {
                "pelvis": pelv.tolist(),
                "hip_r": hr.tolist(),
                "knee_r": kr.tolist(),
                "ankle_r": ar.tolist(),
                "toe_r": tr.tolist(),
                "hip_l": hl.tolist(),
                "knee_l": kl.tolist(),
                "ankle_l": al.tolist(),
                "toe_l": tl.tolist(),
                "lumbar": lumb.tolist(),
                "chest": chest.tolist(),
                "head": head.tolist(),
                "shoulder_r": sr.tolist(),
                "elbow_r": er.tolist(),
                "wrist_r": wr.tolist(),
                "shoulder_l": sl.tolist(),
                "elbow_l": el.tolist(),
                "wrist_l": wl.tolist(),
                "pelvis_fwd": pelv_fwd.tolist(),
                "torso_fwd": torso_fwd.tolist(),
                "foot_r_fwd": foot_r_fwd.tolist(),
                "foot_l_fwd": foot_l_fwd.tolist(),
            }
        )
    return frames, float(out_dur)


# ---------------------------------------------------------------------------
# UI-PRMD (Vicon 39-Marker Plug-in-Gait 100Hz, PDDL v1.0 Public Domain)
# ---------------------------------------------------------------------------

def extract_uiprmd_markers(
    zip_path: Path,
    member_path: str,
    target_fps: float = 30.0,
    opensim_scale_ref_m: float = 1.43,
    max_duration_sec: float = 3.0,
) -> tuple[list[dict[str, list[float]]], float]:
    """Extract 18-joint + orientation marker trajectories from UI-PRMD Vicon/Positions."""
    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        raw = np.loadtxt(zf.open(member_path), delimiter=",", dtype=np.float64)

    pts_mm = raw.reshape(-1, 39, 3)
    # Vicon (+X fwd, +Y left, +Z up, mm) -> Three.js (+X left, +Y up, +Z fwd, meters)
    pts_three = np.empty_like(pts_mm)
    pts_three[..., 0] = pts_mm[..., 1] * 0.001
    pts_three[..., 1] = pts_mm[..., 2] * 0.001
    pts_three[..., 2] = pts_mm[..., 0] * 0.001

    src_fps = 100.0
    n_src = len(pts_three)
    if n_src > 18:
        b, a = butter(4, min(0.85, 5.0 / (0.5 * src_fps)), btype="low")
        for j in range(39):
            for d in range(3):
                pts_three[:, j, d] = filtfilt(b, a, pts_three[:, j, d])

    raw_dur = (n_src - 1) / src_fps
    out_dur = min(max(1.4, raw_dur), max_duration_sec)
    n_out = max(24, int(round(out_dur * target_fps)))
    src_t = np.linspace(0.0, 1.0, n_src)
    out_t = np.linspace(0.0, 1.0, n_out)
    pts_out = np.zeros((n_out, 39, 3), dtype=np.float64)
    for j in range(39):
        for d in range(3):
            pts_out[:, j, d] = np.interp(out_t, src_t, pts_three[:, j, d])

    def frame_joints(pf: np.ndarray) -> tuple[np.ndarray, ...]:
        lasi, rasi, lpsi, rpsi = pf[23], pf[24], pf[25], pf[26]
        pelv_c = 0.25 * (lasi + rasi + lpsi + rpsi)
        lat_axis = _unit(lasi - rasi, (1.0, 0.0, 0.0))
        fwd_axis = _unit(0.5 * (lasi + rasi) - 0.5 * (lpsi + rpsi), (0.0, 0.0, 1.0))
        up_axis = _unit(np.cross(fwd_axis, lat_axis), (0.0, 1.0, 0.0))

        pw = float(np.linalg.norm(lasi - rasi))
        hip_l = pelv_c + lat_axis * (0.38 * pw) - up_axis * 0.085 + fwd_axis * 0.02
        hip_r = pelv_c - lat_axis * (0.38 * pw) - up_axis * 0.085 + fwd_axis * 0.02
        pelv = 0.5 * (hip_l + hip_r)

        # Medialize lateral knee/ankle skin markers (~3.5 cm) toward joint centers
        knee_l = pf[28] - lat_axis * 0.035
        knee_r = pf[34] + lat_axis * 0.035
        ank_l = pf[30] - lat_axis * 0.025
        ank_r = pf[36] + lat_axis * 0.025
        toe_l, toe_r = pf[32], pf[38]
        heel_l, heel_r = pf[31], pf[37]

        # Shoulder acromion -> GH joint center (-4.5 cm inferior along trunk)
        c7, clav = pf[4], pf[6]
        trunk_up = _unit(c7 - pelv, (0.0, 1.0, 0.0))
        sh_l = pf[9] - trunk_up * 0.045
        sh_r = pf[16] - trunk_up * 0.045
        elb_l, elb_r = pf[11], pf[18]
        wr_l = 0.5 * (pf[13] + pf[14])
        wr_r = 0.5 * (pf[20] + pf[21])
        head = 0.25 * (pf[0] + pf[1] + pf[2] + pf[3])
        chest = 0.75 * 0.5 * (sh_r + sh_l) + 0.25 * pelv
        lumb = 0.72 * pelv + 0.28 * chest
        torso_fwd = _unit(clav - c7, fwd_axis)
        return (
            pelv, hip_r, knee_r, ank_r, toe_r, heel_r,
            hip_l, knee_l, ank_l, toe_l, heel_l,
            lumb, chest, head, sh_r, elb_r, wr_r, sh_l, elb_l, wr_l,
            fwd_axis, torso_fwd,
        )

    j0 = frame_joints(pts_out[0])
    leg_r = float(np.linalg.norm(j0[2] - j0[1]) + np.linalg.norm(j0[3] - j0[2]))
    leg_l = float(np.linalg.norm(j0[7] - j0[6]) + np.linalg.norm(j0[8] - j0[7]))
    trunk_h = float(np.linalg.norm(0.5 * (j0[14] + j0[17]) - j0[0]))
    scale = opensim_scale_ref_m / max(0.5 * (leg_r + leg_l) + trunk_h, 1e-4)

    pts_scaled = pts_out * scale
    j0s = frame_joints(pts_scaled[0])
    fwd0 = np.array([j0s[20][0], 0.0, j0s[20][2]], dtype=np.float64)
    if float(np.linalg.norm(fwd0)) > 1e-6:
        fwd0 /= float(np.linalg.norm(fwd0))
        yaw = math.atan2(-fwd0[0], fwd0[2])
        R_yaw = Rotation.from_rotvec([0.0, yaw, 0.0]).as_matrix()
        pts_scaled = pts_scaled @ R_yaw.T

    j0a = frame_joints(pts_scaled[0])
    pelv0 = j0a[0]
    pts_scaled[:, :, 0] -= pelv0[0]
    pts_scaled[:, :, 2] -= pelv0[2]
    min_foot_y = float(
        min(
            pts_scaled[:, 31, 1].min(),
            pts_scaled[:, 32, 1].min(),
            pts_scaled[:, 37, 1].min(),
            pts_scaled[:, 38, 1].min(),
        )
    )
    pts_scaled[:, :, 1] += 0.015 - min_foot_y

    frames: list[dict[str, list[float]]] = []
    for f_i in range(n_out):
        (
            pelv, hr, kr, ar, tr, heel_r,
            hl, kl, al, tl, heel_l,
            lumb, chest, head, sr, er, wr, sl, el, wl,
            pelv_fwd, torso_fwd,
        ) = frame_joints(pts_scaled[f_i])
        foot_r_fwd = _unit(np.array([tr[0] - heel_r[0], 0.0, tr[2] - heel_r[2]]))
        foot_l_fwd = _unit(np.array([tl[0] - heel_l[0], 0.0, tl[2] - heel_l[2]]))
        frames.append(
            {
                "pelvis": pelv.tolist(),
                "hip_r": hr.tolist(),
                "knee_r": kr.tolist(),
                "ankle_r": ar.tolist(),
                "toe_r": tr.tolist(),
                "hip_l": hl.tolist(),
                "knee_l": kl.tolist(),
                "ankle_l": al.tolist(),
                "toe_l": tl.tolist(),
                "lumbar": lumb.tolist(),
                "chest": chest.tolist(),
                "head": head.tolist(),
                "shoulder_r": sr.tolist(),
                "elbow_r": er.tolist(),
                "wrist_r": wr.tolist(),
                "shoulder_l": sl.tolist(),
                "elbow_l": el.tolist(),
                "wrist_l": wl.tolist(),
                "pelvis_fwd": pelv_fwd.tolist(),
                "torso_fwd": torso_fwd.tolist(),
                "foot_r_fwd": foot_r_fwd.tolist(),
                "foot_l_fwd": foot_l_fwd.tolist(),
            }
        )
    return frames, float(out_dur)
