"""Build Scheme 1 (OpenSim 4.6 + Stanford LaiUhlrich2022) web assets & ground-truth targets.

Sources (100% real open-source MoCap / CC0 motion data):
  1. Stanford OpenCap trials (Apache-2.0): squats_sync2.mot, squats-with-arm-raise.mot, walk.mot
  2. CMU Graphics Lab Optical MoCap BVH (una-dinosauria/cmu-mocap, unrestricted use):
     - 144_17.bvh (Forward Lunge)
     - 143_18.bvh (Sit-to-Stand / Box Squat)
     - 14_20.bvh  (Hip Hinge / Deadlift Pattern & Standing Trunk Twist)
     - 143_06.bvh (Countermovement Vertical Jump)
     - 86_02.bvh  (Bilateral Overhead Press / Arm Raise)
     - 143_21.bvh (Standing Lateral Raise / Shoulder Abduction)
     - 22_16.bvh  (Synchronized Jumping Jacks)
  3. Mesh2Motion Addon GLB (CC0 1.0 Universal): Pushup

Outputs:
  - public/models/opensim-skeleton.glb   (22 OpenSim anatomical bodies, 81 .vtp bone meshes merged per body)
  - public/models/opensim-motions.json   (12 exercises evaluated via Simbody FK)
  - data/opensim/target_joints.json      (exact 18-joint + orientation 3D ground-truth trajectories for Meta MHR fitting)
"""

from __future__ import annotations

import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import opensim
import trimesh
import vtk
from scipy.signal import butter, filtfilt, medfilt
from scipy.spatial.transform import Rotation, Slerp
from vtk.util.numpy_support import vtk_to_numpy

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mocap_sources import (
    extract_cmu_bvh_markers,
    extract_glb_markers,
    extract_intellirehabds_markers,
    extract_uiprmd_markers,
)

ROOT = Path(__file__).resolve().parents[1]
OSIM_DIR = ROOT / "data" / "opensim"
CMU_DIR = ROOT / "data" / "cmu_bvh"
UIPRMD_DIR = ROOT / "data" / "uiprmd"
IRDS_DIR = ROOT / "data" / "intellirehabds"
GEOM_DIR = OSIM_DIR / "Geometry"
PUBLIC_MODELS = ROOT / "public" / "models"

MODEL_PATH = OSIM_DIR / "LaiUhlrich2022_sync2.osim"
IK_CACHE_DIR = OSIM_DIR / "ik_cache"

# Rigid right-handed rotation from OpenSim (+X forward, +Y up, +Z right)
# to Three.js (+Z forward, +Y up, -X right): RotY(-90 deg), det = +1.
R_OSIM_TO_THREE = np.array(
    [
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
T_OSIM_TO_THREE = np.eye(4, dtype=np.float64)
T_OSIM_TO_THREE[:3, :3] = R_OSIM_TO_THREE

BODY_PARENTS: dict[str, str | None] = {
    "pelvis": None,
    "femur_r": "pelvis",
    "tibia_r": "femur_r",
    "patella_r": "femur_r",
    "talus_r": "tibia_r",
    "calcn_r": "talus_r",
    "toes_r": "calcn_r",
    "femur_l": "pelvis",
    "tibia_l": "femur_l",
    "patella_l": "femur_l",
    "talus_l": "tibia_l",
    "calcn_l": "talus_l",
    "toes_l": "calcn_l",
    "torso": "pelvis",
    "humerus_r": "torso",
    "ulna_r": "humerus_r",
    "radius_r": "ulna_r",
    "hand_r": "radius_r",
    "humerus_l": "torso",
    "ulna_l": "humerus_l",
    "radius_l": "ulna_l",
    "hand_l": "radius_l",
}


def parse_vec3(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    parts = [float(x) for x in text.strip().split()]
    if len(parts) != 3:
        return np.array(default, dtype=np.float64)
    return np.array(parts, dtype=np.float64)


def read_vtp_mesh(path: Path) -> trimesh.Trimesh:
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(reader.GetOutputPort())
    tri.Update()

    poly = tri.GetOutput()
    pts_vtk = poly.GetPoints()
    if pts_vtk is None or pts_vtk.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Empty VTP points: {path}")

    verts = vtk_to_numpy(pts_vtk.GetData()).astype(np.float64)
    polys = vtk_to_numpy(poly.GetPolys().GetData()).astype(np.int64)
    if len(polys) % 4 != 0:
        raise RuntimeError(f"Unexpected polygon stride after vtkTriangleFilter in {path}")
    faces = polys.reshape(-1, 4)[:, 1:4]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def export_opensim_skeleton_glb(osim_path: Path, out_glb: Path) -> dict[str, trimesh.Trimesh]:
    tree = ET.parse(osim_path)
    root = tree.getroot()
    scene = trimesh.Scene()
    body_meshes_three: dict[str, trimesh.Trimesh] = {}

    for body_el in root.findall(".//BodySet/objects/Body"):
        bname = body_el.attrib["name"]
        sub_meshes: list[trimesh.Trimesh] = []

        for mesh_el in body_el.findall("./attached_geometry/Mesh"):
            mfile = (mesh_el.findtext("mesh_file") or "").strip()
            if not mfile:
                continue
            scale = parse_vec3(mesh_el.findtext("scale_factors"), (1.0, 1.0, 1.0))
            m = read_vtp_mesh(GEOM_DIR / mfile)
            m.vertices = m.vertices * scale[None, :]
            sub_meshes.append(m)

        for pof in body_el.findall("./components/PhysicalOffsetFrame"):
            tr = parse_vec3(pof.findtext("translation"), (0.0, 0.0, 0.0))
            orn = parse_vec3(pof.findtext("orientation"), (0.0, 0.0, 0.0))
            rot_m = Rotation.from_euler("XYZ", orn, degrees=False).as_matrix()
            for mesh_el in pof.findall("./attached_geometry/Mesh"):
                mfile = (mesh_el.findtext("mesh_file") or "").strip()
                if not mfile:
                    continue
                scale = parse_vec3(mesh_el.findtext("scale_factors"), (1.0, 1.0, 1.0))
                m = read_vtp_mesh(GEOM_DIR / mfile)
                verts = m.vertices * scale[None, :]
                verts = verts @ rot_m.T + tr[None, :]
                m.vertices = verts
                sub_meshes.append(m)

        if not sub_meshes:
            raise RuntimeError(f"Body '{bname}' has zero meshes")

        merged = trimesh.util.concatenate(sub_meshes) if len(sub_meshes) > 1 else sub_meshes[0]
        merged.vertices = merged.vertices @ R_OSIM_TO_THREE.T
        merged.fix_normals()
        body_meshes_three[bname] = merged
        scene.add_geometry(merged, node_name=bname, geom_name=f"{bname}_geom")

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes = scene.export(file_type="glb")
    out_glb.write_bytes(glb_bytes)
    print(f"Exported {len(body_meshes_three)} OpenSim bodies to {out_glb.relative_to(ROOT)} ({len(glb_bytes) / 1024:.1f} KB)")
    return body_meshes_three


# ---------------------------------------------------------------------------
# Virtual-Marker OpenSim Inverse Kinematics (for BVH & GLB MoCap sources)
# ---------------------------------------------------------------------------

def build_marked_opensim_model(base_osim: Path, out_osim: Path) -> list[tuple[str, float]]:
    """Attach exact anatomical + orientation virtual markers to LaiUhlrich2022_sync2.osim."""
    model = opensim.Model(str(base_osim))
    state = model.initSystem()
    model.realizePosition(state)

    js = model.getJointSet()
    bs = model.getBodySet()

    def j_world(jname: str) -> np.ndarray:
        p = js.get(jname).getParentFrame().getPositionInGround(state)
        return np.array([p.get(0), p.get(1), p.get(2)], dtype=np.float64)

    def world_to_body_local(bname: str, wpos: np.ndarray) -> list[float]:
        loc = model.getGround().findStationLocationInAnotherFrame(
            state, opensim.Vec3(*wpos.tolist()), bs.get(bname)
        )
        return [float(loc.get(0)), float(loc.get(1)), float(loc.get(2))]

    hip_r_w = j_world("hip_r")
    hip_l_w = j_world("hip_l")
    pelvis_w = 0.5 * (hip_r_w + hip_l_w)
    sh_r_w = j_world("acromial_r")
    sh_l_w = j_world("acromial_l")
    chest_w = 0.75 * 0.5 * (sh_r_w + sh_l_w) + 0.25 * pelvis_w

    # (marker_name, body_name, world_pos_in_neutral, ik_weight)
    marker_defs: list[tuple[str, str, np.ndarray, float]] = [
        ("pelvis", "pelvis", pelvis_w, 2.2),
        ("pelvis_fwd", "pelvis", pelvis_w + np.array([0.25, 0.0, 0.0]), 1.6),
        ("hip_r", "femur_r", hip_r_w, 2.8),
        ("knee_r", "tibia_r", j_world("walker_knee_r"), 3.6),
        ("ankle_r", "talus_r", j_world("ankle_r"), 4.2),
        ("toe_r", "toes_r", j_world("mtp_r"), 2.8),
        ("hip_l", "femur_l", hip_l_w, 2.8),
        ("knee_l", "tibia_l", j_world("walker_knee_l"), 3.6),
        ("ankle_l", "talus_l", j_world("ankle_l"), 4.2),
        ("toe_l", "toes_l", j_world("mtp_l"), 2.8),
        ("lumbar", "torso", j_world("back"), 1.6),
        ("chest", "torso", chest_w, 2.6),
        ("torso_fwd", "torso", chest_w + np.array([0.25, 0.0, 0.0]), 1.8),
        ("shoulder_r", "humerus_r", sh_r_w, 2.6),
        ("elbow_r", "ulna_r", j_world("elbow_r"), 2.8),
        ("wrist_r", "hand_r", j_world("radius_hand_r"), 3.2),
        ("shoulder_l", "humerus_l", sh_l_w, 2.6),
        ("elbow_l", "ulna_l", j_world("elbow_l"), 2.8),
        ("wrist_l", "hand_l", j_world("radius_hand_l"), 3.2),
    ]

    local_defs = [(mname, bname, world_to_body_local(bname, wpos)) for mname, bname, wpos, _ in marker_defs]
    mset = model.updMarkerSet()
    for mname, bname, lpos in local_defs:
        if mset.contains(mname):
            idx = mset.getIndex(mname)
            mk = mset.get(idx)
            mk.setParentFrame(bs.get(bname))
            mk.set_location(opensim.Vec3(*lpos))
        else:
            mk = opensim.Marker(mname, bs.get(bname), opensim.Vec3(*lpos))
            mk.setParentFrame(bs.get(bname))
            model.addMarker(mk)

    out_osim.parent.mkdir(parents=True, exist_ok=True)
    model.finalizeConnections()
    model.printToXML(str(out_osim))
    return [(mname, w) for mname, _, _, w in marker_defs]


def _three_to_osim_pt(pt: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Inverse of R_OSIM_TO_THREE: osim_x = z, osim_y = y, osim_z = -x."""
    return (float(pt[2]), float(pt[1]), -float(pt[0]))


def write_virtual_trc(
    frames: list[dict[str, list[float]]],
    marker_names: list[str],
    fps: float,
    trc_path: Path,
) -> None:
    lines = [
        f"PathFileType\t4\t(X/Y/Z)\t{trc_path.name}",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
        f"{fps:.1f}\t{fps:.1f}\t{len(frames)}\t{len(marker_names)}\tm\t{fps:.1f}\t1\t{len(frames)}",
        "Frame#\tTime\t" + "\t\t\t".join(marker_names) + "\t\t",
        "\t\t" + "\t".join([f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(len(marker_names))]),
        "",
    ]
    for f, fr in enumerate(frames):
        t = f / fps
        vals = [f"{f + 1}", f"{t:.5f}"]
        pelv = np.array(fr["pelvis"], dtype=np.float64)
        chest = np.array(fr["chest"], dtype=np.float64)
        pelv_fwd = np.array(fr["pelvis_fwd"], dtype=np.float64)
        torso_fwd = np.array(fr["torso_fwd"], dtype=np.float64)
        for mname in marker_names:
            if mname == "pelvis_fwd":
                pt = pelv + 0.25 * pelv_fwd
            elif mname == "torso_fwd":
                pt = chest + 0.25 * torso_fwd
            else:
                pt = fr[mname]
            ox, oy, oz = _three_to_osim_pt(pt)
            vals.extend([f"{ox:.5f}", f"{oy:.5f}", f"{oz:.5f}"])
        lines.append("\t".join(vals))
    trc_path.parent.mkdir(parents=True, exist_ok=True)
    trc_path.write_text("\n".join(lines), encoding="utf-8")


def solve_opensim_ik_from_markers(
    marked_osim: Path,
    marker_weights: list[tuple[str, float]],
    frames: list[dict[str, list[float]]],
    fps: float,
    trc_path: Path,
    mot_path: Path,
    weight_overrides: dict[str, float] | None = None,
) -> Path:
    marker_names = [m for m, _ in marker_weights]
    write_virtual_trc(frames, marker_names, fps, trc_path)

    ik = opensim.InverseKinematicsTool()
    ik_model = opensim.Model(str(marked_osim))
    ik.setModel(ik_model)
    ik.setMarkerDataFileName(str(trc_path))
    ik.setStartTime(0.0)
    ik.setEndTime(max(0.05, (len(frames) - 1) / fps))
    ik.setOutputMotionFileName(str(mot_path))
    task_set = ik.getIKTaskSet()
    for mname, weight in marker_weights:
        w = weight_overrides.get(mname, weight) if weight_overrides else weight
        task = opensim.IKMarkerTask()
        task.setName(mname)
        task.setApply(True)
        task.setWeight(w)
        task_set.cloneAndAppend(task)
    ik.run()
    return mot_path


# ---------------------------------------------------------------------------
# Signal Conditioning, Cycle Slicing & Simbody FK Evaluation
# ---------------------------------------------------------------------------

def load_mot(path: Path) -> tuple[list[str], np.ndarray, bool]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    in_deg = True
    end_idx = -1
    for i, line in enumerate(lines):
        low = line.strip().lower()
        if low.startswith("indegrees="):
            in_deg = low.endswith("yes")
        if low == "endheader":
            end_idx = i
            break
    if end_idx < 0:
        raise RuntimeError(f"Missing endheader in {path}")
    cols = lines[end_idx + 1].strip().split("\t")
    rows = [[float(v) for v in l.strip().split()] for l in lines[end_idx + 2 :] if l.strip()]
    return cols, np.array(rows, dtype=np.float64), in_deg


def condition_raw_mot_signals(cols: list[str], raw_data: np.ndarray) -> np.ndarray:
    """Apply median spike removal, elbow-singularity twist stabilization, and 5 Hz zero-phase low-pass."""
    out = raw_data.copy()
    t = out[:, cols.index("time")]
    dt = float(np.median(np.diff(t)))
    src_fps = 1.0 / max(dt, 1e-4)

    # Unwrap continuous rotational angles if any jump across +/-180 deg
    for c, cname in enumerate(cols):
        if cname == "time" or cname.startswith("pelvis_t") or cname.endswith("_beta"):
            continue
        if len(out) > 2:
            out[:, c] = np.degrees(np.unwrap(np.radians(out[:, c])))

    for side in ("r", "l"):
        ef_name = f"elbow_flex_{side}"
        ar_name = f"arm_rot_{side}"
        ps_name = f"pro_sup_{side}"
        ef = out[:, cols.index(ef_name)] if ef_name in cols else None
        for cname, neutral in ((ar_name, 0.0), (ps_name, 80.0)):
            if cname not in cols:
                continue
            ci = cols.index(cname)
            if len(out) >= 7:
                med = medfilt(out[:, ci], kernel_size=7)
                jump_mask = np.abs(out[:, ci] - med) > 10.0
                out[jump_mask, ci] = med[jump_mask]
            if ef is not None:
                w = np.clip((22.0 - ef) / 15.0, 0.0, 1.0)
                out[:, ci] = (1.0 - w) * out[:, ci] + w * neutral

    if len(out) > 18:
        wn = min(0.85, 5.0 / (0.5 * src_fps))
        b, a = butter(4, wn, btype="low")
        for c in range(out.shape[1]):
            if cols[c] == "time":
                continue
            out[:, c] = filtfilt(b, a, out[:, c])
    return out


def select_cycle_indices(cols: list[str], data: np.ndarray, mode: str) -> tuple[int, int]:
    t = data[:, cols.index("time")]
    if mode == "squat":
        kr = data[:, cols.index("knee_angle_r")]
        best_score = -1e9
        best_span = (0, len(t) - 1)
        peaks = [i for i in range(5, len(kr) - 5) if kr[i] >= 65.0 and kr[i] == np.max(kr[i - 10 : i + 11])]
        for pk in peaks:
            s = pk
            while s > 0 and kr[s] > 8.0:
                s -= 1
            lo_s = max(0, s - 12)
            s = lo_s + int(np.argmin(kr[lo_s : min(len(kr), s + 6)]))
            e = pk
            while e < len(kr) - 1 and kr[e] > 8.0:
                e += 1
            hi_e = min(len(kr), e + 12)
            e = max(pk, e - 5) + int(np.argmin(kr[max(pk, e - 5) : hi_e]))
            dur = t[e] - t[s]
            if 1.2 <= dur <= 4.0:
                score = float(kr[pk]) - float(kr[s]) - float(kr[e]) - 5.0 * abs(float(kr[s]) - float(kr[e]))
                if score > best_score:
                    best_score = score
                    best_span = (s, e)
        return best_span

    if mode == "arm_raise":
        i0 = int(np.searchsorted(t, 1.83))
        i1 = int(np.searchsorted(t, 3.67))
        return i0, min(len(t) - 1, i1)

    if mode == "walk":
        i0 = int(np.searchsorted(t, 2.33))
        i1 = int(np.searchsorted(t, 3.67))
        return i0, min(len(t) - 1, i1)

    return 0, len(t) - 1


def simbody_transform_to_mat4(tr: opensim.Transform) -> np.ndarray:
    p = tr.p()
    R = tr.R()
    mat = np.eye(4, dtype=np.float64)
    mat[0, 3], mat[1, 3], mat[2, 3] = p.get(0), p.get(1), p.get(2)
    for r in range(3):
        for c in range(3):
            mat[r, c] = R.get(r, c)
    return mat


def mat4_to_pos_quat(mat: np.ndarray) -> tuple[list[float], list[float]]:
    pos = mat[:3, 3].tolist()
    quat = Rotation.from_matrix(mat[:3, :3]).as_quat().tolist()
    return [round(v, 5) for v in pos], [round(v, 5) for v in quat]


def evaluate_clip(
    model: opensim.Model,
    state: opensim.State,
    body_meshes_three: dict[str, trimesh.Trimesh],
    clip_spec: dict,
    target_fps: float = 30.0,
) -> tuple[dict, dict]:
    cols, raw_data, in_deg = load_mot(clip_spec["mot_path"])
    raw_data = condition_raw_mot_signals(cols, raw_data)
    s_idx, e_idx = select_cycle_indices(cols, raw_data, clip_spec["mode"])
    t_start = raw_data[s_idx, cols.index("time")]
    t_end = raw_data[e_idx, cols.index("time")]
    duration = float(t_end - t_start)

    n_frames = max(24, int(round(duration * target_fps)))
    sample_times = np.linspace(t_start, t_end, n_frames, endpoint=True)
    raw_times = raw_data[:, cols.index("time")]

    interp_rows = np.column_stack(
        [np.interp(sample_times, raw_times, raw_data[:, c]) for c in range(raw_data.shape[1])]
    )

    coord_set = model.getCoordinateSet()
    coord_names = [coord_set.get(i).getName() for i in range(coord_set.getSize())]
    col_map = {name: cols.index(name) for name in coord_names if name in cols}

    body_set = model.getBodySet()
    body_names = [body_set.get(i).getName() for i in range(body_set.getSize())]
    joint_set = model.getJointSet()

    world_mats_seq: list[dict[str, np.ndarray]] = []
    target_joints_seq: list[dict[str, list[float]]] = []
    coords_seq: list[dict[str, float]] = []

    is_walk = bool(clip_spec.get("isWalking", False))
    is_airborne = bool(clip_spec.get("isAirborne", False))
    is_pushup = clip_spec.get("exerciseType") == "pushup"
    ground_mode = clip_spec.get("groundMode", "constant" if (is_walk or is_airborne) else "stance")
    floor_bodies = clip_spec.get(
        "floorBodies",
        ("hand_r", "hand_l", "toes_r", "toes_l") if is_pushup else ("calcn_r", "calcn_l", "toes_r", "toes_l"),
    )

    torso_verts = body_meshes_three["torso"].vertices
    head_local_torso = torso_verts[torso_verts[:, 1] > np.percentile(torso_verts[:, 1], 88)].mean(axis=0)
    chest_local_torso = np.array([0.0, 0.30, 0.0], dtype=np.float64)

    for f in range(n_frames):
        row = interp_rows[f]
        for cname, cidx in col_map.items():
            val = float(row[cidx])
            if cname == "pelvis_tx" and is_walk:
                val = 0.0
            coord = coord_set.get(cname)
            if in_deg and coord.getMotionType() == opensim.Coordinate.Rotational:
                val = math.radians(val)
            coord.setValue(state, val, False)

        model.assemble(state)
        model.realizePosition(state)

        frame_mats: dict[str, np.ndarray] = {}
        for bname in body_names:
            body = body_set.get(bname)
            T_osim = simbody_transform_to_mat4(body.getTransformInGround(state))
            T_three = T_OSIM_TO_THREE @ T_osim @ T_OSIM_TO_THREE.T
            frame_mats[bname] = T_three
        world_mats_seq.append(frame_mats)

        def jpos(jname: str) -> np.ndarray:
            p = joint_set.get(jname).getParentFrame().getPositionInGround(state)
            return R_OSIM_TO_THREE @ np.array([p.get(0), p.get(1), p.get(2)], dtype=np.float64)

        hip_r = jpos("hip_r")
        hip_l = jpos("hip_l")
        pelvis_pt = 0.5 * (hip_r + hip_l)
        T_torso = frame_mats["torso"]
        chest_pt = (T_torso @ np.append(chest_local_torso, 1.0))[:3]
        head_pt = (T_torso @ np.append(head_local_torso, 1.0))[:3]

        target_joints_seq.append(
            {
                "pelvis": pelvis_pt,
                "hip_r": hip_r,
                "knee_r": jpos("walker_knee_r"),
                "ankle_r": jpos("ankle_r"),
                "toe_r": jpos("mtp_r"),
                "hip_l": hip_l,
                "knee_l": jpos("walker_knee_l"),
                "ankle_l": jpos("ankle_l"),
                "toe_l": jpos("mtp_l"),
                "lumbar": jpos("back"),
                "chest": chest_pt,
                "head": head_pt,
                "shoulder_r": jpos("acromial_r"),
                "elbow_r": jpos("elbow_r"),
                "wrist_r": jpos("radius_hand_r"),
                "shoulder_l": jpos("acromial_l"),
                "elbow_l": jpos("elbow_l"),
                "wrist_l": jpos("radius_hand_l"),
            }
        )

        def cdeg(name: str) -> float:
            if name not in col_map:
                return 0.0
            return round(float(row[col_map[name]]), 2)

        coords_seq.append(
            {
                "pelvisTilt": cdeg("pelvis_tilt"),
                "hipFlexR": cdeg("hip_flexion_r"),
                "hipFlexL": cdeg("hip_flexion_l"),
                "hipAddR": cdeg("hip_adduction_r"),
                "hipAddL": cdeg("hip_adduction_l"),
                "kneeFlexR": cdeg("knee_angle_r"),
                "kneeFlexL": cdeg("knee_angle_l"),
                "ankleDorsiR": cdeg("ankle_angle_r"),
                "ankleDorsiL": cdeg("ankle_angle_l"),
                "lumbarExt": cdeg("lumbar_extension"),
                "armFlexR": cdeg("arm_flex_r"),
                "armFlexL": cdeg("arm_flex_l"),
                "elbowFlexR": cdeg("elbow_flex_r"),
                "elbowFlexL": cdeg("elbow_flex_l"),
                "proSupR": cdeg("pro_sup_r"),
            }
        )

    # Center XZ at frame-0 pelvis and ground onto y = 0
    p0 = world_mats_seq[0]["pelvis"][:3, 3]
    dx = -float(p0[0])
    dz = -float(p0[2])

    frame_min_floor_y = np.zeros(n_frames, dtype=np.float64)
    frame_max_body_y = np.zeros(n_frames, dtype=np.float64)
    frame_min_foot_y = np.zeros(n_frames, dtype=np.float64)
    for f in range(n_frames):
        mn_fl = 1e9
        for fname in floor_bodies:
            T = world_mats_seq[f][fname]
            verts = body_meshes_three[fname].vertices @ T[:3, :3].T + T[:3, 3][None, :]
            mn_fl = min(mn_fl, float(verts[:, 1].min()))
        mn_ft = 1e9
        for fname in ("calcn_r", "calcn_l", "toes_r", "toes_l"):
            T = world_mats_seq[f][fname]
            verts = body_meshes_three[fname].vertices @ T[:3, :3].T + T[:3, 3][None, :]
            mn_ft = min(mn_ft, float(verts[:, 1].min()))
        Tt = world_mats_seq[f]["torso"]
        tverts = body_meshes_three["torso"].vertices @ Tt[:3, :3].T + Tt[:3, 3][None, :]
        frame_min_floor_y[f] = mn_fl
        frame_min_foot_y[f] = mn_ft
        frame_max_body_y[f] = float(tverts[:, 1].max())

    if ground_mode == "constant":
        const_dy = -float(frame_min_floor_y.min())
        per_frame_dy = np.full(n_frames, const_dy, dtype=np.float64)
    else:
        per_frame_dy = -frame_min_floor_y
        if n_frames > 15:
            b, a = butter(3, min(0.8, 5.0 / (0.5 * target_fps)), btype="low")
            per_frame_dy = filtfilt(b, a, per_frame_dy)

    # Stature: measured on upright clips from skull max - foot min; for prone pushup use neutral model stature (~1.79m)
    if is_pushup:
        stature_m = 1.791
    else:
        stature_m = round(float((frame_max_body_y - frame_min_foot_y).max()), 3)

    for f in range(n_frames):
        shift_f = np.array([dx, per_frame_dy[f], dz], dtype=np.float64)
        for bname in body_names:
            world_mats_seq[f][bname] = world_mats_seq[f][bname].copy()
            world_mats_seq[f][bname][:3, 3] += shift_f
        for jk in target_joints_seq[f]:
            target_joints_seq[f][jk] = target_joints_seq[f][jk] + shift_f

    # Symmetric periodic loop closure: smoothly taper both endpoints toward their midpoint (0.0 mm seam!)
    blend_len = min(8, max(4, n_frames // 6))
    if n_frames > 2 * blend_len + 2:
        T_mid_mats: dict[str, np.ndarray] = {}
        for bname in body_names:
            M0 = world_mats_seq[0][bname]
            ML = world_mats_seq[-1][bname]
            Mm = np.eye(4, dtype=np.float64)
            Mm[:3, 3] = 0.5 * (M0[:3, 3] + ML[:3, 3])
            rots = Rotation.from_matrix(np.stack([M0[:3, :3], ML[:3, :3]], axis=0))
            Mm[:3, :3] = Slerp([0.0, 1.0], rots)([0.5])[0].as_matrix()
            T_mid_mats[bname] = Mm
        j_mid = {jk: 0.5 * (target_joints_seq[0][jk] + target_joints_seq[-1][jk]) for jk in target_joints_seq[0]}
        c_mid = {ck: 0.5 * (coords_seq[0][ck] + coords_seq[-1][ck]) for ck in coords_seq[0]}

        for step in range(blend_len):
            # step=0 at exact boundary (w=1.0 -> midpoint), tapering smoothly to 0.0 at blend_len
            w = 0.5 * (1.0 + math.cos(math.pi * step / blend_len))
            for fi in (step, n_frames - 1 - step):
                for bname in body_names:
                    Ti = world_mats_seq[fi][bname]
                    Tm = T_mid_mats[bname]
                    Ti[:3, 3] = (1.0 - w) * Ti[:3, 3] + w * Tm[:3, 3]
                    rots = Rotation.from_matrix(np.stack([Ti[:3, :3], Tm[:3, :3]], axis=0))
                    Ti[:3, :3] = Slerp([0.0, 1.0], rots)([w])[0].as_matrix()
                for jk in target_joints_seq[fi]:
                    target_joints_seq[fi][jk] = (1.0 - w) * target_joints_seq[fi][jk] + w * j_mid[jk]
                for ck in coords_seq[fi]:
                    coords_seq[fi][ck] = round((1.0 - w) * coords_seq[fi][ck] + w * c_mid[ck], 2)

    calcn_r_xz, calcn_r_y = [], []
    calcn_l_xz, calcn_l_y = [], []
    hand_r_xz, hand_l_xz = [], []
    foot_r_pitch = []
    frames_out: list[dict] = []
    joints_out: list[dict] = []

    for f in range(n_frames):
        fm = world_mats_seq[f]
        calcn_r_xz.append(fm["calcn_r"][[0, 2], 3])
        calcn_r_y.append(fm["calcn_r"][1, 3])
        calcn_l_xz.append(fm["calcn_l"][[0, 2], 3])
        calcn_l_y.append(fm["calcn_l"][1, 3])
        hand_r_xz.append(fm["hand_r"][[0, 2], 3])
        hand_l_xz.append(fm["hand_l"][[0, 2], 3])
        fwd_r = fm["calcn_r"][:3, 2]
        foot_r_pitch.append(math.degrees(math.asin(np.clip(fwd_r[1], -1.0, 1.0))))

        local_transforms: dict[str, dict] = {}
        for bname in body_names:
            parent = BODY_PARENTS[bname]
            T_rel = fm[bname] if parent is None else np.linalg.inv(fm[parent]) @ fm[bname]
            pos, quat = mat4_to_pos_quat(T_rel)
            if f > 0:
                prev_q = frames_out[f - 1]["locals"][bname]["q"]
                if sum(a * b for a, b in zip(prev_q, quat)) < 0.0:
                    quat = [-v for v in quat]
            local_transforms[bname] = {"p": pos, "q": quat}

        frames_out.append(
            {
                "t": round(float(sample_times[f] - t_start), 4),
                "locals": local_transforms,
                "coords": coords_seq[f],
            }
        )

        jdict = {k: [round(float(x), 5) for x in v] for k, v in target_joints_seq[f].items()}
        for out_k, bname in (
            ("pelvis_fwd", "pelvis"),
            ("torso_fwd", "torso"),
            ("femur_r_fwd", "femur_r"),
            ("femur_l_fwd", "femur_l"),
            ("foot_r_fwd", "calcn_r"),
            ("foot_l_fwd", "calcn_l"),
        ):
            fv = fm[bname][:3, 2]
            fv = fv / max(float(np.linalg.norm(fv)), 1e-8)
            jdict[out_k] = [round(float(x), 5) for x in fv]
        joints_out.append(jdict)

    calcn_r_xz_arr = np.array(calcn_r_xz)
    calcn_l_xz_arr = np.array(calcn_l_xz)
    ex_type = clip_spec.get("exerciseType", "")
    if is_walk or is_airborne or ex_type in ("lunge", "hurdle_step", "slr", "side_tap"):
        # Walking, jumping, jumping jacks, and single-leg step/raise intentionally lift/step feet
        foot_slide_mm = 0.0
    elif is_pushup:
        sr = np.linalg.norm(np.array(hand_r_xz) - np.array(hand_r_xz)[0], axis=1).max() * 1000.0
        sl = np.linalg.norm(np.array(hand_l_xz) - np.array(hand_l_xz)[0], axis=1).max() * 1000.0
        foot_slide_mm = round(float(max(sr, sl)), 1)
    else:
        slide_r = np.linalg.norm(calcn_r_xz_arr - calcn_r_xz_arr[0], axis=1).max() * 1000.0
        slide_l = np.linalg.norm(calcn_l_xz_arr - calcn_l_xz_arr[0], axis=1).max() * 1000.0
        foot_slide_mm = round(float(max(slide_r, slide_l)), 1)
    foot_vertical_mm = round(float(max(np.ptp(calcn_r_y), np.ptp(calcn_l_y)) * 1000.0), 1)

    metrics = {
        "statureM": stature_m,
        "footSlideMm": foot_slide_mm,
        "footVerticalMm": foot_vertical_mm,
        "footPitchDriftDeg": round(float(np.ptp(foot_r_pitch)), 1),
        "minKneeFlexDeg": round(min(min(c["kneeFlexR"], c["kneeFlexL"]) for c in coords_seq), 1),
        "maxKneeFlexDeg": round(max(max(c["kneeFlexR"], c["kneeFlexL"]) for c in coords_seq), 1),
        "maxHipFlexDeg": round(max(max(c["hipFlexR"], c["hipFlexL"]) for c in coords_seq), 1),
        "bodyCount": len(body_names),
        "dofCount": len(col_map),
    }

    is_fault = bool(clip_spec.get("isFaultVariant", False))
    clip_json = {
        "id": clip_spec["id"],
        "name": clip_spec["name"],
        "enName": clip_spec["enName"],
        "category": clip_spec["category"],
        "exerciseType": clip_spec["exerciseType"],
        "license": clip_spec["license"],
        "sourceLabel": clip_spec["sourceLabel"],
        "description": clip_spec["description"],
        "isWalking": is_walk,
        "isAirborne": is_airborne,
        "isFaultVariant": is_fault,
        "fps": target_fps,
        "duration": round(duration, 3),
        "frameCount": n_frames,
        "metrics": metrics,
        "frames": frames_out,
    }
    if clip_spec.get("parentClipId"):
        clip_json["parentClipId"] = clip_spec["parentClipId"]
    if clip_spec.get("faultVariants"):
        clip_json["faultVariants"] = clip_spec["faultVariants"]

    target_json = {
        "id": clip_spec["id"],
        "name": clip_spec["name"],
        "category": clip_spec["category"],
        "exerciseType": clip_spec["exerciseType"],
        "fps": target_fps,
        "duration": round(duration, 3),
        "frameCount": n_frames,
        "isWalking": is_walk,
        "isAirborne": is_airborne,
        "isPushup": is_pushup,
        "isFaultVariant": is_fault,
        "frames": joints_out,
    }
    if clip_spec.get("parentClipId"):
        target_json["parentClipId"] = clip_spec["parentClipId"]
    if clip_spec.get("faultVariants"):
        target_json["faultVariants"] = clip_spec["faultVariants"]
    return clip_json, target_json


def main() -> None:
    t0 = time.time()
    PUBLIC_MODELS.mkdir(parents=True, exist_ok=True)
    IK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    opensim.Logger.setLevelString("Error")

    body_meshes_three = export_opensim_skeleton_glb(MODEL_PATH, PUBLIC_MODELS / "opensim-skeleton.glb")
    marked_osim = IK_CACHE_DIR / "LaiUhlrich2022_marked.osim"
    marker_weights = build_marked_opensim_model(MODEL_PATH, marked_osim)

    model = opensim.Model(str(MODEL_PATH))
    state = model.initSystem()

    uiprmd_corr = UIPRMD_DIR / "Segmented_Movements.zip"
    uiprmd_inc = UIPRMD_DIR / "Incorrect_Segmented_Movements.zip"
    irds_zip = IRDS_DIR / "SkeletonData.zip"

    # 21 real-MoCap / CC0 standard gym & rehab exercises + 10 paired real captured faulty-form clips (31 total)
    raw_specs = [
        # --- 下肢 (Lower Body: 8 standard clips) ---
        {
            "id": "opensim_squat",
            "name": "标准深蹲（斯坦福实测）",
            "enName": "Standard Squat (Stanford Lab)",
            "category": "下肢",
            "exerciseType": "squat",
            "license": "Apache-2.0",
            "sourceLabel": "Stanford OpenCap (squats.mot)",
            "description": "斯坦福 OpenCap 真实人体标准深蹲完整单周期，Simbody 刚体正运动学直接求值。",
            "source_kind": "mot",
            "mot_path": OSIM_DIR / "squats_sync2.mot",
            "mode": "squat",
            "faultVariants": [
                {
                    "clipId": "uiprmd_squat_inc",
                    "label": "实采错误：下蹲不足+躯干前倾代偿",
                    "enLabel": "Real Fault: Shallow Squat + Forward Trunk Lean",
                    "faultTag": "UI-PRMD 实测错误 · 屈膝不足且躯干前倾 65°+",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m01_s03_e02_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "cmu_lunge",
            "name": "弓箭步 / 箭步蹲（CMU 光学动捕）",
            "enName": "Forward Lunge (CMU Vicon MoCap)",
            "category": "下肢",
            "exerciseType": "lunge",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #144_17 (Lunges, 120Hz Vicon)",
            "description": "CMU 光学动捕实验室真实弓箭步单周期（站立跨步下蹲至深度弓箭步后回站），经 OpenSim 虚拟标记 IK 求解。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "144_17.bvh",
            "t_start": 5.65,
            "t_end": 8.35,
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_lunge_inc",
                    "label": "实采错误：过度前倾塌腰弓箭步",
                    "enLabel": "Real Fault: Forward Lean + Unstable Inline Lunge",
                    "faultTag": "UI-PRMD 实测错误 · 弓箭步躯干前倾 52°+",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m03_s06_e07_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "uiprmd_side_lunge",
            "name": "侧弓步（UI-PRMD 光学动捕）",
            "enName": "Side Lunge (UI-PRMD Vicon)",
            "category": "下肢",
            "exerciseType": "side_lunge",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Vicon (m04_s02_e10)",
            "description": "UI-PRMD Vicon 100Hz 真实侧弓步动作，宽距站立侧向重心转移深蹲后回位，适合观察髋内收与侧倾稳定。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_corr,
            "member_path": "Segmented Movements/Vicon/Positions/m04_s02_e10_positions.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_side_lunge_inc",
                    "label": "实采错误：侧弓步深蹲不足+严重塌腰前倾",
                    "enLabel": "Real Fault: Shallow Side Lunge + Trunk Collapse",
                    "faultTag": "UI-PRMD 实测错误 · 下蹲幅度减半且躯干前倾 85°+",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m04_s02_e10_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "cmu_sit_to_stand",
            "name": "坐立起 / 箱式深蹲（CMU 光学动捕）",
            "enName": "Sit-to-Stand / Box Squat (CMU Vicon)",
            "category": "下肢",
            "exerciseType": "sit_to_stand",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #143_18 (Sit Down & Get Up, 120Hz)",
            "description": "真实人体坐下与站起完整功能性下肢动作周期（屈膝 100°+ 后髋膝协同伸展站立）。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "143_18.bvh",
            "t_start": 0.80,
            "t_end": 3.45,
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_sts_inc",
                    "label": "实采错误：惯性过度前倾猛起",
                    "enLabel": "Real Fault: Excessive Trunk Lean Sit-to-Stand",
                    "faultTag": "UI-PRMD 实测错误 · 躯干前倾甩动借力 70°",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m05_s01_e02_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "cmu_hip_hinge",
            "name": "俯身髋铰链 / 硬拉模式（CMU 光学动捕）",
            "enName": "Hip Hinge / Deadlift Pattern (CMU Vicon)",
            "category": "下肢",
            "exerciseType": "deadlift",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #14_20 (Bend & Rise Hip Hinge, 120Hz)",
            "description": "真实人体屈髋俯身与伸髋拉起（直腿硬拉/早安式髋铰链生物力学模式，重点检验后链与腰椎前倾力矩）。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "14_20.bvh",
            "t_start": 15.65,
            "t_end": 17.10,
            "mode": "full",
        },
        {
            "id": "cmu_vertical_jump",
            "name": "反向纵跳 / 落地缓冲（CMU 光学动捕）",
            "enName": "Countermovement Vertical Jump (CMU Vicon)",
            "category": "下肢",
            "exerciseType": "jump",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #143_06 (Jumping Heights, 120Hz)",
            "description": "真实人体下蹲预摆—腾空纵跳—屈膝缓冲落地全过程，保留离地腾空高度以观察着地膝外翻风险。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "143_06.bvh",
            "t_start": 0.90,
            "t_end": 3.15,
            "isAirborne": True,
            "groundMode": "constant",
            "mode": "full",
        },
        {
            "id": "uiprmd_hurdle_step",
            "name": "高抬腿跨栏步（UI-PRMD 光学动捕）",
            "enName": "Hurdle Step / High Knee (UI-PRMD Vicon)",
            "category": "下肢",
            "exerciseType": "hurdle_step",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Vicon (m02_s02_e05)",
            "description": "UI-PRMD Vicon 单腿高抬跨栏步实测，检验单腿支撑骨盆稳定与屈髋抬腿高度。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_corr,
            "member_path": "Segmented Movements/Vicon/Positions/m02_s02_e05_positions.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_hurdle_inc",
                    "label": "实采错误：抬腿受限+躯干歪斜代偿",
                    "enLabel": "Real Fault: Limited Lift + Trunk Tilt Compensation",
                    "faultTag": "UI-PRMD 实测错误 · 抬膝不足且躯干歪斜 47°",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m02_s02_e08_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "uiprmd_slr",
            "name": "站姿直腿前抬（UI-PRMD 光学动捕）",
            "enName": "Standing Active Straight Leg Raise (UI-PRMD Vicon)",
            "category": "下肢",
            "exerciseType": "slr",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Vicon (m06_s02_e05)",
            "description": "UI-PRMD 站姿主动直腿前抬实测（单腿伸直抬高至水平以上），评估腘绳肌柔韧性与骨盆中立控制。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_corr,
            "member_path": "Segmented Movements/Vicon/Positions/m06_s02_e05_positions.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_slr_inc",
                    "label": "实采错误：抬腿高度受限+躯干后仰代偿",
                    "enLabel": "Real Fault: Reduced SLR Height + Trunk Lean Back",
                    "faultTag": "UI-PRMD 实测错误 · 抬腿受限且躯干后仰 27°",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m06_s02_e10_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        # --- 上肢 (Upper Body: 8 standard clips) ---
        {
            "id": "m2m_pushup",
            "name": "标准俯卧撑（Mesh2Motion CC0）",
            "enName": "Standard Pushup (Mesh2Motion CC0)",
            "category": "上肢",
            "exerciseType": "pushup",
            "license": "CC0 1.0 Universal",
            "sourceLabel": "Mesh2Motion Addon (Pushup, CC0 1.0)",
            "description": "俯卧平板支撑屈肘下放至胸贴近地面并推起，双手与足尖同步贴地约束。",
            "source_kind": "glb",
            "glb_path": PUBLIC_MODELS / "mesh2motion-addon.glb",
            "anim_name": "Pushup",
            "mode": "full",
        },
        {
            "id": "opensim_arm_raise",
            "name": "单臂过头举臂（斯坦福实测）",
            "enName": "Unilateral Overhead Arm Raise (Stanford Lab)",
            "category": "上肢",
            "exerciseType": "arm_raise",
            "license": "Apache-2.0",
            "sourceLabel": "Stanford OpenCap (squats-with-arm-raise.mot)",
            "description": "站立位单侧过头举臂实测动作（肩关节前屈至 165°），适合对比肩盂肱关节与手肘运动表现。",
            "source_kind": "mot",
            "mot_path": OSIM_DIR / "squats-with-arm-raise.mot",
            "mode": "arm_raise",
        },
        {
            "id": "cmu_overhead_press",
            "name": "双臂过头推举（CMU 光学动捕）",
            "enName": "Bilateral Overhead Press / Reach (CMU Vicon)",
            "category": "上肢",
            "exerciseType": "overhead_press",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #86_02 (Overhead Reach/Press, 120Hz)",
            "description": "站立位双臂对称前屈推举过头再回落，重点观察双肩动作对称性与上肢力线。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "86_02.bvh",
            "t_start": 26.55,
            "t_end": 29.75,
            "mode": "full",
        },
        {
            "id": "cmu_lateral_raise",
            "name": "站姿侧平举 / 肩外展（CMU 光学动捕）",
            "enName": "Lateral Shoulder Abduction (CMU Vicon)",
            "category": "上肢",
            "exerciseType": "shoulder_abduction",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #143_21 (Range of Motion Abduction, 120Hz)",
            "description": "双臂沿冠状面外展至水平位（侧平举）再缓慢下放，用于评估肩外展力矩与上斜方肌控制。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "143_21.bvh",
            "t_start": 3.20,
            "t_end": 4.90,
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_abduction_inc",
                    "label": "实采错误：肩外展躯干侧倾歪斜代偿",
                    "enLabel": "Real Fault: Lateral Trunk Lean During Shoulder Abduction",
                    "faultTag": "UI-PRMD 实测错误 · 外展过程躯干侧倾代偿 29.5°",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m07_s01_e07_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "irds_bicep_curl",
            "name": "单臂屈肘弯举（IntelliRehabDS 实采）",
            "enName": "Unilateral Elbow Flexion / Curl (IntelliRehabDS)",
            "category": "上肢",
            "exerciseType": "bicep_curl",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Kinect v2 (211_18_1_4_1_stand)",
            "description": "IntelliRehabDS 站立位单臂屈肘弯举标准实采，展示完整肱二头肌向心收缩与离心下放。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/211_18_1_4_1_stand.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "irds_bicep_curl_inc",
                    "label": "实采错误：屈肘幅度受限+身体晃动代偿",
                    "enLabel": "Real Fault: Restricted Curl ROM + Trunk Sway",
                    "faultTag": "IntelliRehabDS 患者实采 · 肘屈不足且躯干代偿晃动",
                    "dataset": "IntelliRehabDS (Kinect v2)",
                    "trial": "206_18_1_12_2_stand.txt",
                    "license": "CC-BY-4.0",
                }
            ],
        },
        {
            "id": "irds_shoulder_fwd_elev",
            "name": "双臂前上举（IntelliRehabDS 实采）",
            "enName": "Bilateral Shoulder Forward Elevation (IntelliRehabDS)",
            "category": "上肢",
            "exerciseType": "shoulder_elevation",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Kinect v2 (213_18_6_6_1_stand)",
            "description": "IntelliRehabDS 双臂保持伸直对称前平上举过头，再缓慢回落至体侧。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/213_18_6_6_1_stand.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "irds_shoulder_fwd_elev_inc",
                    "label": "实采错误：肩前上举严重受限+斜倾代偿",
                    "enLabel": "Real Fault: Severe Elevation Deficit + Trunk Compensation",
                    "faultTag": "IntelliRehabDS 患者实采 · 上举幅度减半且伴随侧倾代偿",
                    "dataset": "IntelliRehabDS (Kinect v2)",
                    "trial": "215_18_6_9_2_stand.txt",
                    "license": "CC-BY-4.0",
                }
            ],
        },
        {
            "id": "uiprmd_shoulder_ext",
            "name": "站姿肩关节后伸（UI-PRMD 光学动捕）",
            "enName": "Standing Shoulder Extension (UI-PRMD Vicon)",
            "category": "上肢",
            "exerciseType": "shoulder_extension",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Vicon (m08_s03_e02)",
            "description": "UI-PRMD 站立位直臂向后伸展（重点评估背阔肌/三角肌后束伸展与躯干前倾抗代偿）。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_corr,
            "member_path": "Segmented Movements/Vicon/Positions/m08_s03_e02_positions.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "uiprmd_shoulder_ext_inc",
                    "label": "实采错误：后伸幅度不足+代偿性前倾",
                    "enLabel": "Real Fault: Limited Extension + Forward Trunk Lean",
                    "faultTag": "UI-PRMD 实测错误 · 肩后伸幅度受限伴随躯干前倾 15°",
                    "dataset": "UI-PRMD (Vicon 100Hz)",
                    "trial": "m08_s01_e10_positions_inc.txt",
                    "license": "PDDL v1.0",
                }
            ],
        },
        {
            "id": "cmu_front_raise",
            "name": "交替前平举（CMU 光学动捕）",
            "enName": "Alternating Front Raise (CMU Vicon)",
            "category": "上肢",
            "exerciseType": "front_raise",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #86_02 (Alternating Front Raise, 120Hz)",
            "description": "站立位左右臂交替直臂前平举至肩水平高度，检验抗旋转核心稳定性与双侧肩屈对称性。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "86_02.bvh",
            "t_start": 74.70,
            "t_end": 76.30,
            "mode": "full",
        },
        # --- 核心与全身 (Core & Full Body: 5 standard clips) ---
        {
            "id": "cmu_jumping_jacks",
            "name": "开合跳（CMU 光学动捕）",
            "enName": "Jumping Jacks (CMU Vicon MoCap)",
            "category": "核心与全身",
            "exerciseType": "jumping_jacks",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #22_16 (Synchronized Jumping Jacks, 120Hz)",
            "description": "全身有氧开合跳（双脚开合跳跃与双臂侧上举击掌同步），保留腾空周期与着地缓冲。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "22_16.bvh",
            "t_start": 0.95,
            "t_end": 2.05,
            "isAirborne": True,
            "groundMode": "constant",
            "mode": "full",
        },
        {
            "id": "cmu_trunk_twist",
            "name": "站姿躯干转体（CMU 光学动捕）",
            "enName": "Standing Trunk Rotation (CMU Vicon)",
            "category": "核心与全身",
            "exerciseType": "trunk_rotation",
            "license": "CMU MoCap (Public Research/Free)",
            "sourceLabel": "CMU MoCap #14_20 (Side Twists, 120Hz)",
            "description": "双足稳定踩地、骨盆保持中立下的胸腰椎左右交替转体，展示核心抗旋与旋转控制能力。",
            "source_kind": "bvh",
            "bvh_path": CMU_DIR / "14_20.bvh",
            "t_start": 5.35,
            "t_end": 7.60,
            "mode": "full",
        },
        {
            "id": "opensim_walk",
            "name": "自然步态行走（斯坦福实测）",
            "enName": "Natural Gait Walk (Stanford Lab)",
            "category": "核心与全身",
            "exerciseType": "walk",
            "license": "Apache-2.0",
            "sourceLabel": "Stanford OpenCap (walk.mot)",
            "description": "真实人体完整左右双步步态周期（原位展示以便与 MHR 并排对比足跟触地与摆动相）。",
            "source_kind": "mot",
            "mot_path": OSIM_DIR / "walk.mot",
            "isWalking": True,
            "mode": "walk",
        },
        {
            "id": "opencap_squat_arm_raise",
            "name": "前平举复合深蹲（斯坦福 5 机位实测）",
            "enName": "Squat with Forward Arm Raise (Stanford 5-Cam)",
            "category": "核心与全身",
            "exerciseType": "squat_arm_raise",
            "license": "Apache-2.0",
            "sourceLabel": "Stanford OpenCap Lab Validation (squats1.mot)",
            "description": "斯坦福 5 机位光学验证标准复合动作：下蹲 90° 同步双臂前举 115°，整合上下肢核心协调。",
            "source_kind": "mot",
            "mot_path": OSIM_DIR / "squats1.mot",
            "mode": "squat",
        },
        {
            "id": "irds_side_tap",
            "name": "侧步点地 / 髋外展（IntelliRehabDS 实采）",
            "enName": "Lateral Side Tap / Hip Abduction (IntelliRehabDS)",
            "category": "核心与全身",
            "exerciseType": "side_tap",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Kinect v2 (305_18_8_12_1_stand)",
            "description": "IntelliRehabDS 站立位单侧髋外展侧点地动作，用于评估臀中肌外展控制与支撑侧平衡。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/305_18_8_12_1_stand.txt",
            "mode": "full",
            "faultVariants": [
                {
                    "clipId": "irds_side_tap_inc",
                    "label": "实采错误：侧步幅受限+躯干侧移失稳",
                    "enLabel": "Real Fault: Shortened Side Tap + Trunk Shift",
                    "faultTag": "IntelliRehabDS 患者实采 · 侧点步幅度减半且重心代偿晃动",
                    "dataset": "IntelliRehabDS (Kinect v2)",
                    "trial": "206_18_8_8_2_stand.txt",
                    "license": "CC-BY-4.0",
                }
            ],
        },
        # --- Baked Real Open-Source Faulty-Posture Clips (isFaultVariant=True) ---
        {
            "id": "uiprmd_squat_inc",
            "parentClipId": "opensim_squat",
            "isFaultVariant": True,
            "name": "深蹲错误实采（UI-PRMD）",
            "enName": "Incorrect Squat (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "squat",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m01_s03_e02_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误深蹲：下蹲深度不足且躯干过度前倾。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m01_s03_e02_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_lunge_inc",
            "parentClipId": "cmu_lunge",
            "isFaultVariant": True,
            "name": "弓箭步错误实采（UI-PRMD）",
            "enName": "Incorrect Inline Lunge (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "lunge",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m03_s06_e07_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误弓箭步：躯干过度前倾且重心不稳。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m03_s06_e07_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_side_lunge_inc",
            "parentClipId": "uiprmd_side_lunge",
            "isFaultVariant": True,
            "name": "侧弓步错误实采（UI-PRMD）",
            "enName": "Incorrect Side Lunge (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "side_lunge",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m04_s02_e10_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误侧弓步：下蹲幅度不足且躯干过度折腰前倾。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m04_s02_e10_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_sts_inc",
            "parentClipId": "cmu_sit_to_stand",
            "isFaultVariant": True,
            "name": "坐立起错误实采（UI-PRMD）",
            "enName": "Incorrect Sit-to-Stand (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "sit_to_stand",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m05_s01_e02_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误坐立起：大幅前倾甩动惯性起身。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m05_s01_e02_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_hurdle_inc",
            "parentClipId": "uiprmd_hurdle_step",
            "isFaultVariant": True,
            "name": "跨栏步错误实采（UI-PRMD）",
            "enName": "Incorrect Hurdle Step (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "hurdle_step",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m02_s02_e08_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误跨栏步：抬腿高度受限且躯干明显倾斜代偿。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m02_s02_e08_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_slr_inc",
            "parentClipId": "uiprmd_slr",
            "isFaultVariant": True,
            "name": "直腿前抬错误实采（UI-PRMD）",
            "enName": "Incorrect Straight Leg Raise (UI-PRMD)",
            "category": "下肢",
            "exerciseType": "slr",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m06_s02_e10_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误直腿抬高：抬腿受限且躯干后仰代偿。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m06_s02_e10_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_abduction_inc",
            "parentClipId": "cmu_lateral_raise",
            "isFaultVariant": True,
            "name": "肩外展错误实采（UI-PRMD）",
            "enName": "Incorrect Shoulder Abduction (UI-PRMD)",
            "category": "上肢",
            "exerciseType": "shoulder_abduction",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m07_s01_e07_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误肩外展：伴随明显躯干侧倾歪斜代偿。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m07_s01_e07_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "irds_bicep_curl_inc",
            "parentClipId": "irds_bicep_curl",
            "isFaultVariant": True,
            "name": "弯举错误实采（IntelliRehabDS）",
            "enName": "Incorrect Bicep Curl (IntelliRehabDS)",
            "category": "上肢",
            "exerciseType": "bicep_curl",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Incorrect (206_18_1_12_2_stand)",
            "description": "IntelliRehabDS 患者真实采集错误屈肘：屈肘幅度受限且伴随肩部代偿晃动。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/206_18_1_12_2_stand.txt",
            "mode": "full",
        },
        {
            "id": "irds_shoulder_fwd_elev_inc",
            "parentClipId": "irds_shoulder_fwd_elev",
            "isFaultVariant": True,
            "name": "前上举错误实采（IntelliRehabDS）",
            "enName": "Incorrect Shoulder Elevation (IntelliRehabDS)",
            "category": "上肢",
            "exerciseType": "shoulder_elevation",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Incorrect (215_18_6_9_2_stand)",
            "description": "IntelliRehabDS 患者真实采集错误前上举：上举高度不足且躯干斜倾代偿。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/215_18_6_9_2_stand.txt",
            "mode": "full",
        },
        {
            "id": "uiprmd_shoulder_ext_inc",
            "parentClipId": "uiprmd_shoulder_ext",
            "isFaultVariant": True,
            "name": "肩后伸错误实采（UI-PRMD）",
            "enName": "Incorrect Shoulder Extension (UI-PRMD)",
            "category": "上肢",
            "exerciseType": "shoulder_extension",
            "license": "PDDL v1.0",
            "sourceLabel": "UI-PRMD Incorrect (m08_s01_e10_positions_inc)",
            "description": "UI-PRMD Vicon 真实采集错误肩后伸：后伸受限且躯干代偿前倾。",
            "source_kind": "uiprmd",
            "zip_path": uiprmd_inc,
            "member_path": "Incorrect Segmented Movements/Vicon/Positions/m08_s01_e10_positions_inc.txt",
            "mode": "full",
        },
        {
            "id": "irds_side_tap_inc",
            "parentClipId": "irds_side_tap",
            "isFaultVariant": True,
            "name": "侧点步错误实采（IntelliRehabDS）",
            "enName": "Incorrect Side Tap (IntelliRehabDS)",
            "category": "核心与全身",
            "exerciseType": "side_tap",
            "license": "CC-BY-4.0",
            "sourceLabel": "IntelliRehabDS Incorrect (206_18_8_8_2_stand)",
            "description": "IntelliRehabDS 患者真实采集错误侧点步：侧步幅受限且骨盆侧移代偿。",
            "source_kind": "irds",
            "zip_path": irds_zip,
            "member_path": "SkeletonData/Simplified/206_18_8_8_2_stand.txt",
            "mode": "full",
        },
    ]

    clips_out = []
    targets_out = []

    for spec in raw_specs:
        cid = spec["id"]
        skind = spec["source_kind"]
        if skind in ("bvh", "glb", "uiprmd", "irds"):
            if skind == "bvh":
                frames_3d, _ = extract_cmu_bvh_markers(
                    spec["bvh_path"],
                    spec["t_start"],
                    spec["t_end"],
                    target_fps=30.0,
                    is_airborne=bool(spec.get("isAirborne", False)),
                )
            elif skind == "glb":
                frames_3d, _ = extract_glb_markers(
                    spec["glb_path"],
                    spec["anim_name"],
                    target_fps=30.0,
                )
            elif skind == "uiprmd":
                frames_3d, _ = extract_uiprmd_markers(
                    spec["zip_path"],
                    spec["member_path"],
                    target_fps=30.0,
                )
            else:
                frames_3d, _ = extract_intellirehabds_markers(
                    spec["zip_path"],
                    spec["member_path"],
                    target_fps=30.0,
                )

            trc_p = IK_CACHE_DIR / f"{cid}.trc"
            mot_p = IK_CACHE_DIR / f"{cid}.mot"
            if skind == "glb":
                w_ovr = {
                    "wrist_r": 14.0,
                    "wrist_l": 14.0,
                    "toe_r": 10.0,
                    "toe_l": 10.0,
                    "ankle_r": 5.0,
                    "ankle_l": 5.0,
                    "shoulder_r": 1.6,
                    "shoulder_l": 1.6,
                    "pelvis": 1.4,
                    "chest": 1.8,
                    "pelvis_fwd": 1.0,
                    "torso_fwd": 1.0,
                }
            elif not spec.get("isAirborne") and spec.get("exerciseType") not in ("lunge", "hurdle_step", "slr", "side_tap"):
                w_ovr = {"ankle_r": 6.5, "ankle_l": 6.5, "toe_r": 5.0, "toe_l": 5.0}
            else:
                w_ovr = None
            solve_opensim_ik_from_markers(marked_osim, marker_weights, frames_3d, 30.0, trc_p, mot_p, weight_overrides=w_ovr)
            spec["mot_path"] = mot_p

        c_json, t_json = evaluate_clip(model, state, body_meshes_three, spec, target_fps=30.0)
        clips_out.append(c_json)
        targets_out.append(t_json)
        m = c_json["metrics"]
        print(
            f"  [{cid:18s}] {spec['category']:5s} T={c_json['frameCount']:2d}, dur={c_json['duration']:4.2f}s, "
            f"stature={m['statureM']:.3f}m, knee={m['minKneeFlexDeg']:4.1f}..{m['maxKneeFlexDeg']:5.1f}°, "
            f"hipMax={m['maxHipFlexDeg']:5.1f}°, footSlide={m['footSlideMm']:4.1f}mm, footVert={m['footVerticalMm']:5.1f}mm"
        )

    bundle = {
        "schemaVersion": 1,
        "engine": "OpenSim 4.6 (Simbody FK)",
        "modelName": "LaiUhlrich2022_scaled.osim",
        "license": "Apache-2.0",
        "parentMap": BODY_PARENTS,
        "clips": clips_out,
    }
    motions_path = PUBLIC_MODELS / "opensim-motions.json"
    motions_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

    targets_path = OSIM_DIR / "target_joints.json"
    targets_path.write_text(json.dumps({"clips": targets_out}, ensure_ascii=False), encoding="utf-8")

    print(
        f"Saved {len(clips_out)} clips to {motions_path.relative_to(ROOT)} ({motions_path.stat().st_size / 1024:.1f} KB) "
        f"and {targets_path.relative_to(ROOT)} in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
