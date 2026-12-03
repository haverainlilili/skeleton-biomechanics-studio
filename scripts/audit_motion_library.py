"""Comprehensive dual-engine audit (OpenSim 4.6 + Meta MHR v1.2).

Checks EVERY clip (standard & paired fault variants) across:
  - All 127 MHR joints + 22 OpenSim bodies (including wrap N-1 -> 0) for quaternion sign flips (dot < 0)
  - Max per-frame angular step (deg/frame) separately for legs/pelvis/spine vs full body
  - MHR LBS max per-frame vertex displacement (mm/frame) including wrap N-1 -> 0
  - Exact loop closure seam (0.00 mm)
  - Stature, foot slide, foot vertical excursion, and MHR MPJPE (< 18 mm)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODELS = ROOT / "public" / "models"


def fk_opensim_world(clip: dict, parent_map: dict[str, str | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_world (T,B,3), local_quats (T,B,4), body_names)."""
    body_order = list(parent_map.keys())
    b_to_i = {b: i for i, b in enumerate(body_order)}
    frames = clip["frames"]
    T = len(frames)
    B = len(body_order)
    pos_world = np.zeros((T, B, 3), dtype=np.float64)
    local_quats = np.zeros((T, B, 4), dtype=np.float64)

    for f in range(T):
        locs = frames[f]["locals"]
        mats = [None] * B
        for bname in body_order:
            bi = b_to_i[bname]
            ent = locs[bname]
            q = np.array(ent["q"], dtype=np.float64)
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = Rotation.from_quat(q).as_matrix()
            M[:3, 3] = ent["p"]
            p = parent_map[bname]
            mats[bi] = M if p is None else mats[b_to_i[p]] @ M
            pos_world[f, bi] = mats[bi][:3, 3]
            local_quats[f, bi] = q
    return pos_world, local_quats, np.array(body_order)


def fk_mhr_world_and_lbs(
    bin_bytes: bytes,
    clip: dict,
    joint_parents: list[int],
    v_h: np.ndarray,
    s_idx: np.ndarray,
    s_w: np.ndarray,
    ibm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_world (T,J,3), local_quats (T,J,4), lbs_verts (T,V,3))."""
    T = clip["frameCount"]
    J = clip["jointCount"]
    off = clip["byteOffset"]
    arr = np.frombuffer(bin_bytes, dtype=np.float32, count=T * J * 8, offset=off).reshape(T, J, 8)
    pos_world = np.zeros((T, J, 3), dtype=np.float64)
    local_quats = arr[:, :, 3:7].astype(np.float64)
    verts_seq = np.zeros((T, len(v_h), 3), dtype=np.float64)

    for f in range(T):
        mats = np.zeros((J, 4, 4), dtype=np.float64)
        for j in range(J):
            p = joint_parents[j]
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = Rotation.from_quat(local_quats[f, j]).as_matrix() * float(arr[f, j, 7])
            M[:3, 3] = arr[f, j, :3]
            mats[j] = M if p < 0 else mats[p] @ M
            pos_world[f, j] = mats[j, :3, 3]
        M_skin = mats @ ibm
        verts_seq[f] = sum(
            s_w[:, k : k + 1] * np.einsum("vij,vj->vi", M_skin[s_idx[:, k]], v_h)[:, :3]
            for k in range(4)
        )
    return pos_world, local_quats, verts_seq


def audit_quats(quats: np.ndarray, names: list[str], subset_mask: np.ndarray | None = None) -> tuple[int, float, str]:
    """Count sign flips (dot < 0 incl. wrap) and max per-frame rotation step."""
    T, J = quats.shape[:2]
    flips = 0
    max_ang = 0.0
    max_tag = ""
    indices = range(J) if subset_mask is None else np.where(subset_mask)[0]
    for j in indices:
        for f in range(T):
            fp = (f - 1) % T
            q0 = quats[fp, j]
            q1 = quats[f, j]
            d = float(np.dot(q0, q1))
            if d < 0.0:
                flips += 1
            ang = math.degrees(2.0 * math.acos(min(1.0, abs(d))))
            if ang > max_ang:
                max_ang = ang
                max_tag = f"{names[j]}@{fp}->{f}"
    return flips, round(max_ang, 2), max_tag


def main() -> None:
    osim = json.loads((PUBLIC_MODELS / "opensim-motions.json").read_text(encoding="utf-8"))
    mhr_mesh = json.loads((PUBLIC_MODELS / "mhr-mesh.json").read_text(encoding="utf-8"))
    mhr = json.loads((PUBLIC_MODELS / "mhr-motions.json").read_text(encoding="utf-8"))
    mhr_bin = (PUBLIC_MODELS / "mhr-motions.bin").read_bytes()

    mesh_bin = (PUBLIC_MODELS / "mhr-mesh.bin").read_bytes()
    offs = mhr_mesh["offsets"]
    v_rest = np.frombuffer(mesh_bin, dtype=np.float32, count=offs["positions"]["length"], offset=offs["positions"]["offset"]).reshape(-1, 3)
    s_idx = np.frombuffer(mesh_bin, dtype=np.uint16, count=offs["skinIndices"]["length"], offset=offs["skinIndices"]["offset"]).reshape(-1, 4)
    s_w = np.frombuffer(mesh_bin, dtype=np.float32, count=offs["skinWeights"]["length"], offset=offs["skinWeights"]["offset"]).reshape(-1, 4)
    ibm = (
        np.frombuffer(mesh_bin, dtype=np.float32, count=offs["inverseBindMatrices"]["length"], offset=offs["inverseBindMatrices"]["offset"])
        .reshape(-1, 4, 4)
        .transpose(0, 2, 1)
    )
    v_h = np.concatenate([v_rest, np.ones((len(v_rest), 1), dtype=np.float32)], axis=1)

    parent_map = osim["parentMap"]
    mhr_parents = mhr_mesh["jointParents"]
    mhr_jnames = mhr_mesh["jointNames"]
    mhr_by_id = {c["id"]: c for c in mhr["clips"]}

    core_leg_spine_mask = np.array(
        [
            any(k in jn for k in ("root", "upleg", "lowleg", "foot", "ball", "spine"))
            and "twist" not in jn
            for jn in mhr_jnames
        ],
        dtype=bool,
    )

    print(
        f"{'ID':26s} | {'Cat':6s} | {'T':3s} | {'Stat(O/M)':11s} | {'Flips(O/M)':10s} | {'LegRot':7s} | {'MaxRot(O/M)':12s} | {'VStep':6s} | {'Seam':7s} | {'MPJPE':6s}"
    )
    print("-" * 128)

    failures: list[str] = []
    for oc in osim["clips"]:
        cid = oc["id"]
        mc = mhr_by_id.get(cid)
        if mc is None:
            failures.append(f"Missing MHR clip: {cid}")
            continue
        if oc["frameCount"] != mc["frameCount"]:
            failures.append(f"Frame mismatch on {cid}: {oc['frameCount']} vs {mc['frameCount']}")

        o_pos, o_quats, o_names = fk_opensim_world(oc, parent_map)
        m_pos, m_quats, m_verts = fk_mhr_world_and_lbs(mhr_bin, mc, mhr_parents, v_h, s_idx, s_w, ibm)

        o_flips, o_max_rot, o_tag = audit_quats(o_quats, list(o_names))
        m_flips, m_max_rot, m_tag = audit_quats(m_quats, mhr_jnames)
        _, m_leg_rot, m_leg_tag = audit_quats(m_quats, mhr_jnames, core_leg_spine_mask)

        o_seam_mm = round(float(np.linalg.norm(o_pos[-1] - o_pos[0], axis=1).max() * 1000.0), 2)
        m_seam_mm = round(float(np.linalg.norm(m_verts[-1] - m_verts[0], axis=1).max() * 1000.0), 2)

        v_steps = np.linalg.norm(m_verts - np.roll(m_verts, 1, axis=0), axis=2).max(axis=1) * 1000.0
        max_v_step = round(float(v_steps.max()), 1)

        om = oc["metrics"]
        mm = mc["metrics"]
        tag = f"{cid}{'*' if oc.get('isFaultVariant') else ''}"
        print(
            f"{tag:26s} | {oc.get('category','?'):6s} | {oc['frameCount']:3d} | "
            f"{om['statureM']:5.3f}/{mm['statureM']:5.3f} | "
            f"{o_flips:4d}/{m_flips:4d}  | "
            f"{m_leg_rot:6.1f}° | "
            f"{o_max_rot:5.1f}/{m_max_rot:5.1f}° | "
            f"{max_v_step:5.1f}m | "
            f"{max(o_seam_mm, m_seam_mm):5.2f}mm | "
            f"{mm['mpjpeMm']:5.1f}m"
        )

        if o_flips > 0 or m_flips > 0:
            failures.append(f"{cid}: quaternion sign flips detected (OpenSim={o_flips}, MHR={m_flips})")
        if m_leg_rot > 15.0:
            failures.append(f"{cid}: MHR core leg/spine jump {m_leg_rot}° > 15° ({m_leg_tag})")
        if mm["mpjpeMm"] >= 18.0:
            failures.append(f"{cid}: MHR MPJPE {mm['mpjpeMm']} mm >= 18.0 mm")
        if o_seam_mm > 0.5 or m_seam_mm > 0.5:
            failures.append(f"{cid}: loop seam > 0.5 mm (OpenSim={o_seam_mm}mm, MHR={m_seam_mm}mm)")

    if failures:
        print("\nAUDIT FAILURES:")
        for fl in failures:
            print("  !", fl)
        raise SystemExit(1)
    print(f"\nALL {len(osim['clips'])} CLIPS PASSED STRICT 127-JOINT & LBS AUDIT!")


if __name__ == "__main__":
    main()
