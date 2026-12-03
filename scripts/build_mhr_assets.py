"""Build Scheme 3 (Meta MHR v1.2) assets fitted to the exact same OpenSim Stanford lab trials.

Must be run in osteofit_bio with KMP_DUPLICATE_LIB_OK=TRUE if needed.

Outputs:
  - public/models/mhr-mesh.json     (manifest, joint names/parents, bone pairs, binary offsets)
  - public/models/mhr-mesh.bin      (rest positions, normals, indices, top-4 skinIndices/Weights, inverseBindMatrices)
  - public/models/mhr-motions.json  (manifest, fitting MPJPE, foot slide, per-frame joint angles)
  - public/models/mhr-motions.bin   (packed Float32 per-frame parent-relative [pos3, quat4, scale1] x 127 joints)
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

import torch
torch.set_num_threads(1)
import numpy as np
import trimesh
from mhr import MHR
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OSIM_DIR = ROOT / "data" / "opensim"
MHR_ASSETS_DIR = ROOT / "data" / "mhr" / "assets"
PUBLIC_MODELS = ROOT / "public" / "models"

# Mapping from OpenSim target joint key -> MHR joint name
JOINT_CORRESPONDENCE: list[tuple[str, str, float]] = [
    ("pelvis", "root", 2.0),
    ("hip_r", "r_upleg", 3.2),
    ("knee_r", "r_lowleg", 4.5),
    ("ankle_r", "r_foot", 4.0),
    ("toe_r", "r_ball", 3.2),
    ("hip_l", "l_upleg", 3.2),
    ("knee_l", "l_lowleg", 4.5),
    ("ankle_l", "l_foot", 4.0),
    ("toe_l", "l_ball", 3.2),
    ("lumbar", "c_spine1", 1.5),
    ("chest", "c_spine3", 1.8),
    ("shoulder_r", "r_uparm", 2.2),
    ("elbow_r", "r_lowarm", 2.4),
    ("wrist_r", "r_wrist", 2.5),
    ("shoulder_l", "l_uparm", 2.2),
    ("elbow_l", "l_lowarm", 2.4),
    ("wrist_l", "l_wrist", 2.5),
]

# Limb segment pairs used in Stage 1 proportion matching
LIMB_SEGMENTS: list[tuple[str, str, str, str]] = [
    ("hip_r", "knee_r", "r_upleg", "r_lowleg"),
    ("knee_r", "ankle_r", "r_lowleg", "r_foot"),
    ("ankle_r", "toe_r", "r_foot", "r_ball"),
    ("hip_l", "knee_l", "l_upleg", "l_lowleg"),
    ("knee_l", "ankle_l", "l_lowleg", "l_foot"),
    ("ankle_l", "toe_l", "l_foot", "l_ball"),
    ("shoulder_r", "elbow_r", "r_uparm", "r_lowarm"),
    ("elbow_r", "wrist_r", "r_lowarm", "r_wrist"),
    ("shoulder_l", "elbow_l", "l_uparm", "l_lowarm"),
    ("elbow_l", "wrist_l", "l_lowarm", "l_wrist"),
    ("hip_l", "hip_r", "l_upleg", "r_upleg"),
    ("shoulder_l", "shoulder_r", "l_uparm", "r_uparm"),
    ("pelvis", "chest", "root", "c_spine3"),
]

# Active body pose parameter indices (excluding locked *_flexible params and finger params)
POSE_PARAM_INDICES = (
    list(range(0, 6))
    + [7, 9, 11, 13, 15, 17]
    + list(range(24, 68))
)
# Subtle body-scale parameter indices (139..153: spine, neck, shoulder, arms, hip, legs, ankle, foot)
SCALE_PARAM_INDICES = list(range(139, 154))


def state8_to_mat4_np(arr8: np.ndarray, pos_scale: float = 0.01) -> np.ndarray:
    """Convert (J, 8) [tx, ty, tz, qx, qy, qz, qw, s] -> (J, 4, 4) meters."""
    J = arr8.shape[0]
    mats = np.zeros((J, 4, 4), dtype=np.float64)
    mats[:, 3, 3] = 1.0
    for j in range(J):
        q = arr8[j, 3:7]
        R = Rotation.from_quat(q).as_matrix()
        mats[j, :3, :3] = R * float(arr8[j, 7])
        mats[j, :3, 3] = arr8[j, :3] * pos_scale
    return mats


def mat4_to_local8_np(M_world: np.ndarray, parents: list[int]) -> np.ndarray:
    """Compute (J, 8) parent-relative [px, py, pz, qx, qy, qz, qw, scale] from world 4x4 matrices."""
    J = len(parents)
    out = np.zeros((J, 8), dtype=np.float32)
    for j in range(J):
        p = parents[j]
        if p < 0:
            T = M_world[j]
        else:
            T = np.linalg.inv(M_world[p]) @ M_world[j]
        pos = T[:3, 3]
        col_norms = np.linalg.norm(T[:3, :3], axis=0)
        s = float(np.mean(col_norms))
        s = s if s > 1e-6 else 1.0
        R = T[:3, :3] / s
        q = Rotation.from_matrix(R).as_quat()  # [x, y, z, w]
        out[j, :3] = pos
        out[j, 3:7] = q
        out[j, 7] = s
    return out


def verify_lbs(
    model: MHR,
    identity: torch.Tensor,
    base_scale_params: torch.Tensor,
    pose_params: torch.Tensor,
    top4_idx: np.ndarray,
    top4_w: np.ndarray,
    M_inv_bind: np.ndarray,
) -> float:
    ct = model.character_torch
    f0 = torch.zeros(1, 72)
    full_p = base_scale_params.clone()
    full_p[0, POSE_PARAM_INDICES] = pose_params[0, POSE_PARAM_INDICES]
    with torch.no_grad():
        verts, skel_state = model(identity, full_p, f0)
        v_shaped = ct.blend_shape.forward(torch.cat([identity, f0], dim=-1))

    v_rest = v_shaped[0].numpy() * 0.01
    v_gt = verts[0].numpy() * 0.01
    M_world = state8_to_mat4_np(skel_state[0].numpy())
    M_skin = M_world @ M_inv_bind
    v_h = np.concatenate([v_rest, np.ones((len(v_rest), 1))], axis=1)
    v_rec = sum(
        top4_w[:, k : k + 1] * np.einsum("vij,vj->vi", M_skin[top4_idx[:, k]], v_h)[:, :3]
        for k in range(4)
    )
    return float(np.linalg.norm(v_rec - v_gt, axis=1).max() * 1000.0)


def fit_subject_proportions(
    model: MHR,
    name_to_idx: dict[str, int],
    target_frame0: dict[str, list[float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage 1: Optimize identity_coeffs + limb scale params so MHR matches OpenSim subject proportions."""
    identity = torch.zeros(1, 45, requires_grad=True)
    pose_p = torch.zeros(1, 204, requires_grad=True)
    scale_p = torch.zeros(len(SCALE_PARAM_INDICES), requires_grad=True)
    f0 = torch.zeros(1, 72)

    pose_mask = torch.zeros(204)
    pose_mask[POSE_PARAM_INDICES] = 1.0

    # Precompute target segment lengths
    seg_targets = []
    seg_mhr_pairs = []
    for oa, ob, ma, mb in LIMB_SEGMENTS:
        pa = np.array(target_frame0[oa], dtype=np.float32)
        pb = np.array(target_frame0[ob], dtype=np.float32)
        seg_targets.append(float(np.linalg.norm(pa - pb)))
        seg_mhr_pairs.append((name_to_idx[ma], name_to_idx[mb]))
    seg_targets_t = torch.tensor(seg_targets, dtype=torch.float32)

    mhr_jidx = torch.tensor([name_to_idx[m] for _, m, _ in JOINT_CORRESPONDENCE], dtype=torch.long)
    osim_pts0 = torch.tensor([target_frame0[o] for o, _, _ in JOINT_CORRESPONDENCE], dtype=torch.float32).unsqueeze(0)
    j_weights = torch.tensor([w for _, _, w in JOINT_CORRESPONDENCE], dtype=torch.float32).view(1, -1, 1)

    opt = torch.optim.Adam([identity, scale_p, pose_p], lr=0.05)
    for step in range(180):
        opt.zero_grad()
        full_p = pose_p * pose_mask
        full_p[:, SCALE_PARAM_INDICES] = scale_p.unsqueeze(0)
        _, skel_state = model(identity, full_p, f0)
        j_m = skel_state[:, :, :3] * 0.01

        # Pose fit
        pred_j = j_m[:, mhr_jidx, :]
        loss_pos = (j_weights * (pred_j - osim_pts0) ** 2).mean()

        # Exact segment length match
        pred_lens = torch.stack(
            [torch.linalg.norm(j_m[0, ia] - j_m[0, ib]) for ia, ib in seg_mhr_pairs]
        )
        loss_len = ((pred_lens - seg_targets_t) ** 2).mean()

        reg = 0.004 * (identity ** 2).mean() + 0.005 * (scale_p ** 2).mean() + 0.0005 * (pose_p[:, 6:] ** 2).mean()
        loss = loss_pos + 12.0 * loss_len + reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        base_scale = torch.zeros(1, 204)
        base_scale[0, SCALE_PARAM_INDICES] = scale_p.detach()
        id_final = identity.detach()
        _, st0 = model(id_final, base_scale, f0)
        j0 = (st0[0, :, :3] * 0.01).numpy()
        pred_lens_np = [float(np.linalg.norm(j0[ia] - j0[ib])) for ia, ib in seg_mhr_pairs]
        mean_len_err_mm = float(np.mean(np.abs(np.array(pred_lens_np) - np.array(seg_targets))) * 1000.0)
        print(f"  Stage 1 subject calibration: mean limb-length diff = {mean_len_err_mm:.1f} mm")

    return id_final, base_scale


def quat_rot_vec(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors v by quaternions q [qx, qy, qz, qw]."""
    q = torch.nn.functional.normalize(q, dim=-1)
    xyz = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def fit_sequence_to_targets(
    model: MHR,
    name_to_idx: dict[str, int],
    identity: torch.Tensor,
    base_scale: torch.Tensor,
    target_frames: list[dict[str, list[float]]],
    is_walking: bool,
    is_airborne: bool = False,
    is_pushup: bool = False,
    steps: int = 450,
    fps: float = 30.0,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Stage 2: Batched differentiable PyTorch IK optimization over all T frames."""
    T = len(target_frames)
    f0 = torch.zeros(T, 72)
    ct = model.character_torch
    limits = ct.parameter_limits

    mhr_jidx = torch.tensor([name_to_idx[m] for _, m, _ in JOINT_CORRESPONDENCE], dtype=torch.long)
    osim_pts = torch.tensor(
        [[fr[o] for o, _, _ in JOINT_CORRESPONDENCE] for fr in target_frames],
        dtype=torch.float32,
    )
    j_weights = torch.tensor([w for _, _, w in JOINT_CORRESPONDENCE], dtype=torch.float32).view(1, -1, 1)

    # Active optimizable pose mask (excluding locked flexible params & fingers)
    pose_mask = torch.zeros(1, 204)
    pose_mask[0, POSE_PARAM_INDICES] = 1.0

    # Constrain unobservable axial twist, subtalar inversion/eversion, & secondary skin-writhing params strongly
    twist_writhe_indices = (
        [7, 13]
        + list(range(24, 34))
        + [37, 38, 39, 40, 41, 42, 43, 47, 48, 49, 50, 54, 56, 57, 59, 63, 65, 66]
    )
    reg_weights = torch.ones(1, 204) * 0.00001
    reg_weights[0, :6] = 0.0
    for idx in twist_writhe_indices:
        reg_weights[0, idx] = 0.008
    twist_idx_t = torch.tensor(twist_writhe_indices, dtype=torch.long)

    # Calibrate MHR local forward axes in neutral pose once if OpenSim target forward vectors exist
    orient_pairs = [
        ("pelvis_fwd", "root", 0.025),
        ("torso_fwd", "c_spine3", 0.025),
        ("femur_r_fwd", "r_upleg", 0.015),
        ("femur_l_fwd", "l_upleg", 0.015),
        ("foot_r_fwd", "r_foot", 0.025),
        ("foot_l_fwd", "l_foot", 0.025),
    ]
    has_orient = all(ok in target_frames[0] for ok, _, _ in orient_pairs)
    with torch.no_grad():
        _, st_init = model(identity, base_scale.expand(T, -1), f0)
        root_init_m = (st_init[0, name_to_idx["root"], :3] * 0.01).numpy()
        if has_orient:
            orient_mhr_jidx = torch.tensor([name_to_idx[mj] for _, mj, _ in orient_pairs], dtype=torch.long)
            world_fwd = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32).view(1, 3).expand(len(orient_pairs), 3)
            q_rest = st_init[0, orient_mhr_jidx, 3:7]
            q_rest_inv = torch.cat([-q_rest[:, :3], q_rest[:, 3:4]], dim=-1)
            local_fwd_axes = quat_rot_vec(q_rest_inv, world_fwd).unsqueeze(0).expand(T, -1, -1)
            target_fwd_vecs = torch.tensor(
                [[fr[ok] for ok, _, _ in orient_pairs] for fr in target_frames],
                dtype=torch.float32,
            )
            orient_w = torch.tensor([w for _, _, w in orient_pairs], dtype=torch.float32).view(1, -1)

    # Initialize root translation cleanly near pelvis target (MHR root_tx/ty/tz: 1.0 unit = 0.1 m)
    pose_var = torch.zeros(T, 204, requires_grad=True)
    with torch.no_grad():
        pelv_targets = np.array([fr["pelvis"] for fr in target_frames], dtype=np.float32)
        pose_var[:, 0:3] = torch.from_numpy((pelv_targets - root_init_m[None, :]) * 10.0)
        if not is_pushup:
            # Seed slight 0.15 rad knee/hip hint so upright legs never get stuck at 0-deg saddle point
            pose_var[:, 53] = 0.15
            pose_var[:, 62] = 0.15
            pose_var[:, 52] = -0.08
            pose_var[:, 61] = -0.08

    # Stage 2a: brief global root orientation warm-start (crucial for prone pushups & deep hinges)
    if has_orient:
        root_mask = torch.zeros(1, 204)
        root_mask[0, :6] = 1.0
        opt_root = torch.optim.Adam([pose_var], lr=0.12)
        for _ in range(70):
            opt_root.zero_grad()
            full_p = base_scale.expand(T, -1) + pose_var * root_mask
            _, skel_state = model(identity, full_p, f0)
            j_m = skel_state[:, :, :3] * 0.01
            pred_j = j_m[:, mhr_jidx, :]
            loss_p = (j_weights * (pred_j - osim_pts) ** 2).mean()
            pred_fwd = quat_rot_vec(skel_state[:, orient_mhr_jidx, 3:7], local_fwd_axes)
            loss_o = (orient_w * (1.0 - (pred_fwd * target_fwd_vecs).sum(dim=-1))).mean()
            (loss_p + 2.0 * loss_o).backward()
            opt_root.step()
            with torch.no_grad():
                pose_var[:, 6:] = 0.0 if is_pushup else pose_var[:, 6:]

    opt = torch.optim.Adam([pose_var], lr=0.10)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)

    r_foot_i = name_to_idx["r_foot"]
    l_foot_i = name_to_idx["l_foot"]
    r_ball_i = name_to_idx["r_ball"]
    l_ball_i = name_to_idx["l_ball"]
    r_wrist_i = name_to_idx["r_wrist"]
    l_wrist_i = name_to_idx["l_wrist"]
    target_r_ankle = osim_pts[:, 3, :]
    target_l_ankle = osim_pts[:, 7, :]
    target_r_toe = osim_pts[:, 4, :]
    target_l_toe = osim_pts[:, 8, :]
    target_r_wrist = osim_pts[:, 13, :]
    target_l_wrist = osim_pts[:, 16, :]

    lim_mask = limits.minmax_parameter_index < 204
    lim_idx = limits.minmax_parameter_index[lim_mask].long()
    lim_mn = limits.minmax_min[lim_mask]
    lim_mx = limits.minmax_max[lim_mask]
    lim_w = limits.minmax_weight[lim_mask]

    t_start = time.time()
    for step in range(steps):
        opt.zero_grad()
        full_p = base_scale.expand(T, -1) + pose_var * pose_mask
        _, skel_state = model(identity, full_p, f0)
        j_m = skel_state[:, :, :3] * 0.01

        pred_j = j_m[:, mhr_jidx, :]
        loss_pos = (j_weights * (pred_j - osim_pts) ** 2).mean()

        # Soft physiological parameter limits (prevents knee hyperextension!)
        vals = full_p[:, lim_idx]
        lim_err = torch.relu(lim_mn - vals) + torch.relu(vals - lim_mx)
        loss_lim = 0.015 * (lim_w * (lim_err ** 2)).mean()

        # Temporal smoothness scaled appropriately to meter^2 loss
        vel = pose_var[1:, 3:] - pose_var[:-1, 3:]
        acc = vel[1:] - vel[:-1]
        sm_scale = 0.45 if T <= 36 else 1.0
        loss_smooth = sm_scale * (0.0008 * (vel ** 2).mean() + 0.0020 * (acc ** 2).mean())

        # Extra strong smoothness on axial twist & subtalar parameters to prevent skin/limb writhing & ankle snaps
        t_vel = pose_var[1:, twist_idx_t] - pose_var[:-1, twist_idx_t]
        t_acc = t_vel[1:] - t_vel[:-1]
        loss_twist = 0.012 * (t_vel ** 2).mean() + 0.024 * (t_acc ** 2).mean()

        loss_reg = (reg_weights * (pose_var ** 2)).mean()

        loss = loss_pos + loss_lim + loss_smooth + loss_twist + loss_reg
        if has_orient:
            pred_fwd = quat_rot_vec(skel_state[:, orient_mhr_jidx, 3:7], local_fwd_axes)
            cos_align = (pred_fwd * target_fwd_vecs).sum(dim=-1)
            loss_orient = (orient_w * (1.0 - cos_align)).mean()
            loss = loss + loss_orient

        if not is_walking and not is_airborne:
            loss_foot = (
                ((j_m[:, r_foot_i, :] - target_r_ankle) ** 2).mean()
                + ((j_m[:, l_foot_i, :] - target_l_ankle) ** 2).mean()
                + ((j_m[:, r_ball_i, :] - target_r_toe) ** 2).mean()
                + ((j_m[:, l_ball_i, :] - target_l_toe) ** 2).mean()
            )
            if is_pushup:
                loss_hand = (
                    ((j_m[:, r_wrist_i, :] - target_r_wrist) ** 2).mean()
                    + ((j_m[:, l_wrist_i, :] - target_l_wrist) ** 2).mean()
                )
                loss = loss + 1.5 * loss_foot + 2.0 * loss_hand
            else:
                loss = loss + 1.5 * loss_foot

        loss.backward()
        opt.step()
        scheduler.step()
        with torch.no_grad():
            # Hard physiological knee/twist clamps prevent 180-deg thigh flips & backward knee hyperextension
            pose_var[:, 53].clamp_(0.0, 2.75)
            pose_var[:, 62].clamp_(0.0, 2.75)
            pose_var[:, 50].clamp_(-1.40, 0.80)
            pose_var[:, 59].clamp_(-1.40, 0.80)
            pose_var[:, 54].clamp_(-0.35, 0.35)
            pose_var[:, 63].clamp_(-0.35, 0.35)
            pose_var[:, 56].clamp_(-0.35, 0.35)
            pose_var[:, 65].clamp_(-0.35, 0.35)
            pose_var[:, 57].zero_()
            pose_var[:, 66].zero_()

    solve_sec = time.time() - t_start
    with torch.no_grad():
        # Symmetric periodic endpoint closure + periodic-padded 5.0 Hz low-pass filter (C2 continuous, 0.0 mm seam)
        p_np = pose_var.detach().numpy().copy()
        blend_len = min(8, max(4, T // 6))
        if T > 2 * blend_len + 2:
            p_mid = 0.5 * (p_np[0] + p_np[-1])
            for step in range(blend_len):
                w = 0.5 * (1.0 + math.cos(math.pi * step / blend_len))
                p_np[step] = (1.0 - w) * p_np[step] + w * p_mid
                p_np[T - 1 - step] = (1.0 - w) * p_np[T - 1 - step] + w * p_mid

        if T > 18:
            pad = min(14, T - 2)
            p_pad = np.concatenate([p_np[-pad - 1 : -1], p_np, p_np[1 : pad + 1]], axis=0)
            lp_hz = 6.5 if T <= 36 else 5.0
            b, a = butter(4, min(0.85, lp_hz / (0.5 * fps)), btype="low")
            for c in POSE_PARAM_INDICES:
                p_pad[:, c] = filtfilt(b, a, p_pad[:, c])
            p_np = p_pad[pad : pad + T]
        # Exact closure at seam T-1 == 0
        p_mid2 = 0.5 * (p_np[0] + p_np[-1])
        p_np[0] = p_mid2
        p_np[-1] = p_mid2
        p_np[:, 53] = np.clip(p_np[:, 53], 0.0, 2.75)
        p_np[:, 62] = np.clip(p_np[:, 62], 0.0, 2.75)

        full_p = base_scale.expand(T, -1) + torch.from_numpy(p_np) * pose_mask
        verts, skel_state = model(identity, full_p, f0)
        j_m = (skel_state[:, :, :3] * 0.01).numpy()
        err = np.linalg.norm(j_m[:, mhr_jidx.numpy(), :] - osim_pts.numpy(), axis=2)
        mpjpe_mm = float(err.mean() * 1000.0)

    return verts.detach(), skel_state.detach(), mpjpe_mm, solve_sec


def compute_angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior flexion angle at joint b formed by segments (a-b) and (c-b), returns 180 - interior."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return round(180.0 - math.degrees(math.acos(cos_t)), 1)


def measure_frame_angles(j_m: np.ndarray, idx: dict[str, int]) -> dict[str, float]:
    """Measure sagittal/physiological angles directly from MHR solved 3D joint positions."""
    p_pelvis = j_m[idx["root"]]
    p_chest = j_m[idx["c_spine3"]]
    trunk_v = p_chest - p_pelvis

    def hip_flex(hip_k: str, knee_k: str) -> float:
        thigh = j_m[idx[knee_k]] - j_m[idx[hip_k]]
        # Angle between downward thigh and -trunk vector, or forward sagittal pitch
        cos_t = float(np.clip(np.dot(thigh, -trunk_v) / (np.linalg.norm(thigh) * np.linalg.norm(trunk_v) + 1e-8), -1.0, 1.0))
        return round(math.degrees(math.acos(cos_t)), 1)

    def ankle_dorsi(knee_k: str, ankle_k: str, ball_k: str) -> float:
        shank = j_m[idx[knee_k]] - j_m[idx[ankle_k]]
        foot = j_m[idx[ball_k]] - j_m[idx[ankle_k]]
        cos_t = float(np.clip(np.dot(shank, foot) / (np.linalg.norm(shank) * np.linalg.norm(foot) + 1e-8), -1.0, 1.0))
        # neutral standing angle between shank and ankle->ball vector in MHR is ~106 deg; dorsiflexion decreases it
        return round(106.0 - math.degrees(math.acos(cos_t)), 1)

    # Trunk forward lean angle from vertical +Y
    trunk_n = trunk_v / (np.linalg.norm(trunk_v) + 1e-8)
    lumbar_flex = round(-math.degrees(math.atan2(trunk_n[2], trunk_n[1])), 1)

    return {
        "hipFlexR": hip_flex("r_upleg", "r_lowleg"),
        "hipFlexL": hip_flex("l_upleg", "l_lowleg"),
        "kneeFlexR": compute_angle_between(j_m[idx["r_upleg"]], j_m[idx["r_lowleg"]], j_m[idx["r_foot"]]),
        "kneeFlexL": compute_angle_between(j_m[idx["l_upleg"]], j_m[idx["l_lowleg"]], j_m[idx["l_foot"]]),
        "ankleDorsiR": ankle_dorsi("r_lowleg", "r_foot", "r_ball"),
        "ankleDorsiL": ankle_dorsi("l_lowleg", "l_foot", "l_ball"),
        "lumbarExt": lumbar_flex,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake Meta MHR v1.2 motion library")
    parser.add_argument("--only", type=str, default="", help="Comma-separated clip IDs to re-solve and splice into existing MHR assets")
    args = parser.parse_args()
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()}

    t0 = time.time()
    PUBLIC_MODELS.mkdir(parents=True, exist_ok=True)
    targets_bundle = json.loads((OSIM_DIR / "target_joints.json").read_text(encoding="utf-8"))

    model = MHR.from_files(MHR_ASSETS_DIR, device="cpu", lod=4, wants_pose_correctives=False)
    ct = model.character_torch
    skel = ct.skeleton
    lbs = ct.linear_blend_skinning

    joint_names = list(skel.joint_names)
    joint_parents = [int(p) for p in (skel.joint_parents.tolist() if torch.is_tensor(skel.joint_parents) else skel.joint_parents)]
    name_to_idx = {n: i for i, n in enumerate(joint_names)}
    J = len(joint_names)

    # Top-4 normalized skinning weights for WebGL / Three.js SkinnedMesh
    idx_raw = lbs.skin_indices.numpy()
    w_raw = lbs.skin_weights.numpy()
    order = np.argsort(-w_raw, axis=1)[:, :4]
    rows = np.arange(len(w_raw))[:, None]
    top4_idx = idx_raw[rows, order].astype(np.uint16)
    top4_w = w_raw[rows, order].astype(np.float32)
    top4_w = top4_w / np.maximum(top4_w.sum(axis=1, keepdims=True), 1e-8)

    M_inv_bind = state8_to_mat4_np(lbs.inverse_bind_pose.numpy())

    # Stage 1: fit proportions once on standing frame 0 of opensim_squat
    identity, base_scale = fit_subject_proportions(
        model, name_to_idx, targets_bundle["clips"][0]["frames"][0]
    )

    # Verify exact LBS numerical equivalence before exporting!
    lbs_err_mm = verify_lbs(model, identity, base_scale, torch.zeros(1, 204), top4_idx, top4_w, M_inv_bind)
    print(f"  LBS self-test max vertex error (top-4): {lbs_err_mm:.4f} mm")
    if lbs_err_mm > 3.0:
        raise RuntimeError(f"MHR LBS verification failed: {lbs_err_mm:.3f} mm > 3.0 mm")

    # Compute shaped rest mesh & clean normals (meters)
    with torch.no_grad():
        v_shaped = ct.blend_shape.forward(torch.cat([identity, torch.zeros(1, 72)], dim=-1))
    v_rest = (v_shaped[0].numpy() * 0.01).astype(np.float32)
    faces = ct.mesh.faces.numpy().astype(np.uint32).reshape(-1)
    tm = trimesh.Trimesh(vertices=v_rest, faces=faces.reshape(-1, 3), process=False)
    normals = np.asarray(tm.vertex_normals, dtype=np.float32)

    # Pack inverseBindMatrices as Float32 column-major (J, 16) for Three.js Matrix4.fromArray
    ibm_col_major = np.ascontiguousarray(M_inv_bind.transpose(0, 2, 1), dtype=np.float32).reshape(-1)

    # Pack mhr-mesh.bin
    mesh_chunks = [
        ("positions", np.ascontiguousarray(v_rest.reshape(-1), dtype=np.float32)),
        ("normals", np.ascontiguousarray(normals.reshape(-1), dtype=np.float32)),
        ("indices", np.ascontiguousarray(faces, dtype=np.uint32)),
        ("skinIndices", np.ascontiguousarray(top4_idx.reshape(-1), dtype=np.uint16)),
        ("skinWeights", np.ascontiguousarray(top4_w.reshape(-1), dtype=np.float32)),
        ("inverseBindMatrices", ibm_col_major),
    ]
    mesh_bin_parts = []
    offsets_meta = {}
    cursor = 0
    for key, arr in mesh_chunks:
        raw = arr.tobytes()
        # align to 4 bytes
        pad = (4 - (len(raw) % 4)) % 4
        offsets_meta[key] = {"offset": cursor, "length": int(arr.size)}
        mesh_bin_parts.append(raw + b"\x00" * pad)
        cursor += len(raw) + pad

    (PUBLIC_MODELS / "mhr-mesh.bin").write_bytes(b"".join(mesh_bin_parts))

    # Build clean bone visual pairs (skip twist_proc / facial / null helper joints so visual skeleton is crisp anatomical tree)
    skip_substrings = ("twist", "teeth", "jaw", "eye", "lid", "brow", "cheek", "lip", "nose", "chin", "ear", "null", "body_world")
    body_bone_pairs: list[list[int]] = []
    for ji, p in enumerate(joint_parents):
        if p <= 0:
            continue
        jn = joint_names[ji]
        pn = joint_names[p]
        if any(s in jn for s in skip_substrings) or any(s in pn for s in skip_substrings):
            continue
        body_bone_pairs.append([p, ji])

    key_joint_indices = {
        k: name_to_idx[k]
        for k in (
            "root",
            "r_upleg",
            "r_lowleg",
            "r_foot",
            "r_ball",
            "l_upleg",
            "l_lowleg",
            "l_foot",
            "l_ball",
            "c_spine0",
            "c_spine1",
            "c_spine2",
            "c_spine3",
            "c_neck",
            "c_head",
            "r_uparm",
            "r_lowarm",
            "r_wrist",
            "l_uparm",
            "l_lowarm",
            "l_wrist",
        )
    }

    mesh_manifest = {
        "schemaVersion": 1,
        "lod": 4,
        "vertexCount": int(len(v_rest)),
        "faceCount": int(len(faces) // 3),
        "jointCount": J,
        "jointNames": joint_names,
        "jointParents": joint_parents,
        "bodyBonePairs": body_bone_pairs,
        "keyJointIndices": key_joint_indices,
        "offsets": offsets_meta,
    }
    (PUBLIC_MODELS / "mhr-mesh.json").write_text(json.dumps(mesh_manifest), encoding="utf-8")

    # Stage 2: fit all clips (or splice --only subset into existing cache)
    existing_clips: dict[str, tuple[dict, bytes]] = {}
    if only_ids and (PUBLIC_MODELS / "mhr-motions.json").exists() and (PUBLIC_MODELS / "mhr-motions.bin").exists():
        old_meta = json.loads((PUBLIC_MODELS / "mhr-motions.json").read_text(encoding="utf-8"))
        old_bin = (PUBLIC_MODELS / "mhr-motions.bin").read_bytes()
        for oc in old_meta.get("clips", []):
            nbytes = int(oc["frameCount"]) * int(oc["jointCount"]) * 8 * 4
            off = int(oc["byteOffset"])
            existing_clips[oc["id"]] = (oc, old_bin[off : off + nbytes])

    motion_clips_meta = []
    motion_bin_parts = []
    byte_cursor = 0

    head_i = name_to_idx["c_head"]
    head_vert_mask = top4_idx[:, 0] == head_i
    with torch.no_grad():
        v_shaped_scaled, _ = model(identity, base_scale, torch.zeros(1, 72))
        v_ss_m = v_shaped_scaled[0].numpy() * 0.01
    neutral_stature_m = round(float(v_ss_m[:, 1].max() - v_ss_m[:, 1].min()), 3)

    for tclip in targets_bundle["clips"]:
        if only_ids and tclip["id"] not in only_ids and tclip["id"] in existing_clips:
            old_c, raw_bytes = existing_clips[tclip["id"]]
            reused = dict(old_c)
            reused["byteOffset"] = byte_cursor
            motion_clips_meta.append(reused)
            motion_bin_parts.append(raw_bytes)
            byte_cursor += len(raw_bytes)
            continue
        is_walk = bool(tclip.get("isWalking", False))
        is_airborne = bool(tclip.get("isAirborne", False))
        is_pushup = bool(tclip.get("isPushup", False))
        ex_type = tclip.get("exerciseType", "")
        verts_seq, st_seq, mpjpe_mm, solve_sec = fit_sequence_to_targets(
            model,
            name_to_idx,
            identity,
            base_scale,
            tclip["frames"],
            is_walk,
            is_airborne=is_airborne,
            is_pushup=is_pushup,
            steps=480 if is_pushup else 450,
            fps=float(tclip["fps"]),
        )
        T = len(tclip["frames"])
        verts_m = verts_seq.numpy() * 0.01  # (T, V, 3)

        # Eliminate vertical camera jitter on stance clips by anchoring floor min-Y at 0.0,
        # while keeping walking and airborne jumps on a constant ground plane.
        frame_min_y = verts_m[:, :, 1].min(axis=1)
        frame_head_y = verts_m[:, head_vert_mask, 1].max(axis=1)
        if is_walk or is_airborne:
            per_frame_dy = np.full(T, -float(frame_min_y.min()), dtype=np.float64)
        else:
            per_frame_dy = -frame_min_y
            if T > 15:
                pad_y = min(12, T - 2)
                dy_pad = np.concatenate([per_frame_dy[-pad_y - 1 : -1], per_frame_dy, per_frame_dy[1 : pad_y + 1]])
                b, a = butter(3, min(0.8, 5.0 / (0.5 * tclip["fps"])), btype="low")
                per_frame_dy = filtfilt(b, a, dy_pad)[pad_y : pad_y + T]
            dy_mid = 0.5 * (per_frame_dy[0] + per_frame_dy[-1])
            per_frame_dy[0] = dy_mid
            per_frame_dy[-1] = dy_mid
        stature_m = neutral_stature_m if is_pushup else round(float((frame_head_y - frame_min_y).max()), 3)

        r_foot_i = name_to_idx["r_foot"]
        l_foot_i = name_to_idx["l_foot"]
        r_wrist_i = name_to_idx["r_wrist"]
        l_wrist_i = name_to_idx["l_wrist"]
        r_xz, l_xz, r_y, l_y = [], [], [], []
        rw_xz, lw_xz = [], []
        angles_list = []
        packed_frames = np.zeros((T, J, 8), dtype=np.float32)

        for f in range(T):
            st_f = st_seq[f].numpy().copy()
            st_f[:, 1] += per_frame_dy[f] * 100.0  # apply shift in cm before converting to m
            M_world = state8_to_mat4_np(st_f)
            packed_frames[f] = mat4_to_local8_np(M_world, joint_parents)

            j_m = M_world[:, :3, 3]
            r_xz.append(j_m[r_foot_i, [0, 2]])
            l_xz.append(j_m[l_foot_i, [0, 2]])
            r_y.append(j_m[r_foot_i, 1])
            l_y.append(j_m[l_foot_i, 1])
            rw_xz.append(j_m[r_wrist_i, [0, 2]])
            lw_xz.append(j_m[l_wrist_i, [0, 2]])
            angles_list.append(measure_frame_angles(j_m, name_to_idx))

        # Enforce strict quaternion sign continuity across all 127 joints (zero hemisphere flips)
        for j in range(J):
            for f in range(1, T):
                if float(np.dot(packed_frames[f - 1, j, 3:7], packed_frames[f, j, 3:7])) < 0.0:
                    packed_frames[f, j, 3:7] = -packed_frames[f, j, 3:7]

        r_xz_arr = np.array(r_xz)
        l_xz_arr = np.array(l_xz)
        if is_walk or is_airborne or ex_type in ("lunge", "hurdle_step", "slr", "side_tap"):
            foot_slide_mm = 0.0
        elif is_pushup:
            rw_arr, lw_arr = np.array(rw_xz), np.array(lw_xz)
            foot_slide_mm = round(
                float(
                    max(
                        np.linalg.norm(rw_arr - rw_arr[0], axis=1).max(),
                        np.linalg.norm(lw_arr - lw_arr[0], axis=1).max(),
                    )
                    * 1000.0
                ),
                1,
            )
        else:
            foot_slide_mm = round(
                float(
                    max(
                        np.linalg.norm(r_xz_arr - r_xz_arr[0], axis=1).max(),
                        np.linalg.norm(l_xz_arr - l_xz_arr[0], axis=1).max(),
                    )
                    * 1000.0
                ),
                1,
            )
        foot_vert_mm = round(float(max(np.ptp(r_y), np.ptp(l_y)) * 1000.0), 1)

        raw_bytes = np.ascontiguousarray(packed_frames.reshape(-1), dtype=np.float32).tobytes()
        motion_bin_parts.append(raw_bytes)

        clip_meta = {
            "id": tclip["id"],
            "name": tclip["name"],
            "category": tclip.get("category", "下肢"),
            "exerciseType": ex_type or "squat",
            "isFaultVariant": bool(tclip.get("isFaultVariant", False)),
            "fps": tclip["fps"],
            "duration": tclip["duration"],
            "frameCount": T,
            "byteOffset": byte_cursor,
            "jointCount": J,
            "metrics": {
                "statureM": stature_m,
                "mpjpeMm": round(mpjpe_mm, 1),
                "footSlideMm": foot_slide_mm,
                "footVerticalMm": foot_vert_mm,
                "minKneeFlexDeg": round(min(a["kneeFlexR"] for a in angles_list), 1),
                "maxKneeFlexDeg": round(max(a["kneeFlexR"] for a in angles_list), 1),
                "maxHipFlexDeg": round(max(a["hipFlexR"] for a in angles_list), 1),
                "jointCount": J,
                "paramCount": 204,
                "vertexCount": int(len(v_rest)),
                "faceCount": int(len(faces) // 3),
                "solveTimeSec": round(solve_sec, 2),
            },
            "angles": angles_list,
        }
        if tclip.get("parentClipId"):
            clip_meta["parentClipId"] = tclip["parentClipId"]
        if tclip.get("faultVariants"):
            clip_meta["faultVariants"] = tclip["faultVariants"]
        motion_clips_meta.append(clip_meta)
        byte_cursor += len(raw_bytes)
        print(
            f"  [{tclip['id']}] T={T}, MPJPE={mpjpe_mm:.1f}mm, footSlide={foot_slide_mm}mm, "
            f"footVert={foot_vert_mm}mm, knee={clip_meta['metrics']['minKneeFlexDeg']}..{clip_meta['metrics']['maxKneeFlexDeg']}°, "
            f"solve={solve_sec:.2f}s"
        )

    (PUBLIC_MODELS / "mhr-motions.bin").write_bytes(b"".join(motion_bin_parts))
    motions_manifest = {
        "schemaVersion": 1,
        "engine": "Meta MHR v1.2 (PyTorch Batched IK)",
        "license": "Apache-2.0",
        "floatsPerJoint": 8,
        "clips": motion_clips_meta,
    }
    (PUBLIC_MODELS / "mhr-motions.json").write_text(json.dumps(motions_manifest, ensure_ascii=False), encoding="utf-8")
    print(
        f"Exported MHR mesh ({(PUBLIC_MODELS / 'mhr-mesh.bin').stat().st_size / 1024:.1f} KB) "
        f"& motions ({byte_cursor / 1024:.1f} KB) in {time.time() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
