#!/usr/bin/env python3
"""Route 1 Real-Time 3DGS Human Motion Control Server & PoC Benchmark (LHM++).

Runs on GPU server (e.g. GPU server card 1) inside `/root/osteofit_lhm/.venv`:
  - Reconstructs a real person from 1 photo or 4-8 multi-view frames in ~0.8-1.5s (~8 GB VRAM)
  - Caches the canonical 160K-point 3DGS + neural renderer features on GPU
  - Drives the cached avatar in real time from live SMPL-X joint angles + orbit camera
    via WebSocket (`/ws/render`) or HTTP (`/api/render_frame`)
  - Supports BOTH:
      * `neural`: LHM++ MLPPixelShuffle neural renderer (sharp face & cloth)
      * `gs`:     Pure 3DGS gsplat rasterization (ultra-low latency)
  - Supports real-gym background compositing (auto-inpainted from the input photo) or studio backgrounds
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import io
import json
import math
import os
import struct
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

torch._dynamo.config.disable = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def ensure_lhmpp_on_path(lhmpp_root: Path, prior_dir: Path) -> None:
    root_str = str(lhmpp_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    os.chdir(root_str)

    # Link LHMPP-Prior assets into LHM-plusplus/pretrained_models/<item>
    pm_dir = lhmpp_root / "pretrained_models"
    pm_dir.mkdir(parents=True, exist_ok=True)
    if prior_dir.is_dir():
        for entry in prior_dir.iterdir():
            if entry.name.startswith("."):
                continue
            dst = pm_dir / entry.name
            if dst.is_symlink() and not dst.exists():
                dst.unlink()
            if not dst.exists():
                dst.symlink_to(entry.resolve())


def build_opencv_orbit_c2w(
    azimuth_deg: float,
    elevation_deg: float,
    distance: float,
    target_xyz: tuple[float, float, float] = (0.0, -0.15, 0.0),
) -> torch.Tensor:
    """Build 4x4 OpenCV camera-to-world matrix (+X right, +Y down, +Z forward)
    orbiting around a Y-up (+X left, +Y up, +Z front) SMPL-X character.

    azimuth_deg = 0   -> straight-on front view (+Z)
    azimuth_deg = +90 -> character's left side (+X)
    azimuth_deg = -90 -> character's right side (-X)
    azimuth_deg = 180 -> back view (-Z)
    """
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(np.clip(elevation_deg, -70.0, 70.0)))
    dist = max(0.8, float(distance))

    tx, ty, tz = target_xyz
    eye = np.array(
        [
            tx + dist * math.cos(el) * math.sin(az),
            ty + dist * math.sin(el),
            tz + dist * math.cos(el) * math.cos(az),
        ],
        dtype=np.float32,
    )
    target = np.array([tx, ty, tz], dtype=np.float32)

    cam_z = target - eye
    cam_z /= max(1e-6, float(np.linalg.norm(cam_z)))

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    cam_x = np.cross(cam_z, world_up)
    if float(np.linalg.norm(cam_x)) < 1e-5:
        cam_x = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        cam_x /= float(np.linalg.norm(cam_x))

    # OpenCV +Y is down: cross(cam_z, cam_x) points downward when cam_z=(0,0,-1), cam_x=(1,0,0)
    cam_y = np.cross(cam_z, cam_x)
    cam_y /= max(1e-6, float(np.linalg.norm(cam_y)))

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = cam_x
    c2w[:3, 1] = cam_y
    c2w[:3, 2] = cam_z
    c2w[:3, 3] = eye
    return torch.from_numpy(c2w)


def build_intrinsics(width: int, height: int, fov_y_deg: float = 38.0) -> tuple[torch.Tensor, float]:
    fy = 0.5 * float(height) / math.tan(math.radians(fov_y_deg) * 0.5)
    fx = fy
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    intr = torch.eye(4, dtype=torch.float32)
    intr[0, 0] = fx
    intr[1, 1] = fy
    intr[0, 2] = cx
    intr[1, 2] = cy
    return intr, fy


def inpaint_gym_background(rgb_u8: np.ndarray, alpha_f: np.ndarray) -> np.ndarray:
    """Create a clean background plate from the reference photo by inpainting out the foreground mask."""
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    fg_mask = (alpha_f > 0.15).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    dilated = cv2.dilate(fg_mask, kernel, iterations=1)
    # Downscale for clean fast Telea inpaint, then upscale & softly blend inpainted area
    h, w = bgr.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(dilated, (sw, sh), interpolation=cv2.INTER_NEAREST)
    inpainted_small = cv2.inpaint(small_bgr, small_mask, 14, cv2.INPAINT_TELEA)
    inpainted_small = cv2.GaussianBlur(inpainted_small, (9, 9), 0)
    inpainted = cv2.resize(inpainted_small, (w, h), interpolation=cv2.INTER_CUBIC)
    soft_mask = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (21, 21), 0)[..., None]
    out_bgr = (inpainted.astype(np.float32) * soft_mask + bgr.astype(np.float32) * (1.0 - soft_mask)).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def crop_cover_rgb(rgb_u8: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    src_ar = w / max(1.0, float(h))
    dst_ar = target_w / max(1.0, float(target_h))
    if src_ar > dst_ar:
        new_w = int(round(h * dst_ar))
        x0 = max(0, (w - new_w) // 2)
        cropped = rgb_u8[:, x0 : x0 + new_w]
    else:
        new_h = int(round(w / dst_ar))
        y0 = max(0, (h - new_h) // 2)
        cropped = rgb_u8[y0 : y0 + new_h, :]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)


@dataclass
class FastAvatarSkinCache:
    num_points: int
    lbs_weights_h: torch.Tensor        # [N, 55] fp16 on GPU
    null_mean_3d: torch.Tensor         # [N, 3] fp32 on GPU
    rot_in_null: torch.Tensor          # [N, 4] fp32 on GPU (quat(T_null_rot) * rot_neutral)
    joint_null_cpu: torch.Tensor       # [1, 55, 3] fp32 on CPU
    parents_cpu: torch.Tensor          # [55] int64 on CPU
    parents_list: list[int]
    opacities: torch.Tensor            # [N] fp32 on GPU
    scales: torch.Tensor               # [N, 3] fp32 on GPU
    rgb_c: torch.Tensor                # [N, 3] fp32 on GPU
    feats: torch.Tensor | None         # [N, C] fp32 on GPU
    rgb_feats: torch.Tensor | None     # [N, 3+C] fp32 on GPU (if neural_renderer_input == "rgb+feats")


@dataclass
class CachedAvatar:
    avatar_id: str
    num_views: int
    recon_sec: float
    gs_model_list: Any
    query_points: Any
    transform_mat_neutral_pose: torch.Tensor
    gs_hidden_features: Any
    image_latents: Any
    motion_emb: Any
    pos_emb: Any
    merged_betas: torch.Tensor
    gym_bg_rgb: np.ndarray | None
    neutral_center_y: float
    neutral_foot_y: float
    fast_cache: FastAvatarSkinCache | None = None


class LhmRealtimeEngine:
    def __init__(
        self,
        lhmpp_root: Path,
        model_name: str,
        model_path: Path,
        prior_dir: Path,
        avatars_dir: Path,
        device: str = "cuda:0",
    ) -> None:
        self.lhmpp_root = lhmpp_root
        self.model_name = model_name
        self.model_path = model_path
        self.prior_dir = prior_dir
        self.avatars_dir = avatars_dir
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        ensure_lhmpp_on_path(lhmpp_root, prior_dir)

        from accelerate import Accelerator
        from core.datasets.data_utils import SrcImagePipeline, src_center_crop_according_to_mask
        from core.utils.model_card import MODEL_CONFIG, model_supports_gs_render
        from scripts.inference.app_inference import build_app_model, parse_app_configs

        self._src_center_crop = src_center_crop_according_to_mask
        self.supports_gs = model_supports_gs_render(model_name)

        os.environ["APP_MODEL_NAME"] = model_name
        model_cards = {
            model_name: {
                "model_path": str(model_path.resolve()),
                "model_config": MODEL_CONFIG[model_name],
            }
        }
        _ = Accelerator()
        self.cfg, self.cfg_train = parse_app_configs(model_cards)
        print(f"[LHM++] Loading {model_name} from {model_path} onto {self.device} ...", flush=True)
        t0 = time.perf_counter()
        self.model = build_app_model(self.cfg)
        self.model.to(self.device)
        self.model.eval()
        self.load_sec = round(time.perf_counter() - t0, 2)
        print(f"[LHM++] Model loaded in {self.load_sec}s (supports_gs={self.supports_gs})", flush=True)

        self.dataset_pipeline = SrcImagePipeline(
            {"name": "PadRatioWithScale", "target_ratio": 5 / 3, "tgt_max_size_list": [840]}
        )

        # Optional PoseEstimator only if model is not SMPLX-FREE
        self.pose_estimator = None
        if self.cfg.get("use_smplx_shape_estimator", False):
            from engine.pose_estimation.pose_estimator import PoseEstimator

            self.pose_estimator = PoseEstimator(
                str((lhmpp_root / "pretrained_models" / "human_model_files").resolve()),
                device=str(self.device),
            )

        # Reusable zero buffers for face/hands
        self._z3 = torch.zeros(1, 1, 3, device=self.device, dtype=torch.float32)
        self._zhand = torch.zeros(1, 1, 15, 3, device=self.device, dtype=torch.float32)
        self._zexpr = torch.zeros(1, 1, 100, device=self.device, dtype=torch.float32)

        # Relaxed natural hand curl (slight finger flexion looks much more lifelike than stiff flat palms)
        self._lhand_relaxed = torch.zeros(1, 1, 15, 3, device=self.device, dtype=torch.float32)
        self._rhand_relaxed = torch.zeros(1, 1, 15, 3, device=self.device, dtype=torch.float32)
        for fi in range(12):  # index, middle, pinky, ring joints
            self._lhand_relaxed[0, 0, fi, 2] = -0.22
            self._rhand_relaxed[0, 0, fi, 2] = 0.22

        # Reusable CPU pose template [1, 55, 3] for <1ms CPU forward kinematics
        self._pose_cpu_template = torch.zeros(1, 55, 3, dtype=torch.float32)
        self._pose_cpu_template[0, 25:40] = self._lhand_relaxed[0, 0].cpu()
        self._pose_cpu_template[0, 40:55] = self._rhand_relaxed[0, 0].cpu()

        self._birefnet = None
        self._birefnet_tf = None
        self._rembg_session = None
        self.avatar_cache: dict[str, CachedAvatar] = {}
        self.active_avatar_id: str | None = None
        self._bg_resize_cache: dict[tuple[str, int, int], np.ndarray] = {}
        self._bg_gpu_cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def _get_birefnet(self):
        if self._birefnet is None:
            ckpt = self.lhmpp_root / "pretrained_models" / "BiRefNet-general-epoch_244.pth"
            if ckpt.exists():
                from torchvision import transforms
                from engine.BiRefNet.models.birefnet import BiRefNet
                from engine.BiRefNet.utils import check_state_dict

                net = BiRefNet(bb_pretrained=False)
                sd = check_state_dict(torch.load(str(ckpt), map_location="cpu"))
                net.load_state_dict(sd)
                net.to(self.device).eval()
                self._birefnet = net
                self._birefnet_tf = transforms.Compose(
                    [
                        transforms.Resize((1024, 1024)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]
                )
                print(f"[LHM++] Loaded local BiRefNet from {ckpt}", flush=True)
        return self._birefnet, self._birefnet_tf

    def _get_rembg_session(self):
        if self._rembg_session is None:
            from rembg import new_session

            self._rembg_session = new_session("u2net")
        return self._rembg_session

    def _segment_rgba(self, rgb_u8: np.ndarray) -> np.ndarray:
        net, tf = self._get_birefnet()
        if net is not None and tf is not None:
            pil = Image.fromarray(rgb_u8)
            inp = tf(pil).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                pred = net(inp)[-1].sigmoid()[0, 0].float().cpu().numpy()
            mask = cv2.resize(pred, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
            return np.clip(mask, 0.0, 1.0).astype(np.float32)

        from rembg import remove

        bgr = rgb_u8[:, :, ::-1]
        out_bgra = remove(bgr, session=self._get_rembg_session())
        return out_bgra[..., -1].astype(np.float32) / 255.0

    def list_preset_avatars(self) -> list[dict[str, Any]]:
        out = []
        if not self.avatars_dir.is_dir():
            return out
        for sub in sorted(self.avatars_dir.iterdir()):
            if not sub.is_dir():
                continue
            imgs = sorted(
                p for p in sub.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            )
            if not imgs:
                continue
            out.append(
                {
                    "id": sub.name,
                    "numViews": len(imgs),
                    "cached": sub.name in self.avatar_cache,
                    "reconSec": self.avatar_cache[sub.name].recon_sec if sub.name in self.avatar_cache else None,
                }
            )
        return out

    def _build_synthetic_init_motion(self, tgt_w: int = 420, tgt_h: int = 700) -> dict[str, Any]:
        c2w = build_opencv_orbit_c2w(0.0, 4.0, 2.8, target_xyz=(0.0, -0.2, 0.0))
        intr, fy = build_intrinsics(tgt_w, tgt_h, fov_y_deg=38.0)
        zf = torch.float32
        betas = torch.zeros(1, 10, dtype=zf, device=self.device)
        smplx_params = {
            "betas": betas,
            "root_pose": torch.zeros(1, 1, 3, dtype=zf, device=self.device),
            "body_pose": torch.zeros(1, 1, 21, 3, dtype=zf, device=self.device),
            "jaw_pose": torch.zeros(1, 1, 3, dtype=zf, device=self.device),
            "leye_pose": torch.zeros(1, 1, 3, dtype=zf, device=self.device),
            "reye_pose": torch.zeros(1, 1, 3, dtype=zf, device=self.device),
            "lhand_pose": torch.zeros(1, 1, 15, 3, dtype=zf, device=self.device),
            "rhand_pose": torch.zeros(1, 1, 15, 3, dtype=zf, device=self.device),
            "trans": torch.zeros(1, 1, 3, dtype=zf, device=self.device),
            "expr": torch.zeros(1, 1, 100, dtype=zf, device=self.device),
            "focal": torch.tensor([[[fy, fy]]], dtype=zf, device=self.device),
            "princpt": torch.tensor([[[tgt_w * 0.5, tgt_h * 0.5]]], dtype=zf, device=self.device),
            "img_size_wh": torch.tensor([[[float(tgt_w), float(tgt_h)]]], dtype=zf, device=self.device),
        }
        return {
            "render_c2ws": c2w.unsqueeze(0).unsqueeze(0).to(self.device),
            "render_intrs": intr.unsqueeze(0).unsqueeze(0).to(self.device),
            "render_bg_colors": torch.ones(1, 1, 3, dtype=zf, device=self.device),
            "smplx_params": smplx_params,
        }

    @torch.inference_mode()
    def reconstruct_avatar(
        self,
        avatar_id: str,
        rgb_images: list[np.ndarray],
        force: bool = False,
    ) -> CachedAvatar:
        if not force and avatar_id in self.avatar_cache:
            self.active_avatar_id = avatar_id
            return self.avatar_cache[avatar_id]

        assert len(rgb_images) > 0, "At least one RGB image is required"
        t_start = time.perf_counter()

        cropped_list: list[np.ndarray] = []
        gym_bg_rgb: np.ndarray | None = None

        for idx, rgb in enumerate(rgb_images[:8]):
            alpha = self._segment_rgba(rgb)
            if idx == 0:
                gym_bg_rgb = inpaint_gym_background(rgb, alpha)
            crop_rgb, _, _, _, _ = self._src_center_crop(
                rgb,
                alpha,
                aspect_standard=5.0 / 3.0,
                enlarge_ratio=[1.0, 1.0],
                head_bbox=None,
            )
            cropped_list.append(crop_rgb.astype(np.float32) / 255.0)

        processed = self.dataset_pipeline(cropped_list)
        # Ensure float32 [N, 3, H, W] in [0, 1]
        tensors = []
        for p in processed:
            if isinstance(p, torch.Tensor):
                t = p.float()
                if t.ndim == 3 and t.shape[-1] == 3:
                    t = t.permute(2, 0, 1)
                if t.max() > 1.5:
                    t = t / 255.0
                tensors.append(t)
            else:
                arr = np.asarray(p, dtype=np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        ref_imgs_tensor = torch.stack(tensors, dim=0).to(self.device)  # [N, 3, H, W]

        init_motion = self._build_synthetic_init_motion()
        smplx_dev = init_motion["smplx_params"]
        if self.pose_estimator is not None:
            img0_u8 = (ref_imgs_tensor[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            sp = self.pose_estimator(img0_u8)
            smplx_dev["betas"] = torch.tensor(sp.beta, dtype=torch.float32, device=self.device).unsqueeze(0)

        use_pred_render = getattr(self.model, "use_pred_shape_for_render", False)
        ref_mask = torch.ones(1, ref_imgs_tensor.shape[0], dtype=torch.bool, device=self.device)

        torch.cuda.synchronize(self.device)
        t_infer = time.perf_counter()
        model_outputs = self.model.infer_single_view(
            ref_imgs_tensor.unsqueeze(0),
            None,
            None,
            render_c2ws=init_motion["render_c2ws"],
            render_intrs=init_motion["render_intrs"],
            render_bg_colors=init_motion["render_bg_colors"],
            smplx_params=smplx_dev,
            ref_imgs_bool=ref_mask,
            return_pred_shape=use_pred_render,
        )
        torch.cuda.synchronize(self.device)
        recon_model_sec = time.perf_counter() - t_infer

        pred_shape = None
        pos_emb = None
        if len(model_outputs) == 8:
            (
                gs_model_list,
                query_points,
                transform_mat_neutral_pose,
                gs_hidden_features,
                image_latents,
                motion_emb,
                pos_emb,
                pred_shape,
            ) = model_outputs
        elif len(model_outputs) == 7:
            (
                gs_model_list,
                query_points,
                transform_mat_neutral_pose,
                gs_hidden_features,
                image_latents,
                motion_emb,
                pos_emb,
            ) = model_outputs
        else:
            (
                gs_model_list,
                query_points,
                transform_mat_neutral_pose,
                gs_hidden_features,
                image_latents,
                motion_emb,
            ) = model_outputs

        if pred_shape is not None and use_pred_render:
            merged = type(self.model).smplx_params_with_pred_shape_betas(smplx_dev, pred_shape)
            merged_betas = merged["betas"]
        else:
            merged_betas = smplx_dev["betas"]

        # Measure exact neutral bounds from canonical neutral_coords so camera framing & floor contact are exact
        if isinstance(query_points, dict) and "neutral_coords" in query_points:
            xyz_neutral = query_points["neutral_coords"][0].detach().float()
        elif hasattr(gs_model_list[0], "xyz"):
            xyz_neutral = gs_model_list[0].xyz.detach().float()
        elif hasattr(gs_model_list[0], "offset_xyz"):
            xyz_neutral = gs_model_list[0].offset_xyz.detach().float()
        else:
            xyz_neutral = torch.tensor([[0.0, -1.1, 0.0], [0.0, 0.6, 0.0]])
        y_min = float(xyz_neutral[:, 1].quantile(0.01).item())
        y_max = float(xyz_neutral[:, 1].quantile(0.99).item())
        center_y = 0.5 * (y_min + y_max)
        total_sec = round(time.perf_counter() - t_start, 3)
        print(
            f"[LHM++] Reconstructed '{avatar_id}' ({ref_imgs_tensor.shape[0]} views) "
            f"model={recon_model_sec:.2f}s total={total_sec:.2f}s "
            f"y_bounds=[{y_min:.3f}, {y_max:.3f}] center_y={center_y:.3f} "
            f"vram={torch.cuda.memory_allocated(self.device)/1024**2:.0f}MB",
            flush=True,
        )

        cached = CachedAvatar(
            avatar_id=avatar_id,
            num_views=int(ref_imgs_tensor.shape[0]),
            recon_sec=round(recon_model_sec, 3),
            gs_model_list=gs_model_list,
            query_points=query_points,
            transform_mat_neutral_pose=transform_mat_neutral_pose,
            gs_hidden_features=gs_hidden_features,
            image_latents=image_latents,
            motion_emb=motion_emb,
            pos_emb=pos_emb,
            merged_betas=merged_betas,
            gym_bg_rgb=gym_bg_rgb,
            neutral_center_y=center_y,
            neutral_foot_y=y_min,
        )
        cached.fast_cache = self._build_fast_skin_cache(cached)
        self.avatar_cache[avatar_id] = cached
        self.active_avatar_id = avatar_id
        # Clear resized bg cache for this avatar
        for k in [k for k in self._bg_resize_cache if k[0] == avatar_id]:
            del self._bg_resize_cache[k]
        for k in [k for k in self._bg_gpu_cache if k[0] == avatar_id]:
            del self._bg_gpu_cache[k]
        return cached

    @torch.inference_mode()
    def _build_fast_skin_cache(self, avatar: CachedAvatar) -> FastAvatarSkinCache | None:
        """Precompute static per-avatar voxel LBS weights, null-pose geometry & GS attributes once.

        Eliminates redundant per-frame 931MB voxel grid sampling, dummy T-pose batching (B=2),
        per-frame zero-pose human rebuild, and 160K matrix_to_quaternion launches (~35x speedup).
        """
        try:
            import torch.nn.functional as F
            from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply
            from smplx.lbs import blend_shapes

            smplx_model = self.model.renderer.smplx_model
            gs_attr = avatar.gs_model_list[0]
            neutral_coords = avatar.query_points["neutral_coords"][0].detach().float()
            mean_3d = (neutral_coords + gs_attr.offset_xyz.detach().float()).unsqueeze(0)

            fix_mask = (
                (smplx_model.is_rhand + smplx_model.is_lhand + smplx_model.is_face) > 0
            ).unsqueeze(0)
            lbs_weights = smplx_model.query_voxel_skinning_weights(mean_3d)
            lbs_weights[fix_mask] = smplx_model.skinning_weight.unsqueeze(0)[fix_mask]
            lbs_weights_f = lbs_weights[0].contiguous().float()
            num_pts = int(lbs_weights_f.shape[0])

            tm_neut = avatar.transform_mat_neutral_pose.detach().view(55, 16).float()
            tm_null = torch.matmul(lbs_weights_f, tm_neut).view(num_pts, 4, 4)
            null_mean_3d = (
                torch.bmm(tm_null[:, :3, :3], mean_3d[0].unsqueeze(-1)).squeeze(-1)
                + tm_null[:, :3, 3]
            )
            null_mean_3d = (
                null_mean_3d
                + blend_shapes(avatar.merged_betas.detach().float(), smplx_model.shape_dirs)[0]
            ).contiguous().float()

            joint_null_pose = smplx_model.get_zero_pose_human(
                shape_param=avatar.merged_betas.detach().float(),
                device=self.device,
                face_offset=None,
                joint_offset=None,
            )
            q_null_rot = F.normalize(matrix_to_quaternion(tm_null[:, :3, :3]), dim=-1)
            rot_neutral = gs_attr.rotation.detach().contiguous().float()
            rot_in_null = quaternion_multiply(q_null_rot, rot_neutral).contiguous().float()

            opacities = gs_attr.opacity.detach().squeeze(-1).contiguous().float()
            scales = gs_attr.scaling.detach().contiguous().float()
            rgb_c = gs_attr.shs.detach().squeeze(1).contiguous().float()

            feats: torch.Tensor | None = None
            rgb_feats: torch.Tensor | None = None
            if avatar.gs_hidden_features is not None:
                raw_f = (
                    avatar.gs_hidden_features[0]
                    if isinstance(avatar.gs_hidden_features, (list, tuple))
                    else avatar.gs_hidden_features[0]
                )
                feats = raw_f.detach().contiguous().float()
                if getattr(self.model, "neural_renderer_input", "feats") == "rgb+feats":
                    rgb_feats = torch.cat([rgb_c, feats], dim=1).contiguous().float()

            parents_cpu = smplx_model.smplx_layer.parents.detach().cpu().long()
            return FastAvatarSkinCache(
                num_points=num_pts,
                lbs_weights_h=lbs_weights_f.half().contiguous(),
                null_mean_3d=null_mean_3d,
                rot_in_null=rot_in_null,
                joint_null_cpu=joint_null_pose.detach().cpu().float(),
                parents_cpu=parents_cpu,
                parents_list=parents_cpu.tolist(),
                opacities=opacities,
                scales=scales,
                rgb_c=rgb_c,
                feats=feats,
                rgb_feats=rgb_feats,
            )
        except Exception as exc:
            print(f"[LHM++] Warning: failed to build fast skin cache ({exc}), falling back to standard path.", flush=True)
            traceback.print_exc()
            return None

    def select_preset_avatar(self, avatar_id: str, force: bool = False) -> CachedAvatar:
        folder = self.avatars_dir / avatar_id
        if not folder.is_dir():
            raise FileNotFoundError(f"Avatar preset not found: {avatar_id}")
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if not paths:
            raise FileNotFoundError(f"No images inside avatar folder: {folder}")
        rgbs = [np.asarray(Image.open(p).convert("RGB")) for p in paths[:8]]
        return self.reconstruct_avatar(avatar_id, rgbs, force=force)

    def _get_gym_bg(self, avatar: CachedAvatar, width: int, height: int) -> np.ndarray | None:
        if avatar.gym_bg_rgb is None:
            return None
        key = (avatar.avatar_id, width, height)
        if key not in self._bg_resize_cache:
            self._bg_resize_cache[key] = crop_cover_rgb(avatar.gym_bg_rgb, width, height)
        return self._bg_resize_cache[key]

    def _get_gym_bg_gpu(self, avatar: CachedAvatar, width: int, height: int) -> torch.Tensor | None:
        key = (avatar.avatar_id, width, height)
        if key not in self._bg_gpu_cache:
            bg_np = self._get_gym_bg(avatar, width, height)
            if bg_np is None:
                return None
            self._bg_gpu_cache[key] = (
                torch.from_numpy(bg_np).to(self.device, dtype=torch.float32).div_(255.0).contiguous()
            )
        return self._bg_gpu_cache[key]

    def _deform_fast(
        self,
        fc: FastAvatarSkinCache,
        root_pose: list[float],
        body_pose: list[float],
        trans: list[float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """<2.5ms CPU forward kinematics + single fp16 GEMM Quaternion-LBS deformation."""
        import torch.nn.functional as F
        from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion, quaternion_multiply
        from smplx.lbs import batch_rigid_transform

        pose_cpu = self._pose_cpu_template
        pose_cpu[0, 0] = torch.tensor(root_pose, dtype=torch.float32)
        pose_cpu[0, 1:22] = torch.tensor(body_pose, dtype=torch.float32).view(21, 3)

        rot_mats = axis_angle_to_matrix(pose_cpu)
        _, T_joint = batch_rigid_transform(rot_mats, fc.joint_null_cpu, fc.parents_cpu)
        T0 = T_joint[0]  # [55, 4, 4] on CPU

        # Align joint quaternion signs along kinematic tree so linear quaternion blend never cancels
        jq = matrix_to_quaternion(T0[:, :3, :3])  # [55, 4]
        for j in range(1, 55):
            p = fc.parents_list[j]
            if p >= 0 and float(torch.dot(jq[j], jq[p]).item()) < 0.0:
                jq[j] = -jq[j]

        packed_gpu = torch.cat([T0[:, :3, :].reshape(55, 12), jq], dim=1).half().to(self.device)
        tr_gpu = torch.tensor(trans, dtype=torch.float32, device=self.device)

        blended = torch.matmul(fc.lbs_weights_h, packed_gpu)  # [N, 16] single TensorCore GEMM
        T_rot = blended[:, :12].view(fc.num_points, 3, 4).float()
        posed_xyz = (
            (T_rot[:, :, :3] * fc.null_mean_3d.unsqueeze(1)).sum(-1)
            + T_rot[:, :, 3]
            + tr_gpu
        )
        rigid_q = F.normalize(blended[:, 12:16].float(), dim=-1)
        posed_rot = quaternion_multiply(rigid_q, fc.rot_in_null)
        return posed_xyz, posed_rot

    @torch.inference_mode()
    def render_pose_rgb_mask(
        self,
        avatar: CachedAvatar,
        root_pose: list[float],
        body_pose: list[float],
        trans: list[float],
        azimuth_deg: float = 0.0,
        elevation_deg: float = 4.0,
        distance: float = 3.15,
        width: int = 420,
        height: int = 700,
        renderer: str = "neural",
        bg_mode: str = "dark",
    ) -> tuple[np.ndarray, float]:
        # Snap width/height to even multiples of 14 (safe for DPT/PixelShuffle & H264)
        w = max(224, int(round(width / 14)) * 14)
        h = max(336, int(round(height / 14)) * 14)

        use_renderer = renderer if (renderer == "neural" or self.supports_gs) else "neural"

        target_y = avatar.neutral_center_y + 0.03
        c2w = build_opencv_orbit_c2w(azimuth_deg, elevation_deg, distance, target_xyz=(0.0, target_y, 0.0))
        intr, fy = build_intrinsics(w, h, fov_y_deg=38.0)

        if bg_mode == "white":
            bg_rgb_3 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=self.device)
        elif bg_mode == "gym":
            # Render onto neutral dark gray for clean alpha compositing onto gym background
            bg_rgb_3 = torch.tensor([0.08, 0.09, 0.11], dtype=torch.float32, device=self.device)
        else:
            bg_rgb_3 = torch.tensor([0.043, 0.063, 0.094], dtype=torch.float32, device=self.device)

        fc = avatar.fast_cache
        if fc is not None:
            from gsplat.rendering import rasterization

            w2c = torch.linalg.inv(c2w.to(self.device)).unsqueeze(0).contiguous().float()
            K_mat = intr[:3, :3].to(self.device).unsqueeze(0).contiguous().float()

            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            posed_xyz, posed_rot = self._deform_fast(fc, root_pose, body_pose, trans)

            if use_renderer == "gs" or self.model.neural_renderer is None:
                render_rgb, render_alpha, _ = rasterization(
                    means=posed_xyz,
                    quats=posed_rot,
                    scales=fc.scales,
                    opacities=fc.opacities,
                    colors=fc.rgb_c,
                    viewmats=w2c,
                    Ks=K_mat,
                    width=w,
                    height=h,
                    near_plane=0.01,
                    far_plane=100.0,
                    eps2d=0.3,
                    render_mode="RGB",
                    backgrounds=bg_rgb_3.unsqueeze(0),
                    camera_model="pinhole",
                )
                rgb_t = render_rgb[0].clamp(0.0, 1.0)
                mask_t = render_alpha[0, ..., 0].clamp(0.0, 1.0)
            else:
                ps = int(getattr(self.model, "neural_renderer_patch_size", 1))
                ph, pw = h // ps, w // ps
                if ps > 1:
                    K_use = K_mat.clone()
                    K_use[:, 0] *= pw / float(w)
                    K_use[:, 1] *= ph / float(h)
                else:
                    K_use = K_mat

                bg_idx = min(
                    int(self.model.renderer.background_embedding.shape[0]) - 1,
                    max(0, int(bg_rgb_3[0].item() / 0.5)),
                )
                bg_emb = self.model.renderer.background_embedding[bg_idx].float()
                nr_input = getattr(self.model, "neural_renderer_input", "feats")

                if nr_input == "feats" and fc.feats is not None:
                    cols = fc.feats
                    bgs = bg_emb.unsqueeze(0)
                else:
                    cols = fc.rgb_feats if fc.rgb_feats is not None else torch.cat([fc.rgb_c, fc.feats], dim=1)
                    bgs = torch.cat([bg_rgb_3, bg_emb], dim=0).unsqueeze(0)

                render_rgbd, render_alpha, _ = rasterization(
                    means=posed_xyz,
                    quats=posed_rot,
                    scales=fc.scales,
                    opacities=fc.opacities,
                    colors=cols,
                    viewmats=w2c,
                    Ks=K_use,
                    width=pw,
                    height=ph,
                    near_plane=0.01,
                    far_plane=100.0,
                    eps2d=0.3,
                    render_mode="RGB",
                    backgrounds=bgs,
                    camera_model="pinhole",
                )
                if nr_input == "feats":
                    rin = render_rgbd[0].permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
                else:
                    comp_rgb = render_rgbd[0, :, :, :3].permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
                    comp_feat = render_rgbd[0, :, :, 3:].permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
                    rin = torch.cat([comp_feat, comp_rgb], dim=2)

                with torch.cuda.amp.autocast(dtype=torch.float16):
                    pred_rgbs, pred_masks = self.model.neural_renderer(
                        avatar.image_latents,
                        rin,
                        avatar.motion_emb,
                        h,
                        w,
                        pos_emb_list=avatar.pos_emb,
                    )
                rgb_t = pred_rgbs[0, 0].float().clamp(0.0, 1.0)
                if pred_masks is not None:
                    mt = pred_masks[0, 0].float()
                    if mt.ndim == 3:
                        mt = mt.squeeze(0) if mt.shape[0] == 1 else mt[..., 0]
                    mask_t = mt.clamp(0.0, 1.0)
                else:
                    mask_t = render_alpha[0, ..., 0].float().clamp(0.0, 1.0)

            # Fast GPU gym compositing + soft ground contact shadow
            if bg_mode == "gym":
                gym_bg_t = self._get_gym_bg_gpu(avatar, w, h)
                if gym_bg_t is not None:
                    # Estimate floor contact shadow directly on GPU from mask bounds
                    fg_rows = (mask_t > 0.35).any(dim=1).nonzero(as_tuple=False)
                    bg_comp = gym_bg_t
                    if fg_rows.numel() > 10:
                        y_bot = float(fg_rows[-1].item())
                        fg_cols = (mask_t > 0.35).any(dim=0).nonzero(as_tuple=False)
                        x0 = float(fg_cols[0].item())
                        x1 = float(fg_cols[-1].item())
                        cx_s = 0.5 * (x0 + x1)
                        rx_s = max(24.0, (x1 - x0) * 0.44)
                        ry_s = max(8.0, rx_s * 0.17)
                        yy = torch.arange(h, device=self.device, dtype=torch.float32).unsqueeze(1)
                        xx = torch.arange(w, device=self.device, dtype=torch.float32).unsqueeze(0)
                        d2 = ((xx - cx_s) / rx_s) ** 2 + ((yy - (y_bot + 2.0)) / ry_s) ** 2
                        shadow = (0.44 * torch.exp(-1.35 * d2)).unsqueeze(-1)
                        bg_comp = gym_bg_t * (1.0 - shadow)
                    alpha_t = ((mask_t - 0.08) / 0.72).clamp(0.0, 1.0).unsqueeze(-1)
                    rgb_t = (rgb_t * alpha_t + bg_comp * (1.0 - alpha_t)).clamp(0.0, 1.0)

            out_u8_gpu = (rgb_t * 255.0).to(torch.uint8)
            torch.cuda.synchronize(self.device)
            render_ms = (time.perf_counter() - t0) * 1000.0
            return out_u8_gpu.cpu().numpy(), render_ms

        # Fallback to original animation_infer if fast_cache failed
        bg_rgb = bg_rgb_3.view(1, 1, 3)
        rp = torch.tensor(root_pose, dtype=torch.float32, device=self.device).view(1, 1, 3)
        bp = torch.tensor(body_pose, dtype=torch.float32, device=self.device).view(1, 1, 21, 3)
        tr = torch.tensor(trans, dtype=torch.float32, device=self.device).view(1, 1, 3)

        smplx_params = {
            "betas": avatar.merged_betas,
            "transform_mat_neutral_pose": avatar.transform_mat_neutral_pose,
            "root_pose": rp,
            "body_pose": bp,
            "jaw_pose": self._z3,
            "leye_pose": self._z3,
            "reye_pose": self._z3,
            "lhand_pose": self._lhand_relaxed,
            "rhand_pose": self._rhand_relaxed,
            "trans": tr,
            "expr": self._zexpr,
            "focal": torch.tensor([[[fy, fy]]], dtype=torch.float32, device=self.device),
            "princpt": torch.tensor([[[w * 0.5, h * 0.5]]], dtype=torch.float32, device=self.device),
            "img_size_wh": torch.tensor([[[float(w), float(h)]]], dtype=torch.float32, device=self.device),
        }

        anim_kwargs: dict[str, Any] = {
            "gs_model_list": avatar.gs_model_list,
            "query_points": avatar.query_points,
            "smplx_params": smplx_params,
            "render_c2ws": c2w.unsqueeze(0).unsqueeze(0).to(self.device),
            "render_intrs": intr.unsqueeze(0).unsqueeze(0).to(self.device),
            "render_bg_colors": bg_rgb,
            "gs_hidden_features": avatar.gs_hidden_features,
            "image_latents": avatar.image_latents,
            "motion_emb": avatar.motion_emb,
            "infer_output_renderer": use_renderer,
        }
        if avatar.pos_emb is not None:
            anim_kwargs["pos_emb"] = avatar.pos_emb

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        batch_rgb, batch_mask = self.model.animation_infer(**anim_kwargs)
        torch.cuda.synchronize(self.device)
        render_ms = (time.perf_counter() - t0) * 1000.0

        rgb_t = batch_rgb[0]
        if rgb_t.ndim == 3 and rgb_t.shape[0] == 3 and rgb_t.shape[-1] != 3:
            rgb_t = rgb_t.permute(1, 2, 0)
        rgb_np = rgb_t.clamp(0.0, 1.0).float().cpu().numpy()

        mask_t = batch_mask[0]
        if mask_t.ndim == 3:
            mask_t = mask_t.squeeze(0) if mask_t.shape[0] == 1 else mask_t[..., 0]
        mask_np = mask_t.clamp(0.0, 1.0).float().cpu().numpy()

        if bg_mode == "gym":
            gym_bg = self._get_gym_bg(avatar, rgb_np.shape[1], rgb_np.shape[0])
            if gym_bg is not None:
                bg_f = gym_bg.astype(np.float32) / 255.0
                alpha = np.clip((mask_np - 0.08) / 0.72, 0.0, 1.0)[..., None]
                comp = rgb_np * alpha + bg_f * (1.0 - alpha)
                out_u8 = (np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8)
                return out_u8, render_ms

        out_u8 = (rgb_np * 255.0).astype(np.uint8)
        return out_u8, render_ms


def run_benchmark_cli(engine: LhmRealtimeEngine, poses_json: Path, out_dir: Path) -> None:
    """Run controlled Route 1 PoC benchmark:
      - 1-view vs multi-view (`white_1v`, `white_mv`, `black_1v`)
      - `neural` (MLPPixelShuffle) vs `gs` (pure 3DGS)
      - 3 biomechanical conditions (`standard`, `manual_valgus`, `manual_good_morning`)
      - Front (0 deg), 45 deg, and Side (90 deg) views
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pose_data = json.loads(poses_json.read_text())

    avatars_to_test = [a for a in ["white_1v", "white_mv", "black_1v"] if (engine.avatars_dir / a).is_dir()]
    renderers = ["neural", "gs"] if engine.supports_gs else ["neural"]

    summary: dict[str, Any] = {
        "model_name": engine.model_name,
        "load_sec": engine.load_sec,
        "supports_gs": engine.supports_gs,
        "gpu": torch.cuda.get_device_name(engine.device) if torch.cuda.is_available() else "cpu",
        "avatars": {},
        "benchmarks": [],
    }

    # Build a rich visual comparison sheet for white_1v vs white_mv x (neural, gs) across phases & views
    tile_w, tile_h = 210, 350
    rows_imgs: list[tuple[str, list[tuple[str, np.ndarray]]]] = []

    for aid in avatars_to_test:
        av = engine.select_preset_avatar(aid)
        summary["avatars"][aid] = {
            "num_views": av.num_views,
            "recon_sec": av.recon_sec,
            "neutral_center_y": round(av.neutral_center_y, 4),
            "neutral_foot_y": round(av.neutral_foot_y, 4),
        }

        for rmode in renderers:
            # Speed benchmark: 35 frames (first 5 warmup + 30 timed)
            sample_frames = pose_data["conditions"]["manual_valgus"]
            times_ms: list[float] = []
            for i in range(35):
                fr = sample_frames[i % len(sample_frames)]
                _, ms = engine.render_pose_rgb_mask(
                    av,
                    fr["rootPose"],
                    fr["bodyPose"],
                    fr["trans"],
                    azimuth_deg=0.0,
                    elevation_deg=4.0,
                    distance=3.15,
                    width=420,
                    height=700,
                    renderer=rmode,
                    bg_mode="gym",
                )
                if i >= 5:
                    times_ms.append(ms)
            p50 = float(np.median(times_ms))
            p95 = float(np.percentile(times_ms, 95))
            fps = 1000.0 / max(1e-3, float(np.mean(times_ms)))
            vram_mb = torch.cuda.max_memory_allocated(engine.device) / (1024**2) if torch.cuda.is_available() else 0.0
            rec = {
                "avatar_id": aid,
                "renderer": rmode,
                "recon_sec": av.recon_sec,
                "mean_ms": round(float(np.mean(times_ms)), 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "fps": round(fps, 2),
                "peak_vram_mb": round(vram_mb, 1),
            }
            summary["benchmarks"].append(rec)
            print(f"  [BENCH] {aid:10s} | {rmode:6s} | recon={av.recon_sec:.2f}s | p50={p50:.1f}ms | {fps:.1f} FPS | vram={vram_mb:.0f}MB", flush=True)

            # Capture key diagnostic poses for contact sheet:
            # 1) Stand Front  2) Std Squat Bottom Front  3) Valgus 22deg Bottom Front
            # 4) Good-Morning Bottom Side (90deg)  5) Valgus Bottom 45deg (studio)
            std_frames = pose_data["conditions"]["standard"]
            val_frames = pose_data["conditions"]["manual_valgus"]
            gm_frames = pose_data["conditions"]["manual_good_morning"]
            mid_idx = len(std_frames) // 2

            specs = [
                ("Stand 0deg", std_frames[0], 0.0, "gym"),
                ("Std Bottom 0deg", std_frames[mid_idx], 0.0, "gym"),
                ("Valgus 22deg 0deg", val_frames[mid_idx], 0.0, "gym"),
                ("GoodMorn 90deg", gm_frames[mid_idx], 90.0, "dark"),
                ("Valgus 45deg", val_frames[mid_idx], 45.0, "dark"),
            ]
            row_tiles: list[tuple[str, np.ndarray]] = []
            for lbl, fr, az, bgm in specs:
                img, _ = engine.render_pose_rgb_mask(
                    av,
                    fr["rootPose"],
                    fr["bodyPose"],
                    fr["trans"],
                    azimuth_deg=az,
                    elevation_deg=5.0,
                    distance=3.15,
                    width=420,
                    height=700,
                    renderer=rmode,
                    bg_mode=bgm,
                )
                row_tiles.append((lbl, img))
            rows_imgs.append((f"{aid} | {rmode}\nrecon {av.recon_sec:.2f}s\n{fps:.1f} FPS ({p50:.1f}ms)", row_tiles))

    # Assemble contact sheet PNG
    label_w = 210
    pad = 8
    header_h = 38
    cols = 5
    sheet_w = label_w + cols * (tile_w + pad) + pad
    sheet_h = header_h + len(rows_imgs) * (tile_h + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (14, 11),
        f"Route 1 LHM++ Real-Time 3DGS PoC ({engine.model_name} on {summary['gpu']}): 1-View vs Multi-View x Neural vs GS",
        fill=(226, 232, 240),
    )
    for r, (rlabel, tiles) in enumerate(rows_imgs):
        y = header_h + r * (tile_h + pad)
        draw.text((12, y + 120), rlabel, fill=(203, 213, 225))
        for c, (clbl, rgb) in enumerate(tiles):
            x = label_w + c * (tile_w + pad)
            im = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y))
            draw.rectangle([x, y, x + 130, y + 18], fill=(15, 23, 42))
            draw.text((x + 5, y + 3), clbl, fill=(248, 250, 252))

    sheet_path = out_dir / "route1_lhmpp_benchmark_sheet.png"
    canvas.save(sheet_path, optimize=True)
    (out_dir / "route1_benchmark.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[BENCH] Saved {sheet_path} and route1_benchmark.json", flush=True)


try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import Response
    from pydantic import BaseModel
except ImportError:
    FastAPI = File = Form = HTTPException = UploadFile = WebSocket = WebSocketDisconnect = None  # type: ignore
    CORSMiddleware = Response = None  # type: ignore
    BaseModel = object  # type: ignore


class SelectAvatarReq(BaseModel):
    avatarId: str
    force: bool = False


class RenderFrameReq(BaseModel):
    avatarId: str | None = None
    rootPose: list[float]
    bodyPose: list[float]
    trans: list[float] = [0.0, 0.0, 0.0]
    azimuthDeg: float = 0.0
    elevationDeg: float = 5.0
    distance: float = 3.15
    width: int = 420
    height: int = 700
    renderer: str = "neural"
    bgMode: str = "gym"
    jpegQuality: int = 84


def create_app(engine: LhmRealtimeEngine):
    app = FastAPI(title="OsteoFit Route 1 LHM++ Real-Time 3DGS Server")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    gpu_lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        vram_mb = (
            round(torch.cuda.memory_allocated(engine.device) / (1024**2), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "status": "ok",
            "modelName": engine.model_name,
            "supportsGs": engine.supports_gs,
            "gpu": torch.cuda.get_device_name(engine.device) if torch.cuda.is_available() else "cpu",
            "vramAllocatedMb": vram_mb,
            "activeAvatarId": engine.active_avatar_id,
            "presets": engine.list_preset_avatars(),
        }

    @app.get("/api/avatars")
    async def list_avatars():
        return {
            "activeAvatarId": engine.active_avatar_id,
            "presets": engine.list_preset_avatars(),
        }

    @app.post("/api/avatar/select")
    async def select_avatar(req: SelectAvatarReq):
        async with gpu_lock:
            try:
                av = await asyncio.to_thread(engine.select_preset_avatar, req.avatarId, req.force)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {
                "avatarId": av.avatar_id,
                "numViews": av.num_views,
                "reconSec": av.recon_sec,
                "hasGymBg": av.gym_bg_rgb is not None,
            }

    @app.post("/api/avatar/upload")
    async def upload_avatar(
        avatarId: str = Form("custom_upload"),
        files: list[UploadFile] = File(...),
    ):
        rgbs: list[np.ndarray] = []
        for f in files[:8]:
            raw = await f.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            rgbs.append(np.asarray(im))
        if not rgbs:
            raise HTTPException(status_code=400, detail="No valid image files uploaded")
        safe_id = "".join(c for c in avatarId if c.isalnum() or c in ("_", "-"))[:48] or "custom_upload"
        async with gpu_lock:
            av = await asyncio.to_thread(engine.reconstruct_avatar, safe_id, rgbs, True)
        return {
            "avatarId": av.avatar_id,
            "numViews": av.num_views,
            "reconSec": av.recon_sec,
            "hasGymBg": av.gym_bg_rgb is not None,
        }

    @app.post("/api/render_frame")
    async def render_frame_http(req: RenderFrameReq):
        async with gpu_lock:
            aid = req.avatarId or engine.active_avatar_id
            if not aid:
                presets = engine.list_preset_avatars()
                if not presets:
                    raise HTTPException(status_code=400, detail="No avatar loaded")
                aid = presets[0]["id"]
            av = engine.avatar_cache.get(aid) or await asyncio.to_thread(engine.select_preset_avatar, aid)
            rgb, render_ms = await asyncio.to_thread(
                engine.render_pose_rgb_mask,
                av,
                req.rootPose,
                req.bodyPose,
                req.trans,
                req.azimuthDeg,
                req.elevationDeg,
                req.distance,
                req.width,
                req.height,
                req.renderer,
                req.bgMode,
            )
        t_enc = time.perf_counter()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(req.jpegQuality)])
        if not ok:
            raise HTTPException(status_code=500, detail="JPEG encode failed")
        enc_ms = (time.perf_counter() - t_enc) * 1000.0
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={
                "X-Render-Ms": f"{render_ms:.2f}",
                "X-Encode-Ms": f"{enc_ms:.2f}",
                "X-Avatar-Id": av.avatar_id,
            },
        )

    @app.websocket("/ws/render")
    async def ws_render(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                msg_text = await websocket.receive_text()
                payload = json.loads(msg_text)
                t_recv = time.perf_counter()

                aid = payload.get("avatarId") or engine.active_avatar_id
                if not aid:
                    presets = engine.list_preset_avatars()
                    aid = presets[0]["id"] if presets else None
                if not aid:
                    await websocket.send_text(json.dumps({"error": "No avatar loaded"}))
                    continue

                async with gpu_lock:
                    av = engine.avatar_cache.get(aid)
                    if av is None:
                        av = await asyncio.to_thread(engine.select_preset_avatar, aid)
                    rgb, render_ms = await asyncio.to_thread(
                        engine.render_pose_rgb_mask,
                        av,
                        payload["rootPose"],
                        payload["bodyPose"],
                        payload.get("trans", [0.0, 0.0, 0.0]),
                        float(payload.get("azimuthDeg", 0.0)),
                        float(payload.get("elevationDeg", 5.0)),
                        float(payload.get("distance", 3.15)),
                        int(payload.get("width", 420)),
                        int(payload.get("height", 700)),
                        str(payload.get("renderer", "neural")),
                        str(payload.get("bgMode", "gym")),
                    )

                t_enc = time.perf_counter()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                q = int(payload.get("jpegQuality", 82))
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                if not ok:
                    continue
                enc_ms = (time.perf_counter() - t_enc) * 1000.0
                total_ms = (time.perf_counter() - t_recv) * 1000.0

                header = json.dumps(
                    {
                        "seq": payload.get("seq", 0),
                        "avatarId": av.avatar_id,
                        "renderer": payload.get("renderer", "neural"),
                        "renderMs": round(render_ms, 2),
                        "encodeMs": round(enc_ms, 2),
                        "serverMs": round(total_ms, 2),
                        "width": int(rgb.shape[1]),
                        "height": int(rgb.shape[0]),
                    }
                ).encode("utf-8")
                packet = struct.pack(">I", len(header)) + header + buf.tobytes()
                await websocket.send_bytes(packet)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                await websocket.send_text(json.dumps({"error": str(exc)}))
            except Exception:
                pass

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OsteoFit Route 1 LHM++ Real-Time Server & Benchmark")
    parser.add_argument("--lhmpp-root", type=Path, default=Path("/root/osteofit_lhm/LHM-plusplus"))
    parser.add_argument("--model-name", default="LHMPP-700M-PixelShuffle")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/root/osteofit_lhm/pretrained_models/Damo_XR_Lab/LHMPP-700M-PixelShuffle"),
    )
    parser.add_argument(
        "--prior-dir",
        type=Path,
        default=Path("/root/osteofit_lhm/pretrained_models/Damo_XR_Lab/LHMPP-Prior"),
    )
    parser.add_argument("--avatars-dir", type=Path, default=Path("/root/osteofit_lhm/avatars"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preload-avatar", default="white_mv")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30021)
    parser.add_argument("--benchmark-poses", type=Path, default=None)
    parser.add_argument("--benchmark-out", type=Path, default=Path("/root/osteofit_lhm/benchmark_out"))
    args = parser.parse_args()

    engine = LhmRealtimeEngine(
        lhmpp_root=args.lhmpp_root,
        model_name=args.model_name,
        model_path=args.model_path,
        prior_dir=args.prior_dir,
        avatars_dir=args.avatars_dir,
        device=args.device,
    )

    if args.benchmark_poses is not None:
        run_benchmark_cli(engine, args.benchmark_poses, args.benchmark_out)
        return

    if args.preload_avatar and (args.avatars_dir / args.preload_avatar).is_dir():
        engine.select_preset_avatar(args.preload_avatar)

    import uvicorn

    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
