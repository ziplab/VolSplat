#!/usr/bin/env python3
"""
VolSplat 2 benchmark evaluation script for multi-view novel view synthesis and depth.

Evaluates preprocessed .torch dataset shards (DL3DV, RealEstate10K, ACID, ScanNet)
across configurable input view counts (e.g., 16, 32, 64, 128 views) in posed or
pose-free mode and reports PSNR, SSIM, LPIPS, active Gaussian count, Peak VRAM,
inference latency, rendering FPS, and optional rendered depth accuracy.

Pose-free modes:
  - ``sim3`` (``predicted_camera_sim3``): VGGT frontend predicts context cameras and
    aligns them to GT context cameras via Sim(3)+Huber-IRLS prior to voxelization.
  - ``native`` (``predicted_camera_native``): Truly unposed reconstruction from
    context RGB images ONLY (zero GT context poses, zero held-out target RGB),
    followed by post-reconstruction context-only Sim(3) alignment of the 3D
    Gaussians into the GT coordinate frame before rendering target query poses.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_SUBDIR = Path(__file__).resolve().parents[1]
if str(REPO_SUBDIR) not in sys.path:
    sys.path.insert(0, str(REPO_SUBDIR))

from scripts.infer import (
    load_volsplat2_model,
    rescale_and_crop_views,
    resolve_encoder_input_hw,
)
from src.evaluation.metrics import (
    canonicalize_device,
    compute_lpips,
    compute_psnr,
    compute_ssim,
    get_lpips,
)
from src.misc.gsplat_sh import rotate_gsplat_sh
from src.model.encoder.unimatch.joint_pose_alignment import solve_similarity_transform
from src.model.types import Gaussians


def parse_cameras(cameras: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode standard 18-dim dataset camera vectors into (c2w [N, 4, 4], K [N, 3, 3])."""
    N = cameras.shape[0]
    K = torch.zeros((N, 3, 3), dtype=torch.float32)
    K[:, 0, 0] = cameras[:, 0]
    K[:, 1, 1] = cameras[:, 1]
    K[:, 0, 2] = cameras[:, 2]
    K[:, 1, 2] = cameras[:, 3]
    K[:, 2, 2] = 1.0
    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    w2c[:, :3, :4] = cameras[:, 6:].reshape(N, 3, 4)
    c2w = torch.linalg.inv(w2c)
    return c2w, K


def _extract_raw_depth_views(
    example: dict,
    indices: list[int],
    depth_unit_scale: float = 1.0,
) -> tuple[torch.Tensor | None, str | None]:
    """Decode raw GT depth views [V, H_d, W_d] from a .torch scene dict if present."""
    raw_depths = None
    for key in ("depths", "depth", "gt_depths", "gt_depth"):
        if key in example and example[key] is not None:
            raw_depths = example[key]
            break
    if raw_depths is None:
        return None, None

    depth_views: list[torch.Tensor] = []
    unit_note: str | None = None
    for idx in indices:
        item = raw_depths[idx]
        if isinstance(item, torch.Tensor):
            if item.dtype in (torch.uint16, torch.int16, torch.int32) and depth_unit_scale == 1.0:
                unit_note = "integer_depth_with_unit_scale_1.0"
            d = item.detach().float()
        elif isinstance(item, np.ndarray):
            if np.issubdtype(item.dtype, np.integer) and depth_unit_scale == 1.0:
                unit_note = "integer_depth_with_unit_scale_1.0"
            d = torch.from_numpy(item.astype(np.float32))
        elif isinstance(item, (bytes, bytearray, memoryview)):
            im = Image.open(io.BytesIO(bytes(item)))
            arr = np.asarray(im)
            if np.issubdtype(arr.dtype, np.integer) and depth_unit_scale == 1.0:
                unit_note = "integer_depth_with_unit_scale_1.0"
            d = torch.from_numpy(arr.astype(np.float32))
        else:
            d = torch.as_tensor(item, dtype=torch.float32)
        if d.ndim == 3:
            d = d.squeeze(0) if d.shape[0] == 1 else d[..., 0]
        if d.ndim != 2:
            raise ValueError(f"Unsupported GT depth shape {tuple(d.shape)} at index {idx}")
        if depth_unit_scale != 1.0:
            d = d * float(depth_unit_scale)
        depth_views.append(d)
    return torch.stack(depth_views, dim=0), unit_note


def decode_views_and_depths(
    example: dict,
    indices: list[int],
    hw: tuple[int, int],
    device: str,
    *,
    load_depth: bool = False,
    depth_unit_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, str | None]:
    """Decode RGB, cameras, and optional GT depth using ONE unified rescale-and-crop transform."""
    c2w, K = parse_cameras(example["cameras"])
    imgs = []
    for idx in indices:
        raw = example["images"][idx]
        buf = raw.numpy().tobytes() if isinstance(raw, torch.Tensor) else bytes(raw)
        im = Image.open(io.BytesIO(buf)).convert("RGB")
        imgs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
    stacked_rgb = torch.stack(imgs, dim=0)

    raw_depth = None
    unit_note = None
    if load_depth:
        raw_depth, unit_note = _extract_raw_depth_views(
            example, indices, depth_unit_scale=depth_unit_scale
        )
        if raw_depth is not None and raw_depth.shape[-2:] != stacked_rgb.shape[-2:]:
            # Bring GT depth onto the exact native RGB raster before applying shared rescale_and_crop
            raw_depth = F.interpolate(
                raw_depth.unsqueeze(1),
                size=stacked_rgb.shape[-2:],
                mode="nearest",
            ).squeeze(1)

    if raw_depth is not None:
        cropped_rgb, K_adj, cropped_depth = rescale_and_crop_views(
            stacked_rgb, K[indices], hw, depths=raw_depth
        )
        return (
            cropped_rgb.to(device),
            c2w[indices].to(device),
            K_adj.to(device),
            cropped_depth.to(device),
            unit_note,
        )

    cropped_rgb, K_adj = rescale_and_crop_views(stacked_rgb, K[indices], hw, depths=None)
    return cropped_rgb.to(device), c2w[indices].to(device), K_adj.to(device), None, unit_note


def select_stride_split(
    num_frames: int,
    num_context: int,
    stride: int,
    num_target: int,
) -> tuple[list[int], list[int]]:
    span = (num_context - 1) * stride
    start = max(0, (num_frames - 1 - span) // 2)
    ctx = [min(num_frames - 1, start + i * stride) for i in range(num_context)]
    ctx_set = set(ctx)
    pool = [i for i in range(start, min(num_frames, start + span + 1)) if i not in ctx_set]
    if len(pool) <= num_target:
        tgt = pool
    else:
        idxs = np.linspace(0, len(pool) - 1, num_target).round().astype(int)
        tgt = [pool[i] for i in idxs]
    return ctx, tgt


def select_geometry_mode(pose_free: bool, pose_free_mode: str = "sim3") -> str:
    """Map CLI flags to the exact VGGT frontend geometry_mode string."""
    if not pose_free:
        return "dataset_camera_scaled_depth"
    if pose_free_mode == "sim3":
        return "predicted_camera_sim3"
    if pose_free_mode == "native":
        return "predicted_camera_native"
    raise ValueError(
        f"Unsupported pose_free_mode={pose_free_mode!r}; expected 'sim3' or 'native'."
    )


def c2w_to_w2c(c2w: torch.Tensor) -> torch.Tensor:
    """Convert [B, V, 4, 4] camera-to-world matrices to [B, V, 3, 4] world-to-camera."""
    r_c2w = c2w[..., :3, :3]
    t_c2w = c2w[..., :3, 3:4]
    r_w2c = r_c2w.transpose(-1, -2)
    t_w2c = -torch.matmul(r_w2c, t_c2w)
    return torch.cat([r_w2c, t_w2c], dim=-1)


def rotation_matrix_to_quat_xyzw(rot: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices [..., 3, 3] to unit quaternions [..., 4] in xyzw order."""
    orig_shape = rot.shape[:-2]
    m = rot.reshape(-1, 3, 3).float()
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    trace = m00 + m11 + m22

    qx = torch.zeros_like(trace)
    qy = torch.zeros_like(trace)
    qz = torch.zeros_like(trace)
    qw = torch.ones_like(trace)

    c0 = trace > 0
    if c0.any():
        s = torch.sqrt((trace[c0] + 1.0).clamp(min=1e-12)) * 2.0
        qw[c0] = 0.25 * s
        qx[c0] = (m21[c0] - m12[c0]) / s
        qy[c0] = (m02[c0] - m20[c0]) / s
        qz[c0] = (m10[c0] - m01[c0]) / s

    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    if c1.any():
        s = torch.sqrt((1.0 + m00[c1] - m11[c1] - m22[c1]).clamp(min=1e-12)) * 2.0
        qw[c1] = (m21[c1] - m12[c1]) / s
        qx[c1] = 0.25 * s
        qy[c1] = (m01[c1] + m10[c1]) / s
        qz[c1] = (m02[c1] + m20[c1]) / s

    c2 = (~c0) & (~c1) & (m11 >= m22)
    if c2.any():
        s = torch.sqrt((1.0 + m11[c2] - m00[c2] - m22[c2]).clamp(min=1e-12)) * 2.0
        qw[c2] = (m02[c2] - m20[c2]) / s
        qx[c2] = (m01[c2] + m10[c2]) / s
        qy[c2] = 0.25 * s
        qz[c2] = (m12[c2] + m21[c2]) / s

    c3 = (~c0) & (~c1) & (~c2)
    if c3.any():
        s = torch.sqrt((1.0 + m22[c3] - m00[c3] - m11[c3]).clamp(min=1e-12)) * 2.0
        qw[c3] = (m10[c3] - m01[c3]) / s
        qx[c3] = (m02[c3] + m20[c3]) / s
        qy[c3] = (m12[c3] + m21[c3]) / s
        qz[c3] = 0.25 * s

    q = F.normalize(torch.stack([qx, qy, qz, qw], dim=-1), dim=-1)
    return q.reshape(*orig_shape, 4).to(dtype=rot.dtype)


def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2 in xyzw order satisfying R(q1 * q2) = R(q1) R(q2)."""
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return torch.stack([x, y, z, w], dim=-1)


def apply_sim3_to_gaussians(
    gaussians: Gaussians,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> Gaussians:
    """Apply world-space Sim(3) x' = s R x + t to all Gaussian attributes."""
    s = scale.to(device=gaussians.means.device, dtype=gaussians.means.dtype)
    r = rotation.to(device=gaussians.means.device, dtype=gaussians.means.dtype)
    t = translation.to(device=gaussians.means.device, dtype=gaussians.means.dtype)

    means = s[:, None, None] * torch.matmul(gaussians.means, r.transpose(-1, -2)) + t[:, None, :]
    scales = gaussians.scales * s[:, None, None]

    q_rot = rotation_matrix_to_quat_xyzw(r)[:, None, :]
    rotations = F.normalize(quat_mul_xyzw(q_rot, gaussians.rotations), dim=-1)

    r_exp = r[:, None, :, :]
    covariances = (s[:, None, None, None] ** 2) * torch.matmul(
        torch.matmul(r_exp, gaussians.covariances), r_exp.transpose(-1, -2)
    )

    if gaussians.harmonics.shape[-1] > 1:
        harmonics = rotate_gsplat_sh(gaussians.harmonics, r)
    else:
        harmonics = gaussians.harmonics

    return Gaussians(
        means=means,
        covariances=covariances,
        scales=scales,
        rotations=rotations,
        harmonics=harmonics,
        opacities=gaussians.opacities,
    )


def align_native_gaussians_to_context_gt(
    gaussians: Gaussians,
    pred_context_c2w: torch.Tensor,
    gt_context_c2w: torch.Tensor,
) -> tuple[Gaussians, dict[str, float]]:
    """Context-only post-reconstruction Sim(3) alignment for predicted_camera_native eval.

    Fits Sim(3) strictly from predicted context cameras -> GT context cameras
    (zero held-out target RGB, zero target pose fitting) and transforms the
    reconstructed Gaussians into the GT frame. Raises RuntimeError on failure
    instead of silently falling back to unaligned GT cameras.
    """
    src_w2c = c2w_to_w2c(pred_context_c2w.detach().float())
    dst_c2w = gt_context_c2w.detach().float()
    scale, rotation, translation, valid = solve_similarity_transform(src_w2c, dst_c2w)
    if (
        not bool(valid.all())
        or not torch.isfinite(scale).all()
        or not bool((scale > 0).all())
        or not torch.isfinite(rotation).all()
        or not torch.isfinite(translation).all()
    ):
        raise RuntimeError(
            "Context-only Sim(3) alignment failed for predicted_camera_native evaluation"
        )
    aligned = apply_sim3_to_gaussians(gaussians, scale, rotation, translation)
    return aligned, {"sim3_scale": float(scale[0].item())}


def compute_median_aligned_depth_metrics_np(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    min_depth: float = 1e-3,
    max_depth: float = 200.0,
) -> dict[str, float | int | str | None]:
    """Compute per-view median-aligned AbsRel, RMSE, and delta_1.25 on the FULL GT valid domain.

    Never drops a GT-valid view or invalid predicted pixels to inflate accuracy:
    - Every view with >= 16 GT-valid pixels is ALWAYS scored over its entire GT-valid mask.
    - If a GT-valid view has < 16 finite positive predictions (or degenerate median),
      it is flagged as a failed depth view and scored with fallback scale=1.0 and
      ``min_depth`` clamping so catastrophic missing predictions are penalized rather
      than silently dropped.
    - Any failed depth view causes ``depth_status = "failed"`` for the scene.
    """
    pred_arr = np.asarray(pred_depth, dtype=np.float64)
    gt_arr = np.asarray(gt_depth, dtype=np.float64)
    if pred_arr.shape != gt_arr.shape or pred_arr.ndim != 3:
        raise ValueError(
            f"pred_depth and gt_depth must have matching [V, H, W] shapes, "
            f"got {pred_arr.shape} vs {gt_arr.shape}"
        )

    absrels: list[float] = []
    rmses: list[float] = []
    d125s: list[float] = []
    coverages: list[float] = []
    gt_valid_views = 0
    failed_views = 0

    for i in range(pred_arr.shape[0]):
        p = pred_arr[i]
        g = gt_arr[i]
        gt_valid = np.isfinite(g) & (g > min_depth) & (g < max_depth)
        n_gt = int(np.sum(gt_valid))
        if n_gt < 16:
            continue
        gt_valid_views += 1

        pred_valid = gt_valid & np.isfinite(p) & (p > min_depth)
        n_pred = int(np.sum(pred_valid))
        coverage = float(n_pred) / float(n_gt)
        coverages.append(coverage)

        view_failed = False
        if n_pred < 16:
            view_failed = True
            scale = 1.0
        else:
            med_p = float(np.median(p[pred_valid]))
            med_g = float(np.median(g[pred_valid]))
            if not math.isfinite(med_p) or not math.isfinite(med_g) or med_p <= 1e-8 or med_g <= 1e-8:
                view_failed = True
                scale = 1.0
            else:
                scale = med_g / med_p

        if view_failed:
            failed_views += 1

        # Score over the ENTIRE gt_valid domain: scale ONLY valid positive predictions,
        # then clamp invalid/missing predictions to min_depth AFTER alignment so
        # min_depth * scale can never accidentally match GT depth.
        gv = g[gt_valid]
        pv_raw = p[gt_valid]
        pv_is_valid = np.isfinite(pv_raw) & (pv_raw > min_depth)
        pa = np.where(pv_is_valid, pv_raw * scale, float(min_depth))
        absrels.append(float(np.mean(np.abs(pa - gv) / gv)))
        rmses.append(float(np.sqrt(np.mean((pa - gv) ** 2))))
        ratio = np.maximum(pa / gv, gv / pa)
        d125s.append(float(np.mean(ratio < 1.25)))

    if gt_valid_views == 0:
        return {
            "depth_status": "skipped",
            "depth_failure_reason": "no_valid_gt_depth_pixels",
            "depth_gt_valid_views": 0,
            "depth_failed_views": 0,
            "depth_pred_coverage": None,
            "depth_absrel": None,
            "depth_rmse": None,
            "depth_delta_125": None,
        }

    status = "failed" if failed_views > 0 else "ok"
    reason = (
        f"{failed_views}/{gt_valid_views}_views_insufficient_valid_predicted_depth"
        if failed_views > 0
        else None
    )
    return {
        "depth_status": status,
        "depth_failure_reason": reason,
        "depth_gt_valid_views": gt_valid_views,
        "depth_failed_views": failed_views,
        "depth_pred_coverage": float(np.mean(coverages)),
        "depth_absrel": float(np.mean(absrels)),
        "depth_rmse": float(np.mean(rmses)),
        "depth_delta_125": float(np.mean(d125s)),
    }


def compute_median_aligned_depth_metrics(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    min_depth: float = 1e-3,
    max_depth: float = 200.0,
) -> dict[str, float | int | str | None]:
    """Torch wrapper around ``compute_median_aligned_depth_metrics_np``."""
    return compute_median_aligned_depth_metrics_np(
        pred_depth.detach().cpu().numpy(),
        gt_depth.detach().cpu().numpy(),
        min_depth=min_depth,
        max_depth=max_depth,
    )


def summarize_depth_records(
    per_scene_records: list[dict],
    *,
    num_failed_scenes: int,
    depth_unit_scale: float,
) -> dict[str, float | int | bool | str | None]:
    """Aggregate depth records without ever emitting misleading partial averages on unscored failures."""
    depth_absrels: list[float] = []
    depth_rmses: list[float] = []
    depth_d125s: list[float] = []
    depth_coverages: list[float] = []
    num_depth_ok = 0
    num_depth_failed = 0
    num_depth_skipped = 0
    num_depth_unscored_failed = 0

    for rec in per_scene_records:
        d_status = rec.get("depth_status")
        if d_status is None:
            if rec.get("status") == "failed":
                num_depth_failed += 1
                num_depth_unscored_failed += 1
            continue
        if d_status == "skipped":
            num_depth_skipped += 1
            continue
        if d_status == "ok":
            num_depth_ok += 1
        else:
            num_depth_failed += 1
        if rec.get("depth_absrel") is None:
            num_depth_unscored_failed += 1
        else:
            depth_absrels.append(float(rec["depth_absrel"]))
            depth_rmses.append(float(rec["depth_rmse"]))
            depth_d125s.append(float(rec["depth_delta_125"]))
            depth_coverages.append(float(rec["depth_pred_coverage"]))

    incomplete = (
        num_depth_unscored_failed > 0
        or num_depth_skipped > 0
        or num_failed_scenes > 0
    )
    out: dict[str, float | int | bool | str | None] = {
        "depth_unit_scale": float(depth_unit_scale),
        "num_depth_scenes": len(depth_absrels),
        "num_depth_ok_scenes": num_depth_ok,
        "num_depth_failed_scenes": num_depth_failed,
        "num_depth_unscored_failed_scenes": num_depth_unscored_failed,
        "num_depth_skipped_scenes": num_depth_skipped,
        "depth_all_scenes_ok": bool(
            not incomplete and num_depth_failed == 0 and num_depth_ok > 0
        ),
    }
    if incomplete:
        out["depth_aggregate_status"] = "failed_incomplete"
        out["depth_absrel"] = None
        out["depth_rmse"] = None
        out["depth_delta_125"] = None
        out["depth_pred_coverage"] = None
        if depth_absrels:
            out["depth_scored_only_absrel"] = float(np.mean(depth_absrels))
            out["depth_scored_only_rmse"] = float(np.mean(depth_rmses))
            out["depth_scored_only_delta_125"] = float(np.mean(depth_d125s))
            out["depth_scored_only_pred_coverage"] = float(np.mean(depth_coverages))
    elif not depth_absrels:
        out["depth_aggregate_status"] = "no_scored_scenes"
        out["depth_absrel"] = None
        out["depth_rmse"] = None
        out["depth_delta_125"] = None
        out["depth_pred_coverage"] = None
    else:
        out["depth_aggregate_status"] = (
            "failed_scored" if num_depth_failed > 0 else "ok"
        )
        out["depth_absrel"] = float(np.mean(depth_absrels))
        out["depth_rmse"] = float(np.mean(depth_rmses))
        out["depth_delta_125"] = float(np.mean(depth_d125s))
        out["depth_pred_coverage"] = float(np.mean(depth_coverages))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VolSplat 2 on .torch benchmark shards")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to VolSplat 2 .ckpt checkpoint")
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing .torch test shards")
    parser.add_argument("--experiment", type=str, default="volsplat2_dl3dv", help="Hydra experiment config")
    parser.add_argument("--num_views", type=int, default=32, help="Number of context views")
    parser.add_argument("--stride", type=int, default=6, help="Frame stride between context views")
    parser.add_argument("--num_targets", type=int, default=8, help="Number of target novel views per scene")
    parser.add_argument("--height", type=int, default=512, help="Target evaluation height")
    parser.add_argument("--width", type=int, default=960, help="Target evaluation width")
    parser.add_argument(
        "--enc_height",
        type=int,
        default=None,
        help="Optional context encoder input height (defaults to config encoder_input_shape or --height; e.g., 384 for RE10K 256x256)",
    )
    parser.add_argument(
        "--enc_width",
        type=int,
        default=None,
        help="Optional context encoder input width (defaults to config encoder_input_shape or --width; e.g., 384 for RE10K 256x256)",
    )
    parser.add_argument("--pose_free", action="store_true", help="Evaluate in pose-free mode")
    parser.add_argument(
        "--pose_free_mode",
        type=str,
        default="sim3",
        choices=["sim3", "native"],
        help=(
            "Pose-free geometry mode when --pose_free is set: "
            "'sim3' (predicted_camera_sim3, Sim(3)+Huber-IRLS aligned prior to voxelization) or "
            "'native' (predicted_camera_native, context-only unposed reconstruction followed by "
            "post-reconstruction context-only Sim(3) alignment of Gaussians)"
        ),
    )
    parser.add_argument(
        "--lpips_max_dim",
        type=int,
        default=None,
        help=(
            "Maximum image dimension for LPIPS computation (0 = full resolution). "
            "Defaults to the Hydra config's test.lpips_metric_max_dim (512) for parity with training/paper."
        ),
    )
    parser.add_argument(
        "--eval_depth",
        action="store_true",
        help="Evaluate per-view median-aligned AbsRel / RMSE / delta_1.25 on rendered expected depth when GT depth is available",
    )
    parser.add_argument(
        "--depth_unit_scale",
        type=float,
        default=1.0,
        help="Multiplicative unit scale applied to decoded GT depth (e.g., 0.001 for uint16 millimeter depth PNGs)",
    )
    parser.add_argument(
        "--warmup_scenes",
        type=int,
        default=1,
        help="Number of untimed warmup passes on the first valid scene before profiling (0 to disable)",
    )
    parser.add_argument(
        "--save_per_scene_json",
        type=Path,
        default=None,
        help="Optional path to save per-scene status, indices, PSNR/SSIM/LPIPS/#GS/VRAM/FPS/latency (and depth) JSON",
    )
    parser.add_argument("--max_scenes", type=int, default=0, help="Optional cap on evaluated scenes (0 = all)")
    parser.add_argument("--output_json", type=Path, default=None, help="Optional path to save summary JSON")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    return parser.parse_args()


def _reset_cuda_for_scene(device: str, device_is_cuda: bool) -> None:
    """Release cached buffers and reset peak memory stats cleanly before timing a scene."""
    if device_is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def main() -> None:
    args = parse_args()
    os.chdir(REPO_SUBDIR)
    model = load_volsplat2_model(args.checkpoint, experiment=args.experiment, device=args.device)

    lpips_max_dim = (
        int(args.lpips_max_dim)
        if args.lpips_max_dim is not None
        else int(getattr(model.test_cfg, "lpips_metric_max_dim", 512))
    )
    geometry_mode = select_geometry_mode(args.pose_free, args.pose_free_mode)
    if hasattr(model.encoder, "depth_predictor") and hasattr(
        model.encoder.depth_predictor, "geometry_mode"
    ):
        model.encoder.depth_predictor.geometry_mode = geometry_mode

    shards = sorted(args.data_dir.glob("*.torch"))
    if not shards:
        raise FileNotFoundError(f"No .torch shards found in {args.data_dir}")

    device_is_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
    eval_device = canonicalize_device(args.device) if device_is_cuda else torch.device(args.device)
    enc_height, enc_width = resolve_encoder_input_hw(
        args.height,
        args.width,
        args.enc_height,
        args.enc_width,
        getattr(model.encoder.cfg, "encoder_input_shape", None),
    )
    warmup_remaining = max(0, int(args.warmup_scenes)) if device_is_cuda else 0

    # Pre-warm LPIPS VGG weights BEFORE the scene loop using the canonical device key
    # so scene 0 and scenes 1..N measure peak VRAM against the exact same resident baseline.
    get_lpips(eval_device)
    _reset_cuda_for_scene(args.device, device_is_cuda)
    baseline_vram_gib = (
        float(torch.cuda.memory_allocated(eval_device) / (1024**3))
        if device_is_cuda
        else 0.0
    )

    psnrs, ssims, lpipss, gs_counts, fps_list = [], [], [], [], []
    peak_vrams, latencies = [], []
    per_scene_records: list[dict] = []
    num_total = 0
    num_ok = 0
    num_skipped = 0
    num_failed = 0
    stop_eval = False

    def _run_one_pass(
        ci: torch.Tensor,
        cc2w: torch.Tensor,
        cK: torch.Tensor,
        tc2w: torch.Tensor,
        tK: torch.Tensor,
    ):
        if geometry_mode == "predicted_camera_native":
            ctx = {
                "image": ci.unsqueeze(0),
                "extrinsics": None,
                "intrinsics": None,
                "near": None,
                "far": None,
            }
        else:
            ctx = {
                "image": ci.unsqueeze(0),
                "extrinsics": cc2w.unsqueeze(0),
                "intrinsics": cK.unsqueeze(0),
                "near": torch.full((1, ci.shape[0]), 0.5, device=args.device),
                "far": torch.full((1, ci.shape[0]), 200.0, device=args.device),
            }

        with torch.no_grad():
            if device_is_cuda:
                torch.cuda.synchronize(args.device)
            t_enc0 = time.perf_counter()
            enc_out = model.encoder(
                ctx,
                global_step=0,
                deterministic=True,
                pose_free=args.pose_free,
                geometry_mode=geometry_mode,
                return_projection_features=False,
            )
            g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
            active_geo_mode = (
                enc_out.get("geometry_mode", geometry_mode)
                if isinstance(enc_out, dict)
                else geometry_mode
            )
            pred_ctx_c2w = (
                enc_out.get("projection_extrinsics") if isinstance(enc_out, dict) else None
            )
            del enc_out

            align_meta: dict[str, float] = {}
            if active_geo_mode == "predicted_camera_native":
                if pred_ctx_c2w is None:
                    raise RuntimeError(
                        "Encoder did not return projection_extrinsics for predicted_camera_native alignment"
                    )
                g, align_meta = align_native_gaussians_to_context_gt(
                    g, pred_ctx_c2w, cc2w.unsqueeze(0)
                )
            if device_is_cuda:
                torch.cuda.synchronize(args.device)
            enc_latency_s = max(time.perf_counter() - t_enc0, 1e-6)

            if device_is_cuda:
                torch.cuda.synchronize(args.device)
            t0 = time.perf_counter()
            out = model.decoder.forward(
                g,
                tc2w.unsqueeze(0),
                tK.unsqueeze(0),
                torch.full((1, tc2w.shape[0]), 0.5, device=args.device),
                torch.full((1, tc2w.shape[0]), 200.0, device=args.device),
                (args.height, args.width),
                depth_mode="depth" if args.eval_depth else None,
            )
            if device_is_cuda:
                torch.cuda.synchronize(args.device)
            render_dt = max(time.perf_counter() - t0, 1e-6)
            peak_vram_gib = (
                float(torch.cuda.max_memory_allocated(args.device) / (1024**3))
                if device_is_cuda
                else 0.0
            )
            n_gs = int(g.means.shape[1])
            pred_rgb = out.color[0].clamp(0, 1)
            pred_depth = out.depth[0] if out.depth is not None else None
            del g, out, ctx, pred_ctx_c2w

        return (
            pred_rgb,
            pred_depth,
            n_gs,
            active_geo_mode,
            enc_latency_s,
            render_dt,
            peak_vram_gib,
            align_meta,
        )

    def _run_warmup_pass(
        ci: torch.Tensor,
        cc2w: torch.Tensor,
        cK: torch.Tensor,
        tc2w: torch.Tensor,
        tK: torch.Tensor,
    ) -> None:
        """Run one untimed warmup pass and drop all returned tensors immediately."""
        _run_one_pass(ci, cc2w, cK, tc2w, tK)

    for shard in shards:
        for ex in torch.load(shard, map_location="cpu", weights_only=False):
            num_total += 1
            scene_id = str(ex.get("key", f"{shard.stem}_{num_total - 1:04d}"))
            n_frames = len(ex["images"])
            min_required = (args.num_views - 1) * args.stride + 2
            if n_frames < min_required:
                num_skipped += 1
                per_scene_records.append(
                    {
                        "scene_id": scene_id,
                        "shard": shard.name,
                        "num_frames": n_frames,
                        "context_indices": [],
                        "target_indices": [],
                        "geometry_mode": geometry_mode,
                        "status": "skipped",
                        "reason": f"insufficient_frames: {n_frames} < {min_required}",
                    }
                )
                continue

            ctx_i, tgt_i = select_stride_split(n_frames, args.num_views, args.stride, args.num_targets)
            if not tgt_i:
                num_skipped += 1
                per_scene_records.append(
                    {
                        "scene_id": scene_id,
                        "shard": shard.name,
                        "num_frames": n_frames,
                        "context_indices": ctx_i,
                        "target_indices": tgt_i,
                        "geometry_mode": geometry_mode,
                        "status": "skipped",
                        "reason": "no_target_views_available",
                    }
                )
                continue

            ci = cc2w = cK = ti = tc2w = tK = gt_tgt_depth = pred = pred_depth = None
            try:
                ci, cc2w, cK, _, _ = decode_views_and_depths(
                    ex, ctx_i, (enc_height, enc_width), args.device, load_depth=False
                )
                ti, tc2w, tK, gt_tgt_depth, depth_unit_note = decode_views_and_depths(
                    ex,
                    tgt_i,
                    (args.height, args.width),
                    args.device,
                    load_depth=args.eval_depth,
                    depth_unit_scale=args.depth_unit_scale,
                )

                while warmup_remaining > 0:
                    _reset_cuda_for_scene(args.device, device_is_cuda)
                    _run_warmup_pass(ci, cc2w, cK, tc2w, tK)
                    warmup_remaining -= 1

                _reset_cuda_for_scene(args.device, device_is_cuda)
                (
                    pred,
                    pred_depth,
                    scene_n_gs,
                    active_geo_mode,
                    enc_latency_s,
                    render_dt,
                    peak_vram_gib,
                    align_meta,
                ) = _run_one_pass(ci, cc2w, cK, tc2w, tK)

                scene_psnr = float(compute_psnr(ti, pred).mean().item())
                scene_ssim = float(compute_ssim(ti, pred).mean().item())
                scene_lpips = float(compute_lpips(ti, pred, max_dim=lpips_max_dim).mean().item())
                scene_n_gs_m = float(scene_n_gs) / 1e6
                scene_fps = float(len(tgt_i) / render_dt)

                psnrs.append(scene_psnr)
                ssims.append(scene_ssim)
                lpipss.append(scene_lpips)
                gs_counts.append(scene_n_gs_m)
                fps_list.append(scene_fps)
                peak_vrams.append(peak_vram_gib)
                latencies.append(enc_latency_s)

                record: dict = {
                    "scene_id": scene_id,
                    "shard": shard.name,
                    "num_frames": n_frames,
                    "context_indices": ctx_i,
                    "target_indices": tgt_i,
                    "geometry_mode": active_geo_mode,
                    "lpips_max_dim": lpips_max_dim,
                    "status": "ok",
                    "reason": None,
                    "psnr": scene_psnr,
                    "ssim": scene_ssim,
                    "lpips": scene_lpips,
                    "num_gs": scene_n_gs,
                    "num_gs_m": scene_n_gs_m,
                    "peak_vram_gib": peak_vram_gib,
                    "render_fps": scene_fps,
                    "inference_latency_s": enc_latency_s,
                }
                if align_meta:
                    record.update(align_meta)
                if args.eval_depth:
                    if gt_tgt_depth is None:
                        record["depth_status"] = "skipped"
                        record["depth_failure_reason"] = "gt_depth_not_in_shard"
                    elif pred_depth is None:
                        record["depth_status"] = "failed"
                        record["depth_failure_reason"] = "decoder_returned_no_depth"
                    else:
                        d_metrics = compute_median_aligned_depth_metrics(pred_depth, gt_tgt_depth)
                        record.update(d_metrics)
                        if depth_unit_note is not None:
                            record["depth_unit_note"] = depth_unit_note
                per_scene_records.append(record)
                num_ok += 1
            except Exception as exc:
                num_failed += 1
                failed_rec: dict = {
                    "scene_id": scene_id,
                    "shard": shard.name,
                    "num_frames": n_frames,
                    "context_indices": ctx_i,
                    "target_indices": tgt_i,
                    "geometry_mode": geometry_mode,
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                if args.eval_depth:
                    failed_rec["depth_status"] = "failed"
                    failed_rec["depth_failure_reason"] = f"scene_failed: {type(exc).__name__}: {exc}"
                per_scene_records.append(failed_rec)
            finally:
                ci = cc2w = cK = ti = tc2w = tK = gt_tgt_depth = pred = pred_depth = None
                if device_is_cuda:
                    gc.collect()
                    torch.cuda.empty_cache()

            if args.max_scenes > 0 and num_ok >= args.max_scenes:
                stop_eval = True
                break
        if stop_eval:
            break

    summary: dict = {
        "num_total_scenes": num_total,
        "num_scenes": num_ok,
        "num_skipped_scenes": num_skipped,
        "num_failed_scenes": num_failed,
        "num_views": args.num_views,
        "stride": args.stride,
        "num_targets": args.num_targets,
        "resolution": [args.height, args.width],
        "encoder_resolution": [enc_height, enc_width],
        "pose_free": args.pose_free,
        "pose_free_mode": args.pose_free_mode if args.pose_free else None,
        "geometry_mode": geometry_mode,
        "lpips_max_dim": lpips_max_dim,
        "warmup_scenes": args.warmup_scenes if device_is_cuda else 0,
        "baseline_vram_gib": baseline_vram_gib,
        "psnr": float(np.mean(psnrs)) if num_ok > 0 else None,
        "ssim": float(np.mean(ssims)) if num_ok > 0 else None,
        "lpips": float(np.mean(lpipss)) if num_ok > 0 else None,
        "num_gs_m": float(np.mean(gs_counts)) if num_ok > 0 else None,
        "peak_vram_gib": float(np.mean(peak_vrams)) if num_ok > 0 else None,
        "render_fps": float(np.mean(fps_list)) if num_ok > 0 else None,
        "inference_latency_s": float(np.mean(latencies)) if num_ok > 0 else None,
    }
    if args.eval_depth:
        summary.update(
            summarize_depth_records(
                per_scene_records,
                num_failed_scenes=num_failed,
                depth_unit_scale=args.depth_unit_scale,
            )
        )

    if args.save_per_scene_json is not None:
        args.save_per_scene_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_per_scene_json.write_text(
            json.dumps({"summary": summary, "scenes": per_scene_records}, indent=2)
        )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2))

    if num_ok == 0:
        raise RuntimeError(
            f"No scenes evaluated successfully (total={num_total}, skipped={num_skipped}, failed={num_failed})."
        )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
