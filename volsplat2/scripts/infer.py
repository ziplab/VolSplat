#!/usr/bin/env python3
"""
VolSplat 2 inference script for multi-view feed-forward 3D Gaussian Splatting.

Supports both pose-free multi-view inference from a directory of RGB images
(via ``--pose_free``, using ``predicted_camera_native`` with no GT cameras) and
posed inference with explicit per-view cameras (via ``--cameras_json``).
Exports 3D Gaussians (.ply) and rendered view images.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_SUBDIR = Path(__file__).resolve().parents[1]
if str(REPO_SUBDIR) not in sys.path:
    sys.path.insert(0, str(REPO_SUBDIR))

from hydra import compose, initialize_config_dir
from src.config import load_typed_root_config
from src.dataset.shims.crop_shim import center_crop
from src.loss import get_losses
from src.misc.gsplat_sh import rotate_gsplat_sh_np
from src.model.decoder import get_decoder
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper
from src.model.ply_export import export_ply


def load_volsplat2_model(
    checkpoint_path: str | Path,
    experiment: str = "volsplat2_dl3dv",
    device: str = "cuda",
) -> ModelWrapper:
    """Build VolSplat 2 from Hydra config and load inference checkpoint strictly."""
    cfg_dir = str((REPO_SUBDIR / "config").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                f"+experiment={experiment}",
                "checkpointing.pretrained_vggt=null",
                "checkpointing.pretrained_model=null",
                "checkpointing.load=null",
                "wandb.mode=disabled",
            ],
        )
    cfg = load_typed_root_config(cfg_dict)
    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    losses = get_losses(cfg.loss)
    wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        decoder,
        losses,
        step_tracker=None,
    )

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    missing, unexpected = wrapper.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={len(missing)}, unexpected={len(unexpected)}"
        )
    return wrapper.to(device).eval()


def rescale_and_crop_views(
    images: torch.Tensor,
    intrinsics: torch.Tensor,
    shape: tuple[int, int],
    depths: torch.Tensor | None = None,
):
    """Aspect-preserving rescale + center crop matching ``crop_shim.rescale_and_crop``.

    Unlike bare ``center_crop``, this handles arbitrary input resolutions (larger
    or smaller than ``shape``) and applies the exact same scaled geometry and crop
    offsets to RGB, normalized intrinsics, and optional depth maps (nearest-neighbor
    for depth to avoid interpolating across invalid/zero depth boundaries).
    """
    *batch, c, h_in, w_in = images.shape
    h_out, w_out = shape
    scale_factor = max(h_out / float(h_in), w_out / float(w_in))
    h_scaled = max(h_out, int(round(h_in * scale_factor)))
    w_scaled = max(w_out, int(round(w_in * scale_factor)))

    if (h_scaled, w_scaled) != (h_in, w_in):
        flat_imgs = images.reshape(-1, c, h_in, w_in)
        resized = F.interpolate(
            flat_imgs,
            size=(h_scaled, w_scaled),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        images = resized.reshape(*batch, c, h_scaled, w_scaled)
        if depths is not None:
            flat_d = depths.reshape(-1, 1, h_in, w_in)
            depths = F.interpolate(
                flat_d,
                size=(h_scaled, w_scaled),
                mode="nearest",
            ).reshape(*batch, h_scaled, w_scaled)

    return center_crop(images, intrinsics, shape, depths=depths)


def load_cameras_json(
    cameras_json: Path,
    selected_indices: list[int],
    total_images: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load explicit posed cameras (c2w extrinsics [V, 4, 4] and normalized K [V, 3, 3]).

    Accepts camera lists matching either the full image directory (``total_images``,
    subsampled with ``selected_indices``) or the already-selected view count.
    """
    data = json.loads(cameras_json.read_text(encoding="utf-8"))
    if "extrinsics" not in data or "intrinsics" not in data:
        raise ValueError(
            f"{cameras_json} must contain 'extrinsics' ([V, 4, 4] c2w) and 'intrinsics' ([V, 3, 3] normalized)"
        )
    c2w = torch.as_tensor(data["extrinsics"], dtype=torch.float32)
    K = torch.as_tensor(data["intrinsics"], dtype=torch.float32)
    n_sel = len(selected_indices)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4):
        raise ValueError(f"Expected extrinsics shape [V, 4, 4], got {tuple(c2w.shape)}")
    if K.ndim != 3 or K.shape[1:] != (3, 3):
        raise ValueError(f"Expected intrinsics shape [V, 3, 3], got {tuple(K.shape)}")
    if c2w.shape[0] != K.shape[0]:
        raise ValueError(
            f"extrinsics count ({c2w.shape[0]}) != intrinsics count ({K.shape[0]}) in {cameras_json}"
        )
    if c2w.shape[0] == total_images and total_images != n_sel:
        idx_t = torch.as_tensor(selected_indices, dtype=torch.long)
        c2w = c2w[idx_t]
        K = K[idx_t]
    elif c2w.shape[0] != n_sel:
        raise ValueError(
            f"Expected {n_sel} (selected) or {total_images} (full dir) cameras in {cameras_json}, "
            f"got {c2w.shape[0]}"
        )
    if not torch.isfinite(c2w).all() or not torch.isfinite(K).all():
        raise ValueError(f"Non-finite camera values found in {cameras_json}")
    return c2w, K


def select_image_paths(
    image_dir: Path,
    max_views: int | None = None,
) -> tuple[list[Path], list[int], int]:
    """Return (selected_paths, selected_indices, total_images) for sorted RGB files."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    all_paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    if not all_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    total_images = len(all_paths)
    if max_views is not None and total_images > max_views:
        idxs = np.linspace(0, total_images - 1, max_views).round().astype(int).tolist()
        paths = [all_paths[i] for i in idxs]
    else:
        idxs = list(range(total_images))
        paths = all_paths
    return paths, idxs, total_images


def load_images_from_dir(
    image_dir: Path,
    height: int,
    width: int,
    max_views: int | None = None,
    intrinsics: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[Path]]:
    """Load sorted RGB images and apply unified rescale-and-crop with intrinsics adjustment."""
    paths, _, _ = select_image_paths(image_dir, max_views=max_views)

    V = len(paths)
    if intrinsics is None:
        K = torch.zeros((V, 3, 3), dtype=torch.float32)
        K[:, 0, 0] = 0.85
        K[:, 1, 1] = 0.85 * (width / float(height))
        K[:, 0, 2] = 0.5
        K[:, 1, 2] = 0.5
        K[:, 2, 2] = 1.0
    else:
        if intrinsics.shape != (V, 3, 3):
            raise ValueError(
                f"intrinsics shape {tuple(intrinsics.shape)} does not match {V} selected images"
            )
        K = intrinsics.clone().float()

    cropped_imgs: list[torch.Tensor] = []
    cropped_Ks: list[torch.Tensor] = []
    for idx, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        img_c, k_c = rescale_and_crop_views(img_t, K[idx : idx + 1], (height, width))
        cropped_imgs.append(img_c[0])
        cropped_Ks.append(k_c[0])

    return torch.stack(cropped_imgs, dim=0), torch.stack(cropped_Ks, dim=0), paths


def _cov_to_scales_rotations_xyzw(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose symmetric 3x3 covariances [N, 3, 3] into (scales [N, 3], rotations_xyzw [N, 4])."""
    sym = 0.5 * (cov.float() + cov.float().transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    det_neg = torch.det(eigvecs) < 0
    if det_neg.any():
        eigvecs = eigvecs.clone()
        eigvecs[det_neg, :, 0] *= -1
    scales = eigvals.clamp(min=1e-10).sqrt()
    m00, m01, m02 = eigvecs[:, 0, 0], eigvecs[:, 0, 1], eigvecs[:, 0, 2]
    m10, m11, m12 = eigvecs[:, 1, 0], eigvecs[:, 1, 1], eigvecs[:, 1, 2]
    m20, m21, m22 = eigvecs[:, 2, 0], eigvecs[:, 2, 1], eigvecs[:, 2, 2]
    trace = m00 + m11 + m22

    # Shepperd's method for numerically stable rotation matrix -> xyzw quaternion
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

    quats = torch.nn.functional.normalize(torch.stack([qx, qy, qz, qw], dim=-1), dim=-1)
    return scales, quats


def _rotmat_to_quat_xyzw_np(rot: np.ndarray) -> np.ndarray:
    """Pure-NumPy batch [N, 3, 3] rotation matrices -> normalized xyzw quaternions [N, 4]."""
    m = np.asarray(rot, dtype=np.float64).reshape(-1, 3, 3)
    n = m.shape[0]
    out = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        r = m[i]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = np.sqrt(max(tr + 1.0, 1e-12)) * 2.0
            qw = 0.25 * s
            qx = (r[2, 1] - r[1, 2]) / s
            qy = (r[0, 2] - r[2, 0]) / s
            qz = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
            s = np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12)) * 2.0
            qw = (r[2, 1] - r[1, 2]) / s
            qx = 0.25 * s
            qy = (r[0, 1] + r[1, 0]) / s
            qz = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] >= r[2, 2]:
            s = np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12)) * 2.0
            qw = (r[0, 2] - r[2, 0]) / s
            qx = (r[0, 1] + r[1, 0]) / s
            qy = 0.25 * s
            qz = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12)) * 2.0
            qw = (r[1, 0] - r[0, 1]) / s
            qx = (r[0, 2] + r[2, 0]) / s
            qy = (r[1, 2] + r[2, 1]) / s
            qz = 0.25 * s
        q = np.array([qx, qy, qz, qw], dtype=np.float64)
        out[i] = q / max(np.linalg.norm(q), 1e-12)
    return out


def _quat_xyzw_to_rotmat_np(q_xyzw: np.ndarray) -> np.ndarray:
    """Pure-NumPy [N, 4] xyzw quaternions -> [N, 3, 3] rotation matrices."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[:, 0, 1] = 2.0 * (x * y - z * w)
    r[:, 0, 2] = 2.0 * (x * z + y * w)
    r[:, 1, 0] = 2.0 * (x * y + z * w)
    r[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[:, 1, 2] = 2.0 * (y * z - x * w)
    r[:, 2, 0] = 2.0 * (x * z - y * w)
    r[:, 2, 1] = 2.0 * (y * z + x * w)
    r[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


def verify_ply_roundtrip_np(
    ply_path: Path | str | object,
    *,
    extrinsics: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    rotations_xyzw: np.ndarray,
    harmonics: np.ndarray,
    opacities: np.ndarray,
    atol: float = 1e-4,
) -> dict[str, float]:
    """Decode exported PLY (file path or binary stream) and verify lossless numerical round-trip."""
    from plyfile import PlyData

    if isinstance(ply_path, (str, Path)):
        p = Path(ply_path)
        if not p.exists() or p.stat().st_size == 0:
            raise RuntimeError(f"Exported PLY missing or empty: {p}")
        ply = PlyData.read(str(p))
    elif hasattr(ply_path, "read"):
        if hasattr(ply_path, "seek"):
            ply_path.seek(0)
        ply = PlyData.read(ply_path)
    else:
        raise TypeError(f"Unsupported ply_path type: {type(ply_path)!r}")
    v = ply["vertex"].data
    n_expected = int(means.shape[0])
    if len(v) != n_expected:
        raise RuntimeError(
            f"PLY vertex count mismatch at {ply_path}: got {len(v)}, expected {n_expected}"
        )

    view_rot = np.linalg.inv(np.asarray(extrinsics, dtype=np.float64)[:3, :3])
    ref_xyz = np.asarray(means, dtype=np.float64) @ view_rot.T
    ref_op = np.clip(np.asarray(opacities, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ref_sc = np.clip(np.asarray(scales, dtype=np.float64), 1e-8, None)

    ref_rot_mats = view_rot[None, :, :] @ _quat_xyzw_to_rotmat_np(rotations_xyzw)
    ref_q_xyzw = _rotmat_to_quat_xyzw_np(ref_rot_mats)
    ref_q_wxyz = np.concatenate([ref_q_xyzw[:, 3:4], ref_q_xyzw[:, :3]], axis=-1)

    ref_sh_rot = rotate_gsplat_sh_np(np.asarray(harmonics, dtype=np.float64), view_rot)
    d_sh = int(ref_sh_rot.shape[-1])
    num_rest = 3 * max(0, d_sh - 1)
    ref_dc = ref_sh_rot[:, :, 0]
    ref_rest = ref_sh_rot[:, :, 1:].reshape(n_expected, num_rest) if num_rest > 0 else np.empty((n_expected, 0))

    dec_xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float64)
    dec_op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    dec_sc = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float64))
    dec_rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float64)
    dec_rot /= np.clip(np.linalg.norm(dec_rot, axis=-1, keepdims=True), 1e-12, None)
    dec_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float64)

    for name, arr in [
        ("xyz", dec_xyz),
        ("opacity", dec_op),
        ("scales", dec_sc),
        ("rot", dec_rot),
        ("f_dc", dec_dc),
    ]:
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values decoded in PLY field {name!r} at {ply_path}")

    err_xyz = float(np.max(np.abs(dec_xyz - ref_xyz)))
    err_op = float(np.max(np.abs(dec_op - ref_op)))
    err_sc = float(np.max(np.abs(dec_sc - ref_sc) / np.maximum(ref_sc, 1.0)))
    q_err_pos = np.max(np.abs(dec_rot - ref_q_wxyz), axis=-1)
    q_err_neg = np.max(np.abs(dec_rot + ref_q_wxyz), axis=-1)
    err_rot = float(np.max(np.minimum(q_err_pos, q_err_neg)))
    err_dc = float(np.max(np.abs(dec_dc - ref_dc)))

    err_rest = 0.0
    if num_rest > 0:
        missing_rest = [f"f_rest_{i}" for i in range(num_rest) if f"f_rest_{i}" not in v.dtype.names]
        if missing_rest:
            raise RuntimeError(
                f"Exported PLY missing {len(missing_rest)} f_rest SH properties (first: {missing_rest[0]})"
            )
        dec_rest = np.stack([v[f"f_rest_{i}"] for i in range(num_rest)], axis=-1).astype(np.float64)
        if not np.isfinite(dec_rest).all():
            raise RuntimeError(f"Non-finite values decoded in PLY field 'f_rest' at {ply_path}")
        err_rest = float(np.max(np.abs(dec_rest - ref_rest)))

    errors = {
        "xyz": err_xyz,
        "opacity": err_op,
        "scales": err_sc,
        "rotations": err_rot,
        "f_dc": err_dc,
        "f_rest": err_rest,
    }
    bad = {k: val for k, val in errors.items() if val > atol}
    if bad:
        raise RuntimeError(f"PLY round-trip numerical error exceeded {atol}: {bad}")
    return errors


def verify_ply_roundtrip(
    ply_path: Path,
    *,
    extrinsics: torch.Tensor,
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations_xyzw: torch.Tensor,
    harmonics: torch.Tensor,
    opacities: torch.Tensor,
    atol: float = 1e-4,
) -> dict[str, float]:
    """Torch wrapper around ``verify_ply_roundtrip_np``."""
    return verify_ply_roundtrip_np(
        ply_path,
        extrinsics=extrinsics.detach().cpu().numpy(),
        means=means.detach().cpu().numpy(),
        scales=scales.detach().cpu().numpy(),
        rotations_xyzw=rotations_xyzw.detach().cpu().numpy(),
        harmonics=harmonics.detach().cpu().numpy(),
        opacities=opacities.detach().cpu().numpy(),
        atol=atol,
    )


def resolve_encoder_input_hw(
    height: int,
    width: int,
    enc_height: int | None = None,
    enc_width: int | None = None,
    cfg_encoder_input_shape: list[int] | tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve encoder input (H, W): explicit --enc_height/--enc_width > config > target (H, W)."""
    if (enc_height is None) != (enc_width is None):
        raise ValueError("Specify both --enc_height and --enc_width together, or omit both.")
    if enc_height is not None and enc_width is not None:
        return int(enc_height), int(enc_width)
    if cfg_encoder_input_shape is not None:
        if len(cfg_encoder_input_shape) != 2:
            raise ValueError(
                f"encoder_input_shape must have 2 elements [H, W], got {cfg_encoder_input_shape!r}"
            )
        return int(cfg_encoder_input_shape[0]), int(cfg_encoder_input_shape[1])
    return int(height), int(width)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VolSplat 2 multi-view 3DGS inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to VolSplat 2 .ckpt file")
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory of input multi-view RGB images")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/infer"), help="Output directory")
    parser.add_argument("--experiment", type=str, default="volsplat2_dl3dv", help="Hydra experiment config name")
    parser.add_argument("--height", type=int, default=512, help="Target render height")
    parser.add_argument("--width", type=int, default=960, help="Target render width")
    parser.add_argument(
        "--enc_height",
        type=int,
        default=None,
        help="Optional context encoder input height (defaults to config encoder_input_shape or --height)",
    )
    parser.add_argument(
        "--enc_width",
        type=int,
        default=None,
        help="Optional context encoder input width (defaults to config encoder_input_shape or --width)",
    )
    parser.add_argument("--num_views", type=int, default=16, help="Maximum number of input views")
    parser.add_argument("--pose_free", action="store_true", help="Run in truly unposed mode (predicted_camera_native)")
    parser.add_argument(
        "--cameras_json",
        type=Path,
        default=None,
        help="Required for posed mode: JSON with 'extrinsics' ([V,4,4] c2w) and 'intrinsics' ([V,3,3] normalized)",
    )
    parser.add_argument("--export_ply", action="store_true", help="Export reconstructed 3D Gaussians to scene.ply")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    return parser.parse_args()


def validate_infer_mode_args(pose_free: bool, cameras_json: Path | None) -> None:
    """Reject posed folder inference without explicit cameras instead of using identity poses."""
    if not pose_free and cameras_json is None:
        raise ValueError(
            "Posed inference requires --cameras_json with explicit per-view extrinsics/intrinsics; "
            "pass --pose_free for unposed image folders instead of silently using identity poses."
        )


def main() -> None:
    args = parse_args()
    validate_infer_mode_args(args.pose_free, args.cameras_json)
    os.chdir(REPO_SUBDIR)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_volsplat2_model(args.checkpoint, experiment=args.experiment, device=args.device)
    enc_h, enc_w = resolve_encoder_input_hw(
        args.height,
        args.width,
        args.enc_height,
        args.enc_width,
        getattr(model.encoder.cfg, "encoder_input_shape", None),
    )

    if args.pose_free:
        imgs, _, _ = load_images_from_dir(
            args.input_dir, enc_h, enc_w, max_views=args.num_views
        )
        V = imgs.shape[0]
        geometry_mode = "predicted_camera_native"
        if hasattr(model.encoder, "depth_predictor") and hasattr(
            model.encoder.depth_predictor, "geometry_mode"
        ):
            model.encoder.depth_predictor.geometry_mode = geometry_mode
        context = {
            "image": imgs.unsqueeze(0).to(args.device),
            "extrinsics": None,
            "intrinsics": None,
            "near": None,
            "far": None,
        }
        render_near = torch.full((1, V), 0.01, device=args.device)
        render_far = torch.full((1, V), 200.0, device=args.device)
        c2w_fallback = None
        K_fallback = None
    else:
        assert args.cameras_json is not None
        _, sel_idxs, total_imgs = select_image_paths(args.input_dir, max_views=args.num_views)
        c2w_raw, K_raw = load_cameras_json(
            args.cameras_json, selected_indices=sel_idxs, total_images=total_imgs
        )
        imgs, K_adj, _ = load_images_from_dir(
            args.input_dir,
            enc_h,
            enc_w,
            max_views=args.num_views,
            intrinsics=K_raw,
        )
        V = imgs.shape[0]
        geometry_mode = "dataset_camera_scaled_depth"
        if hasattr(model.encoder, "depth_predictor") and hasattr(
            model.encoder.depth_predictor, "geometry_mode"
        ):
            model.encoder.depth_predictor.geometry_mode = geometry_mode
        c2w_fallback = c2w_raw.unsqueeze(0).to(args.device)
        K_fallback = K_adj.unsqueeze(0).to(args.device)
        context = {
            "image": imgs.unsqueeze(0).to(args.device),
            "extrinsics": c2w_fallback,
            "intrinsics": K_fallback,
            "near": torch.full((1, V), 0.5, device=args.device),
            "far": torch.full((1, V), 200.0, device=args.device),
        }
        render_near = context["near"]
        render_far = context["far"]

    with torch.no_grad():
        enc_out = model.encoder(
            context,
            global_step=0,
            deterministic=True,
            pose_free=args.pose_free,
            geometry_mode=geometry_mode,
            return_projection_features=False,
        )

        gaussians = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
        active_geo_mode = (
            enc_out.get("geometry_mode", geometry_mode)
            if isinstance(enc_out, dict)
            else geometry_mode
        )
        render_c2w = (
            enc_out["projection_extrinsics"]
            if isinstance(enc_out, dict) and enc_out.get("projection_extrinsics") is not None
            else c2w_fallback
        )
        render_K = (
            enc_out["projection_intrinsics"]
            if isinstance(enc_out, dict) and enc_out.get("projection_intrinsics") is not None
            else K_fallback
        )
        if render_c2w is None or render_K is None:
            raise RuntimeError(
                f"Encoder did not return projection_extrinsics/projection_intrinsics in geometry_mode={active_geo_mode!r}"
            )
        rendered = model.decoder.forward(
            gaussians,
            render_c2w,
            render_K,
            render_near,
            render_far,
            (args.height, args.width),
        )

    n_gs = int(gaussians.means.shape[1])
    print(
        f"[VolSplat 2] Reconstructed {n_gs:,} active 3D Gaussians from {V} views "
        f"(geometry_mode={active_geo_mode})."
    )

    render_dir = args.output_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    for i in range(V):
        rgb = (rendered.color[0, i].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        Image.fromarray(rgb).save(render_dir / f"view_{i:03d}.png")

    if args.export_ply:
        ply_path = args.output_dir / "scene.ply"
        scales = getattr(gaussians, "scales", None)
        rotations = getattr(gaussians, "rotations", None)
        if scales is None or rotations is None:
            scales_0, rotations_0 = _cov_to_scales_rotations_xyzw(gaussians.covariances[0])
        else:
            scales_0, rotations_0 = scales[0], rotations[0]
        export_ply(
            render_c2w[0, 0],
            gaussians.means[0],
            scales_0,
            rotations_0,
            gaussians.harmonics[0],
            gaussians.opacities[0],
            ply_path,
        )
        verify_ply_roundtrip(
            ply_path,
            extrinsics=render_c2w[0, 0],
            means=gaussians.means[0],
            scales=scales_0,
            rotations_xyzw=rotations_0,
            harmonics=gaussians.harmonics[0],
            opacities=gaussians.opacities[0],
        )
        print(f"[VolSplat 2] Exported and verified {n_gs:,} 3D Gaussians at {ply_path}")


if __name__ == "__main__":
    main()
