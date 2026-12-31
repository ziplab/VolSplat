#!/usr/bin/env python3
"""
VolSplat 2 inference script for multi-view feed-forward 3D Gaussian Splatting.

Supports both posed and pose-free multi-view inputs from a directory of RGB images
(or a preprocessed .torch scene shard) and exports 3D Gaussians (.ply) plus
rendered novel-view images.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_SUBDIR = Path(__file__).resolve().parents[1]
if str(REPO_SUBDIR) not in sys.path:
    sys.path.insert(0, str(REPO_SUBDIR))

from hydra import compose, initialize_config_dir
from src.config import load_typed_root_config
from src.dataset.shims.crop_shim import center_crop
from src.loss import get_losses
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


def load_images_from_dir(
    image_dir: Path,
    height: int,
    width: int,
    max_views: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load sorted RGB images and return (images [V, 3, H, W], default normalized K [V, 3, 3])."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    if max_views is not None and len(paths) > max_views:
        idxs = np.linspace(0, len(paths) - 1, max_views).round().astype(int)
        paths = [paths[i] for i in idxs]

    tensors = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    raw = torch.stack(tensors, dim=0)

    # Neutral default intrinsics (ignored in pose-free mode, used as placeholder if unposed)
    V = raw.shape[0]
    K = torch.zeros((V, 3, 3), dtype=torch.float32)
    K[:, 0, 0] = 0.85
    K[:, 1, 1] = 0.85 * (width / float(height))
    K[:, 0, 2] = 0.5
    K[:, 1, 2] = 0.5
    K[:, 2, 2] = 1.0
    imgs, K_adj = center_crop(raw, K, (height, width), None)
    return imgs, K_adj


def _cov_to_scales_rotations(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose symmetric 3x3 covariances [N, 3, 3] into (scales [N, 3], rotations_wxyz [N, 4])."""
    sym = 0.5 * (cov.float() + cov.float().transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym)
    det_neg = torch.det(eigvecs) < 0
    if det_neg.any():
        eigvecs = eigvecs.clone()
        eigvecs[det_neg, :, 0] *= -1
    scales = eigvals.clamp(min=1e-10).sqrt()
    tr = eigvecs[:, 0, 0] + eigvecs[:, 1, 1] + eigvecs[:, 2, 2]
    qw = torch.sqrt((tr + 1.0).clamp(min=1e-8)) * 0.5
    qx = (eigvecs[:, 2, 1] - eigvecs[:, 1, 2]) / (4.0 * qw + 1e-8)
    qy = (eigvecs[:, 0, 2] - eigvecs[:, 2, 0]) / (4.0 * qw + 1e-8)
    qz = (eigvecs[:, 1, 0] - eigvecs[:, 0, 1]) / (4.0 * qw + 1e-8)
    quats = torch.nn.functional.normalize(torch.stack([qw, qx, qy, qz], dim=-1), dim=-1)
    return scales, quats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VolSplat 2 multi-view 3DGS inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to VolSplat 2 .ckpt file")
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory of input multi-view RGB images")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/infer"), help="Output directory")
    parser.add_argument("--experiment", type=str, default="volsplat2_dl3dv", help="Hydra experiment config name")
    parser.add_argument("--height", type=int, default=512, help="Target input height")
    parser.add_argument("--width", type=int, default=960, help="Target input width")
    parser.add_argument("--num_views", type=int, default=16, help="Maximum number of input views")
    parser.add_argument("--pose_free", action="store_true", help="Run in pose-free mode (predict cameras online)")
    parser.add_argument("--export_ply", action="store_true", help="Export reconstructed 3D Gaussians to scene.ply")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_SUBDIR)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_volsplat2_model(args.checkpoint, experiment=args.experiment, device=args.device)
    imgs, K = load_images_from_dir(args.input_dir, args.height, args.width, max_views=args.num_views)
    V = imgs.shape[0]
    c2w = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(V, 1, 1)

    context = {
        "image": imgs.unsqueeze(0).to(args.device),
        "extrinsics": c2w.unsqueeze(0).to(args.device),
        "intrinsics": K.unsqueeze(0).to(args.device),
        "near": torch.full((1, V), 0.5, device=args.device),
        "far": torch.full((1, V), 200.0, device=args.device),
    }

    with torch.no_grad():
        if args.pose_free:
            prev_prob = getattr(model.encoder.cfg, "pose_free_prob", 0.0)
            model.encoder.cfg.pose_free_prob = 1.0
            enc_out = model.encoder(context, global_step=0, deterministic=True)
            model.encoder.cfg.pose_free_prob = prev_prob
        else:
            enc_out = model.encoder(context, global_step=0, deterministic=True)

        gaussians = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out
        render_c2w = (
            enc_out["pred_extrinsics"]
            if isinstance(enc_out, dict) and "pred_extrinsics" in enc_out and enc_out["pred_extrinsics"] is not None
            else context["extrinsics"]
        )
        render_K = (
            enc_out["pred_intrinsics"]
            if isinstance(enc_out, dict) and "pred_intrinsics" in enc_out and enc_out["pred_intrinsics"] is not None
            else context["intrinsics"]
        )
        rendered = model.decoder.forward(
            gaussians,
            render_c2w,
            render_K,
            context["near"],
            context["far"],
            (args.height, args.width),
        )

    n_gs = int(gaussians.means.shape[1])
    print(f"[VolSplat 2] Reconstructed {n_gs:,} active 3D Gaussians from {V} views.")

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
            scales_0, rotations_0 = _cov_to_scales_rotations(gaussians.covariances[0])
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
        print(f"[VolSplat 2] Exported 3D Gaussians to {ply_path}")


if __name__ == "__main__":
    main()
