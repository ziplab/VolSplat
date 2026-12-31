#!/usr/bin/env python3
"""
VolSplat 2 benchmark evaluation script for multi-view novel view synthesis.

Evaluates preprocessed .torch dataset shards (DL3DV, RealEstate10K, ACID, ScanNet)
across configurable input view counts (e.g., 16, 32, 64, 128 views) in posed or
pose-free mode and reports PSNR, SSIM, LPIPS, active Gaussian count, and FPS.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_SUBDIR = Path(__file__).resolve().parents[1]
if str(REPO_SUBDIR) not in sys.path:
    sys.path.insert(0, str(REPO_SUBDIR))

from scripts.infer import load_volsplat2_model
from src.dataset.shims.crop_shim import center_crop
from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim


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


def decode_views(
    example: dict,
    indices: list[int],
    hw: tuple[int, int],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c2w, K = parse_cameras(example["cameras"])
    imgs = []
    for idx in indices:
        raw = example["images"][idx]
        buf = raw.numpy().tobytes() if isinstance(raw, torch.Tensor) else bytes(raw)
        im = Image.open(io.BytesIO(buf)).convert("RGB")
        imgs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
    stacked = torch.stack(imgs, dim=0)
    cropped, K_adj = center_crop(stacked, K[indices], hw, None)
    return cropped.to(device), c2w[indices].to(device), K_adj.to(device)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VolSplat 2 on .torch benchmark shards")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to VolSplat 2 .ckpt checkpoint")
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing .torch test shards")
    parser.add_argument("--experiment", type=str, default="volsplat2_dl3dv", help="Hydra experiment config")
    parser.add_argument("--num_views", type=int, default=32, help="Number of context views")
    parser.add_argument("--stride", type=int, default=6, help="Frame stride between context views")
    parser.add_argument("--num_targets", type=int, default=8, help="Number of target novel views per scene")
    parser.add_argument("--height", type=int, default=512, help="Evaluation height")
    parser.add_argument("--width", type=int, default=960, help="Evaluation width")
    parser.add_argument("--pose_free", action="store_true", help="Evaluate in pose-free mode")
    parser.add_argument("--max_scenes", type=int, default=0, help="Optional cap on number of scenes (0 = all)")
    parser.add_argument("--output_json", type=Path, default=None, help="Optional path to save summary JSON")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(REPO_SUBDIR)
    model = load_volsplat2_model(args.checkpoint, experiment=args.experiment, device=args.device)

    shards = sorted(args.data_dir.glob("*.torch"))
    if not shards:
        raise FileNotFoundError(f"No .torch shards found in {args.data_dir}")

    psnrs, ssims, lpipss, gs_counts, fps_list = [], [], [], [], []
    seen = 0
    for shard in shards:
        for ex in torch.load(shard, map_location="cpu", weights_only=False):
            n_frames = len(ex["images"])
            if n_frames < (args.num_views - 1) * args.stride + 2:
                continue
            ctx_i, tgt_i = select_stride_split(n_frames, args.num_views, args.stride, args.num_targets)
            if not tgt_i:
                continue

            ci, cc2w, cK = decode_views(ex, ctx_i, (args.height, args.width), args.device)
            ti, tc2w, tK = decode_views(ex, tgt_i, (args.height, args.width), args.device)
            ctx = {
                "image": ci.unsqueeze(0),
                "extrinsics": cc2w.unsqueeze(0),
                "intrinsics": cK.unsqueeze(0),
                "near": torch.full((1, len(ctx_i)), 0.5, device=args.device),
                "far": torch.full((1, len(ctx_i)), 200.0, device=args.device),
            }

            with torch.no_grad():
                if args.pose_free:
                    prev = getattr(model.encoder.cfg, "pose_free_prob", 0.0)
                    model.encoder.cfg.pose_free_prob = 1.0
                    enc_out = model.encoder(ctx, global_step=0, deterministic=True)
                    model.encoder.cfg.pose_free_prob = prev
                else:
                    enc_out = model.encoder(ctx, global_step=0, deterministic=True)
                g = enc_out["gaussians"] if isinstance(enc_out, dict) else enc_out

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model.decoder.forward(
                    g,
                    tc2w.unsqueeze(0),
                    tK.unsqueeze(0),
                    torch.full((1, len(tgt_i)), 0.5, device=args.device),
                    torch.full((1, len(tgt_i)), 200.0, device=args.device),
                    (args.height, args.width),
                )
                torch.cuda.synchronize()
                dt = max(time.perf_counter() - t0, 1e-6)

            pred = out.color[0].clamp(0, 1)
            psnrs.append(float(compute_psnr(ti, pred).mean().item()))
            ssims.append(float(compute_ssim(ti, pred).mean().item()))
            lpipss.append(float(compute_lpips(ti, pred).mean().item()))
            gs_counts.append(float(g.means.shape[1]) / 1e6)
            fps_list.append(len(tgt_i) / dt)
            seen += 1
            if args.max_scenes > 0 and seen >= args.max_scenes:
                break
        if args.max_scenes > 0 and seen >= args.max_scenes:
            break

    summary = {
        "num_scenes": seen,
        "num_views": args.num_views,
        "resolution": [args.height, args.width],
        "pose_free": args.pose_free,
        "psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
        "lpips": float(np.mean(lpipss)) if lpipss else 0.0,
        "num_gs_m": float(np.mean(gs_counts)) if gs_counts else 0.0,
        "render_fps": float(np.mean(fps_list)) if fps_list else 0.0,
    }
    print(json.dumps(summary, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
