"""Differentiable separable 11x11 Gaussian-window SSIM loss (1 - SSIM)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossSsimCfg:
    weight: float
    window_size: int = 11
    sigma: float = 1.5


@dataclass
class LossSsimCfgWrapper:
    ssim: LossSsimCfg


def _create_gaussian_1d(window_size: int, sigma: float) -> tuple[Tensor, Tensor]:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    # Separable horizontal (1 x W) and vertical (W x 1) kernels for 15 stacked channels (x, y, x^2, y^2, xy)
    w_h = g1d.view(1, 1, 1, window_size).expand(15, 1, 1, window_size).contiguous()
    w_v = g1d.view(1, 1, window_size, 1).expand(15, 1, window_size, 1).contiguous()
    return w_h, w_v


class LossSsim(Loss[LossSsimCfg, LossSsimCfgWrapper]):
    def __init__(self, cfg: LossSsimCfgWrapper) -> None:
        super().__init__(cfg)
        w_h, w_v = _create_gaussian_1d(
            int(self.cfg.window_size),
            float(self.cfg.sigma),
        )
        self.register_buffer("window_h", w_h, persistent=False)
        self.register_buffer("window_v", w_v, persistent=False)

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        pred = prediction.color
        target = batch["target"]["image"]
        if pred.shape != target.shape:
            raise ValueError(f"SSIM shape mismatch: {pred.shape} vs {target.shape}")

        if valid_depth_mask is not None and valid_depth_mask.max() > 0.5:
            pred = pred.masked_fill(valid_depth_mask, 0)
            target = target.masked_fill(valid_depth_mask, 0)

        x = rearrange(pred, "b v c h w -> (b v) c h w").float()
        y = rearrange(target, "b v c h w -> (b v) c h w").float()
        pad = int(self.cfg.window_size) // 2
        w_h = self.window_h.to(device=x.device, dtype=torch.float32)
        w_v = self.window_v.to(device=x.device, dtype=torch.float32)

        # Single fused separable Gaussian blur over [x, y, x^2, y^2, x*y] (5.5x fewer FLOPs, exact math!)
        stacked = torch.cat((x, y, x * x, y * y, x * y), dim=1)
        blurred = F.conv2d(stacked, w_h, padding=(0, pad), groups=15)
        blurred = F.conv2d(blurred, w_v, padding=(pad, 0), groups=15)
        mu_x, mu_y, ex2, ey2, exy = blurred.chunk(5, dim=1)

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = (ex2 - mu_x_sq).clamp_min(0.0)
        sigma_y_sq = (ey2 - mu_y_sq).clamp_min(0.0)
        sigma_xy = exy - mu_xy

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
            (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        )
        loss = (1.0 - ssim_map).clamp_min(0.0).mean()
        return (float(self.cfg.weight) * loss).to(dtype=pred.dtype)
