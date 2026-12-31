"""Voxel-relative soft scale & anisotropy regularizer for tile-efficient FPS."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossScaleCfg:
    weight: float = 0.005
    soft_max_ratio: float = 1.5
    aniso_weight: float = 0.001
    max_aniso_ratio: float = 12.0


@dataclass
class LossScaleCfgWrapper:
    scale: LossScaleCfg


class LossScale(Loss[LossScaleCfg, LossScaleCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
        voxel_resolutions: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        s = gaussians.scales.float()  # [B, N, 3]
        s_max = s.amax(dim=-1)
        s_min = s.amin(dim=-1).clamp_min(1e-6)
        valid = (gaussians.opacities.detach().float() > 1e-6).float()
        denom = valid.sum().clamp_min(1.0)
        loss = s.new_zeros(())
        w_scale = float(self.cfg.weight)
        if w_scale > 0.0:
            if voxel_resolutions is not None and voxel_resolutions.shape == s_max.shape:
                ref = voxel_resolutions.detach().float().clamp_min(1e-6)
            else:
                ref = s_max.detach().median(dim=-1, keepdim=True).values.clamp_min(1e-6)
            over = F.relu((s_max / ref) - float(self.cfg.soft_max_ratio))
            loss = loss + w_scale * ((over * over) * valid).sum() / denom
        w_aniso = float(self.cfg.aniso_weight)
        if w_aniso > 0.0:
            aniso = F.relu((s_max / s_min) - float(self.cfg.max_aniso_ratio))
            loss = loss + w_aniso * ((aniso * aniso) * valid).sum() / denom
        return loss.to(dtype=gaussians.scales.dtype)
