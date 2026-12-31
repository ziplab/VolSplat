"""Polarized Opacity Prior (GS-POP: L1 + Binary Entropy) for adaptive sparsity."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossOpacityCfg:
    weight: float = 0.003
    entropy_weight: float = 0.0005
    warmup_steps: int = 500


@dataclass
class LossOpacityCfgWrapper:
    opacity: LossOpacityCfg


class LossOpacity(Loss[LossOpacityCfg, LossOpacityCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        a = gaussians.opacities.float().clamp(1e-5, 1.0 - 1e-5)
        l1 = a.mean()
        ent = -(a * torch.log(a) + (1.0 - a) * torch.log(1.0 - a)).mean()
        warmup = max(1, int(self.cfg.warmup_steps))
        ramp = min(1.0, float(global_step + 1) / float(warmup))
        loss = ramp * (float(self.cfg.weight) * l1 + float(self.cfg.entropy_weight) * ent)
        return loss.to(dtype=gaussians.opacities.dtype)
