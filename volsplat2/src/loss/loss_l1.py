"""Dedicated pixelwise L1 photometric loss logged independently from MSE."""
from __future__ import annotations

from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossL1Cfg:
    weight: float


@dataclass
class LossL1CfgWrapper:
    l1: LossL1Cfg


class LossL1(Loss[LossL1Cfg, LossL1CfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
    ) -> Float[Tensor, ""]:
        delta = prediction.color - batch["target"]["image"]
        if (
            valid_depth_mask is not None
            and valid_depth_mask.max() > 0.5
            and valid_depth_mask.min() < 0.5
        ):
            delta = delta[~valid_depth_mask]
        return float(self.cfg.weight) * delta.abs().mean()
