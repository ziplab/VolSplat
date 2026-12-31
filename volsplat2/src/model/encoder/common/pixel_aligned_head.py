"""Pixel-aligned Gaussian head: the no-voxel control for the Omega frontend.

The surface-voxel path answers "does merging views into a shared 3D grid help?".
That question only has an answer if there is a control that keeps everything else
fixed -- same frozen Omega frontend, same projection features, same
``GaussianAdapter_depth`` parameterization, same losses -- and changes only where
the Gaussians live.  This head is that control: one Gaussian per context pixel,
placed by unprojecting the Omega depth, with no cross-view merge at all.

It deliberately mirrors :class:`SparseGaussianHead`'s output layout and stable
initialization so that the two arms decode identical Gaussians at step zero and
any later divergence is attributable to the representation rather than to a
different starting point.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class PixelAlignedGaussianHead(nn.Module):
    """Regress per-pixel Gaussian parameters from dense projection features.

    The output channel layout per surface matches ``SparseGaussianHead`` exactly:
    ``[opacity, offset_xyz(3), scales(3), rotation_xyzw(4), sh(3 * d_sh)]``.
    """

    def __init__(
        self,
        in_channels: int,
        parameters_per_surface: int,
        *,
        num_surfaces: int = 1,
        hidden_channels: int = 128,
        num_layers: int = 2,
        stable_initialization: bool = True,
        initial_opacity: float = 0.02,
        initial_scale_raw: float = 0.0,
        rotation_identity_residual: bool = False,
    ) -> None:
        super().__init__()
        if num_surfaces <= 0:
            raise ValueError("num_surfaces must be positive")
        if parameters_per_surface < 11:
            raise ValueError(
                "Gaussian layout must contain opacity, offset, scale, and rotation"
            )
        if num_layers < 1:
            raise ValueError("pixel-aligned head needs at least one hidden layer")
        if not 0 < initial_opacity < 1:
            raise ValueError("initial_opacity must lie strictly between 0 and 1")
        self.num_surfaces = num_surfaces
        self.parameters_per_surface = parameters_per_surface
        self.out_channels = num_surfaces * parameters_per_surface

        layers: list[nn.Module] = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(nn.Conv2d(channels, hidden_channels, 3, padding=1))
            layers.append(nn.GELU())
            channels = hidden_channels
        self.trunk = nn.Sequential(*layers)
        self.output = nn.Conv2d(channels, self.out_channels, 1)

        for module in self.trunk.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if stable_initialization:
            self._init_stable_output(
                initial_opacity=initial_opacity,
                initial_scale_raw=initial_scale_raw,
                rotation_identity_residual=rotation_identity_residual,
            )
        else:
            nn.init.kaiming_normal_(self.output.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(self.output.bias)

    def _init_stable_output(
        self,
        *,
        initial_opacity: float,
        initial_scale_raw: float,
        rotation_identity_residual: bool,
    ) -> None:
        """Zero the projection and encode the target Gaussian in the bias only.

        Identical in effect to ``SparseGaussianHead._init_stable_output``: at step
        zero every pixel decodes to the same small, round, identity-rotated
        Gaussian, so the first optimizer steps see a well-conditioned render
        instead of an arbitrary cloud.
        """

        with torch.no_grad():
            self.output.weight.zero_()
            bias = self.output.bias.reshape(-1)
            bias.zero_()
            opacity_logit = math.log(initial_opacity / (1 - initial_opacity))
            for surface_index in range(self.num_surfaces):
                base = surface_index * self.parameters_per_surface
                bias[base] = opacity_logit
                bias[base + 4 : base + 7] = initial_scale_raw
                if not rotation_identity_residual:
                    # Quaternion convention is xyzw, so the scalar part is last.
                    bias[base + 10] = 1.0

    def forward(self, features: Tensor) -> Tensor:
        """Map ``[batch*view, channel, height, width]`` features to raw parameters."""

        if features.ndim != 4:
            raise ValueError(
                "pixel-aligned head expects dense features shaped "
                f"[batch*view, channel, height, width], got {tuple(features.shape)}"
            )
        return self.output(self.trunk(features))
