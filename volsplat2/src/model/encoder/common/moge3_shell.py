"""Projection-aligned sparse voxel shell, after MoGe-3 (arXiv:2607.17967).

Why this exists
---------------
The surface-voxel merge this repo has been training loses capacity as context
grows: measured on ``dl3dv-matched-v1``, the merged arm goes from 570,346
Gaussians at ctx2 *down* to 176,973 at ctx32, while DA3's per-pixel head goes
from 613,872 *up* to 9,821,952.  More views make our representation smaller, so
PSNR stops improving past ctx8 and LPIPS degrades monotonically.  That is the
measured cause of the low numbers -- not a weak head and not a weak frontend
(report section 17.1).

MoGe-3 diagnoses the mirror-image problem in the monocular setting and fixes it
with a representation that cannot collapse.  Its section 3.2.1 lifts the coarse
point map onto a *shell* whose coordinates are

    c_ij = (i, j, round(D * zeta_ij)),     zeta_ij = log Z_ij            (Eq. 3)

-- the first two axes are the pixel indices themselves, and only the third is
quantized.  So the shell is "projection-aligned": one voxel per pixel, exactly
HW occupied voxels, a bijection between voxels and pixels.  Quantizing
*log*-depth rather than depth makes the discretization relative, which is what
lets the paper call the shell scale-invariant -- the bin spacing is 1/D in
log-depth regardless of metric scale, so shell density and connectivity survive
any global rescale.  The refinement is then a sparse 3D network, so features
aggregate by 3D locality and do not blend across depth discontinuities the way
a 2D decoder does.

What is adapted here
--------------------
MoGe-3 is monocular; we have V context views.  The faithful multi-view reading
is that each view gets its own shell, because ``(i, j)`` are that view's pixel
indices and are only meaningful in that view's frustum.  This module therefore
puts view ``v`` of batch element ``b`` at sparse-tensor batch index ``b * V +
v``.  Coordinates from different views then cannot collide, so **the shell
cannot merge across views**: the voxel count is exactly ``B * V * H * W`` and
grows linearly in V, like DA3's and unlike the merge arm's.

The cross-view reasoning that the merge was doing is not lost -- it happens
earlier and better, in the frozen Omega frontend's cross-view attention, which
produced these features.  What the merge added on top of that was quantization,
and quantization is what was destroying capacity.

Outputs
-------
Two, both zero-initialized so the module starts as the identity and the arm
begins training exactly where the pixel-aligned control begins (MoGe-3 does the
same: "the output layer is zero-initialized so the module starts as an identity
mapping"):

1.  A feature residual added to the dense projection features, so the Gaussian
    head decodes from 3D-refined features.
2.  A scalar log-depth residual ``delta_zeta``, applied as MoGe-3's Eq. (4)
    ``zeta <- zeta + delta_zeta``.  In depth that is ``Z <- Z * exp(delta_zeta)``,
    a *multiplicative* correction, which is the scale-invariant thing to do and
    is why it is parameterized in log space rather than as a metric offset.

The log-depth step is bounded with a ``tanh``.  This is not decoration: the DA3
native-GS arm in this same report diverged twice because its depth residual was
the one unbounded output in the decode and MSE-only training walked straight
along it (report section 17.5.1).  Here the bound is on a log-ratio, so
``max_log_depth_step=0.25`` means the shell may move a point by at most a factor
of ``e^0.25 ~= 1.28`` in depth, in either direction, and cannot run away.
"""

from __future__ import annotations

import MinkowskiEngine as ME
import torch
from torch import Tensor, nn

from .sparse_net import SparseResidualPyramid


class ProjectionAlignedVoxelShellError(RuntimeError):
    """Raised when the shell cannot be built from the given depth or features."""


def shell_coordinates(
    depth: Tensor,
    *,
    log_depth_resolution: float,
    valid: Tensor,
) -> Tensor:
    """Build MoGe-3 Eq. (3) coordinates ``(b*v, i, j, round(D * log Z))``.

    Kept a free function so the coordinate contract -- one voxel per pixel, no
    cross-view collision, integer dtype -- is testable without MinkowskiEngine,
    a GPU, or a 1B-parameter frontend.

    ``depth`` is ``(b, v, h, w)``.  Invalid pixels still get a row (dropping them
    would break the voxel/pixel bijection that makes the scatter-back exact);
    they are pinned to log-depth bin 0 and masked out downstream.
    """

    if depth.ndim != 4:
        raise ProjectionAlignedVoxelShellError(
            f"depth must be (b, v, h, w); got {tuple(depth.shape)}"
        )
    if log_depth_resolution <= 0:
        raise ProjectionAlignedVoxelShellError(
            "log_depth_resolution must be positive"
        )

    b, v, h, w = depth.shape
    device = depth.device
    # ``b * v + view`` rather than ``b``: this single line is what makes the
    # shell per-view and is the whole reason the representation cannot collapse
    # across context views.
    sample = torch.arange(b * v, device=device).repeat_interleave(h * w)
    rows = torch.arange(h, device=device).repeat_interleave(w).repeat(b * v)
    cols = torch.arange(w, device=device).repeat(h).repeat(b * v)

    safe = torch.where(valid, depth, torch.ones_like(depth))
    zeta = torch.log(safe.clamp_min(torch.finfo(depth.dtype).tiny))
    bins = torch.round(zeta * log_depth_resolution)
    bins = torch.where(valid, bins, torch.zeros_like(bins)).reshape(-1)

    return torch.stack([sample, rows, cols, bins.to(sample.dtype)], dim=1).int()


class ProjectionAlignedVoxelShell(nn.Module):
    """Refine per-pixel features and depth on a per-view sparse voxel shell."""

    def __init__(
        self,
        feature_channels: int,
        *,
        log_depth_resolution: float = 200.0,
        base_channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 2, 1),
        max_log_depth_step: float = 0.25,
        refine_depth: bool = True,
        norm_track_running_stats: bool = False,
        checkpoint_blocks: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(feature_channels, bool) or not isinstance(feature_channels, int):
            raise ProjectionAlignedVoxelShellError(
                "feature_channels must be an integer"
            )
        if feature_channels <= 0:
            raise ProjectionAlignedVoxelShellError(
                "feature_channels must be positive"
            )
        if log_depth_resolution <= 0:
            raise ProjectionAlignedVoxelShellError(
                "log_depth_resolution must be positive"
            )
        if max_log_depth_step <= 0:
            raise ProjectionAlignedVoxelShellError(
                "max_log_depth_step must be positive"
            )

        self.feature_channels = int(feature_channels)
        self.log_depth_resolution = float(log_depth_resolution)
        self.max_log_depth_step = float(max_log_depth_step)
        self.refine_depth = bool(refine_depth)

        # MoGe-3 attaches the factorized point ``q = (u, v, zeta)`` to every
        # occupied voxel as a 3-channel geometry input alongside the appearance
        # features (its Eq. 2).  Carrying it explicitly matters because the
        # sparse convolution only sees quantized coordinates, so without these
        # the network cannot recover where inside its bin a point actually sits.
        self.geometry_channels = 3
        out_channels = self.feature_channels + (1 if self.refine_depth else 0)
        self.pyramid = SparseResidualPyramid(
            self.feature_channels + self.geometry_channels,
            out_channels,
            base_channels=base_channels,
            dilations=dilations,
            norm_track_running_stats=norm_track_running_stats,
            # Every block runs at the full voxel count, and the full voxel
            # count here is B*V*H*W -- 3,932,160 at the ctx32 schedule
            # segment, against the ~177k-570k the surface-voxel merge fed the
            # same pyramid.  Measured on one A800: the arm peaks at 75,914 MiB
            # of 81,920 without checkpointing, which is not a margin a 1000
            # step DDP run survives.  Recomputation costs one extra forward
            # through a module that takes 0.57s of a multi-second step.
            checkpoint_blocks=checkpoint_blocks,
        )
        # Identity at initialization, as in MoGe-3.  The arm therefore starts
        # from exactly the pixel-aligned control's forward pass, which is what
        # makes a control-vs-shell delta attributable to the shell.
        nn.init.zeros_(self.pyramid.output_projection.kernel)
        if self.pyramid.output_projection.bias is not None:
            nn.init.zeros_(self.pyramid.output_projection.bias)

    def forward(
        self,
        features: Tensor,
        depth: Tensor,
        *,
        b: int,
        v: int,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Return ``(refined_features, refined_depth, stats)``.

        ``features`` is ``(b*v, C, h, w)`` and ``depth`` is ``(b, v, h, w)``, the
        same layouts the pixel-aligned control receives, so this drops in ahead
        of the Gaussian head without reshaping anything else.
        """

        if features.ndim != 4:
            raise ProjectionAlignedVoxelShellError(
                f"features must be (b*v, C, h, w); got {tuple(features.shape)}"
            )
        if features.shape[0] != b * v:
            raise ProjectionAlignedVoxelShellError(
                f"features carry {features.shape[0]} images but b*v is {b * v}"
            )
        if features.shape[1] != self.feature_channels:
            raise ProjectionAlignedVoxelShellError(
                f"shell was built for {self.feature_channels} channels but got "
                f"{features.shape[1]}"
            )
        if depth.shape != (b, v, *features.shape[-2:]):
            raise ProjectionAlignedVoxelShellError(
                f"depth {tuple(depth.shape)} does not match features "
                f"{tuple(features.shape)}"
            )

        h, w = features.shape[-2:]
        valid = torch.isfinite(depth) & (depth > 0)
        coordinates = shell_coordinates(
            depth, log_depth_resolution=self.log_depth_resolution, valid=valid
        )

        # Row r of ``rows`` is pixel ``(sample=r // (h*w), i, j)``; the scatter
        # back at the end recomputes this index from the *output* coordinates
        # rather than trusting row order, because MinkowskiEngine is free to
        # permute rows when it builds its coordinate map.
        flat_features = features.permute(0, 2, 3, 1).reshape(b * v * h * w, -1)

        safe_depth = torch.where(valid, depth, torch.ones_like(depth))
        zeta = torch.log(safe_depth.clamp_min(torch.finfo(depth.dtype).tiny))
        # ``(u, v)`` are the normalized image-plane coordinates of MoGe-3 Eq. (2)
        # (``X/Z``, ``Y/Z``), which for a pinhole camera are an affine function
        # of the pixel index -- so pixel centres in [-0.5, 0.5] carry the same
        # information without needing the intrinsics threaded in here.
        grid_y = (
            (torch.arange(h, device=depth.device, dtype=features.dtype) + 0.5) / h
            - 0.5
        )
        grid_x = (
            (torch.arange(w, device=depth.device, dtype=features.dtype) + 0.5) / w
            - 0.5
        )
        uu = grid_x[None, :].expand(h, w)
        vv = grid_y[:, None].expand(h, w)
        geometry = torch.stack(
            [
                uu.reshape(-1).repeat(b * v),
                vv.reshape(-1).repeat(b * v),
                zeta.reshape(-1).to(features.dtype),
            ],
            dim=1,
        )

        sparse = ME.SparseTensor(
            features=torch.cat([flat_features, geometry], dim=1),
            coordinates=coordinates,
            device=features.device,
        )
        refined = self.pyramid(sparse)

        # Recover the destination row for every output voxel from its own
        # coordinates.  ``(sample, i, j)`` is a bijection onto flattened pixels
        # by construction, so this is exact and order-independent.
        out_coordinates = refined.C.long()
        destination = (
            out_coordinates[:, 0] * (h * w)
            + out_coordinates[:, 1] * w
            + out_coordinates[:, 2]
        )
        if destination.numel() != b * v * h * w:
            raise ProjectionAlignedVoxelShellError(
                f"shell produced {destination.numel()} voxels for "
                f"{b * v * h * w} pixels; the voxel/pixel bijection is broken"
            )

        scattered = refined.F.new_zeros(b * v * h * w, refined.F.shape[1])
        scattered[destination] = refined.F.to(scattered.dtype)

        feature_residual = scattered[:, : self.feature_channels]
        refined_features = features + feature_residual.reshape(
            b * v, h, w, self.feature_channels
        ).permute(0, 3, 1, 2)

        stats: dict[str, Tensor] = {
            "shell_voxels": torch.tensor(
                float(destination.numel()), device=features.device
            ),
            "shell_feature_residual_abs_mean": feature_residual.detach().abs().mean(),
        }

        refined_depth = depth
        if self.refine_depth:
            raw_step = scattered[:, self.feature_channels].reshape(b, v, h, w)
            # Bounded in log space: the correction is multiplicative and capped
            # at a factor of ``exp(max_log_depth_step)``.  See the module
            # docstring for why an unbounded depth residual is not an option.
            step = self.max_log_depth_step * torch.tanh(
                raw_step / self.max_log_depth_step
            )
            refined_depth = torch.where(
                valid, safe_depth * torch.exp(step.to(depth.dtype)), depth
            )
            stats["shell_log_depth_step_abs_mean"] = step.detach().abs().mean()
            stats["shell_log_depth_step_abs_max"] = step.detach().abs().amax()

        return refined_features, refined_depth, stats
