from dataclasses import dataclass

import torch
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn
import torch.nn.functional as F

from ....geometry.projection import get_world_rays
from ....misc.sh_rotation import rotate_sh
from .gaussians import build_covariance
from typing import Literal, Optional
from ....geometry.projection import sample_voxel_grid


@dataclass
class Gaussians:
    means: Float[Tensor, "*batch 3"]
    covariances: Float[Tensor, "*batch 3 3"]
    scales: Float[Tensor, "*batch 3"]
    rotations: Float[Tensor, "*batch 4"]
    harmonics: Float[Tensor, "*batch 3 _"]
    opacities: Float[Tensor, " *batch"]


# The two maps whose `gaussian_scale_min/max` are read in voxel edges rather
# than in metres.  Anything that divides a scale by the voxel resolution, or
# compares it against these bounds, has to branch on the whole tuple and not on
# one member of it -- section 20.31.5 added the second member and a check that
# tests only the first would silently switch units.
VOXEL_SCALE_PARAMETERIZATIONS = ("voxel_relative", "voxel_relative_softplus")

# Every map the adapter accepts.  Spelled as a constant so the validator below
# stays the single line it was before W7: the eval-worktree guard in
# `tests/test_eval_worktree_configs_match_the_training_worktree.py` pins the
# exact lines a W-step may remove from this file, and reflowing an `if` that
# happens to sit next to a `raise` widens that allowance to cover any `raise
# ValueError(` in the file.
SCALE_PARAMETERIZATIONS = ("world",) + VOXEL_SCALE_PARAMETERIZATIONS


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int
    # "world" is the historical map.  "voxel_relative" is W5's sigmoid between
    # the two bounds.  "voxel_relative_softplus" is W7: the lower bound stays,
    # the upper one goes away, and `gaussian_scale_max` changes job from design
    # parameter to runaway guard.  Report section 20.31.5; P1 measured a
    # gradient factor 10^10 weaker than the midpoint at W5's q99, so the sigmoid
    # ceiling is not just a wall but a dead zone in front of one.  The first two
    # keep their exact behaviour so every sealed checkpoint reproduces.
    gaussian_scale_parameterization: Literal[
        "world", "voxel_relative", "voxel_relative_softplus"
    ] = "world"
    # The ratio `voxel_relative_softplus` decodes at raw 0, or None for the bare
    # map.  It exists because this recipe's Gaussian head has no scale bias:
    # `gaussian_head_stable_initialization` is false and the head mode is not
    # `representative_full`, so `EncoderVolSplat` takes the branch that never
    # passes `initial_scale_raw`, and `raw_scale_from_value` -- which does know
    # the right bias -- is simply not called.  W5 lands on 1.675 edges anyway
    # because that is where a sigmoid sits at raw 0; softplus sits at
    # min + log 2 = 1.043, which would have made W7 differ from W5 in its init
    # as well as in its map.  Setting this to W5's 1.675 is what keeps the
    # intervention to one variable, as section 20.30.6 requires.
    gaussian_scale_init: Optional[float] = None
    gaussian_rotation_identity_residual: bool = False
    gaussian_offset_max_voxel_ratio: Optional[float] = None
    gaussian_sh_dc_residual_scale: float = 0.1
    # "saturating" is the historical map and stays the default so that every
    # sealed checkpoint keeps reproducing bit-for-bit.  "unbounded" is Arm W's
    # opt-in; see _offset_to_world for why.
    gaussian_offset_parameterization: Literal["saturating", "unbounded"] = "saturating"


class GaussianAdapter_depth(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg
        # The message's first line below is appended to rather than reflowed, on
        # purpose.  The eval-worktree guard diffs this file line by line, and a
        # `raise ValueError(` with a changed line on either side is isolated from
        # every matching run, so it reports as removed and would have to be
        # allowed -- which would then let any other `raise ValueError(` in the
        # file vanish unnoticed.
        if cfg.gaussian_scale_parameterization not in SCALE_PARAMETERIZATIONS:
            raise ValueError(
                "gaussian_scale_parameterization must be world or voxel_relative"
                " or voxel_relative_softplus"
            )
        if not 0 < cfg.gaussian_scale_min < cfg.gaussian_scale_max:
            raise ValueError(
                "Expected 0 < gaussian_scale_min < gaussian_scale_max"
            )
        # Solve `min + softplus(0 + shift) == gaussian_scale_init` once, here,
        # so the forward pass adds a constant instead of recomputing a log.
        self.softplus_init_shift = 0.0
        if cfg.gaussian_scale_init is not None:
            if cfg.gaussian_scale_parameterization != "voxel_relative_softplus":
                raise ValueError(
                    "gaussian_scale_init only applies to voxel_relative_softplus; "
                    "the other maps take their init from where their activation "
                    "sits at raw 0"
                )
            if not cfg.gaussian_scale_min < cfg.gaussian_scale_init < cfg.gaussian_scale_max:
                raise ValueError(
                    "gaussian_scale_init must lie strictly between "
                    f"[{cfg.gaussian_scale_min}, {cfg.gaussian_scale_max}], "
                    f"got {cfg.gaussian_scale_init}"
                )
            excess = torch.tensor(
                cfg.gaussian_scale_init - cfg.gaussian_scale_min, dtype=torch.float64
            )
            self.softplus_init_shift = float(torch.log(torch.expm1(excess)))
        if (
            cfg.gaussian_offset_max_voxel_ratio is not None
            and cfg.gaussian_offset_max_voxel_ratio <= 0
        ):
            raise ValueError("gaussian_offset_max_voxel_ratio must be positive or null")
        if cfg.gaussian_offset_parameterization not in ("saturating", "unbounded"):
            raise ValueError(
                "gaussian_offset_parameterization must be saturating or unbounded"
            )
        if cfg.gaussian_sh_dc_residual_scale < 0:
            raise ValueError("gaussian_sh_dc_residual_scale must be non-negative")

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1): 
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        extrinsics: Tensor,
        intrinsics: Tensor | None,
        opacities: Tensor,
        raw_gaussians: Tensor, #[1, 1, N, 37]
        voxel_colors: Tensor | None = None,
        points: Optional[Tensor] = None,
        voxel_resolution: float | Tensor = 0.01,
        eps: float = 1e-8,
        ray_directions: Tensor | None = None,
        depth_extent_multiplier: float = 1.0,
    ) :
    #-> Gaussians

        offset_xyz, scales, rotations, sh = raw_gaussians.split(
            (3, 3, 4, 3 * self.d_sh), dim=-1
        )
        resolution = self._broadcast_voxel_resolution(voxel_resolution, offset_xyz)

        if self.cfg.gaussian_scale_parameterization == "voxel_relative":
            scale_ratio = self.cfg.gaussian_scale_min + (
                self.cfg.gaussian_scale_max - self.cfg.gaussian_scale_min
            ) * scales.sigmoid()
            scales = scale_ratio * resolution
        elif self.cfg.gaussian_scale_parameterization == "voxel_relative_softplus":
            # W7.  Same lower bound, no upper one: softplus is monotone and
            # unbounded above, and its slope tends to 1 rather than to 0, so a
            # primitive that wants to be larger keeps a gradient instead of
            # dying against a sigmoid's tail.  `gaussian_scale_max` survives
            # only as a runaway guard -- one Gaussian covering the whole image
            # would blow up gsplat's tile intersection buffer -- and section
            # 20.31.5 fixes the kill line for it: if the training-log
            # saturation fraction against this clamp averages >= 0.01 over the
            # last 1000 steps, the guard is acting as a design parameter and
            # the arm's reading is void.
            scale_ratio = self.cfg.gaussian_scale_min + F.softplus(
                scales + self.softplus_init_shift
            )
            scale_ratio = scale_ratio.clamp(max=self.cfg.gaussian_scale_max)
            scales = scale_ratio * resolution
        else:
            scales = torch.clamp(
                F.softplus(scales - 4.0),
                min=self.cfg.gaussian_scale_min,
                max=self.cfg.gaussian_scale_max,
            )

        # Normalize the quaternion features to yield a valid quaternion.
        if self.cfg.gaussian_rotation_identity_residual:
            # Keep the scalar component strictly positive. Adding a free
            # residual to all four components can cancel the identity
            # quaternion and recreate the singular q/||q|| gradient that this
            # repaired parameterization is intended to avoid. A positive
            # scalar still represents every practical rotation because q and
            # -q encode the same rotation.
            rotations = torch.cat(
                (
                    rotations[..., :3],
                    1.0 + F.softplus(rotations[..., 3:4]),
                ),
                dim=-1,
            )
        rotations = F.normalize(rotations, dim=-1, eps=eps)
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)    # [1, 1, 256000, 1, 1, 3, 9]
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        if voxel_colors is not None:
            legacy_shape = (*sh.shape[:3], 3)
            surface_shape = (*sh.shape[:4], 3)
            if tuple(voxel_colors.shape) not in (legacy_shape, surface_shape):
                raise ValueError(
                    "voxel_colors must have shape "
                    f"{legacy_shape} or {surface_shape}; got "
                    f"{tuple(voxel_colors.shape)}"
                )
            if voxel_colors.device != sh.device:
                raise ValueError(
                    "voxel_colors must be on the same device as raw_gaussians"
                )

            if voxel_colors.ndim == 4:
                sh0_expanded = rearrange(
                    RGB2SH(voxel_colors),
                    "b v r c -> b v r () () c",
                )
            else:
                sh0_expanded = rearrange(
                    RGB2SH(voxel_colors),
                    "b v r srf c -> b v r srf () c",
                )

            # Preserve the input color prior while keeping the predicted DC
            # coefficient trainable as a bounded residual.
            dc = sh0_expanded.unsqueeze(-1) + (
                self.cfg.gaussian_sh_dc_residual_scale
                * torch.tanh(sh[..., :1])
            )
            sh = torch.cat((dc, sh[..., 1:]), dim=-1)

        # Create world-space covariance matrices.
        covariances = build_covariance(scales, rotations)  #[1, 1, 256000, 1, 1, 3, 3]
        
        xyz = points
        if xyz.ndim == 2:
            xyz = rearrange(xyz, "n c -> 1 1 n () () c")
        elif xyz.ndim == 4:
            xyz = rearrange(xyz, "b v n c -> b v n () () c")
        elif xyz.ndim == 5:
            xyz = rearrange(xyz, "b v n srf c -> b v n srf () c")

        offset_world = self._offset_to_world(offset_xyz, resolution)

        # Report section 17.8.22, lever A. `resolution` above is a scalar shared
        # by all three world axes, so the reachable set around each anchor is an
        # isotropic cube -- for the pixel-aligned arms, +-4 pixel widths at that
        # pixel's own depth. Nothing can therefore ever sit *behind* the surface
        # the Omega depth unprojects to, which is the structural reason far
        # targets see holes (section 17.8.21).
        #
        # Read "scalar" above as "one value per anchor": Arm CV (section
        # 20.168.4) passes a per-voxel edge, so a subdivided cell's cube is its
        # own, `factor` times smaller than its parent's, rather than its
        # sample's. The cube is still isotropic and the sentence above still
        # holds. These four lines are left exactly as the sealed arms' copy
        # spells them because the eval-worktree guard diffs this file line by
        # line, and reflowing a comment there would have to be allowed -- which
        # would then let a real line vanish inside the same allowance.
        #
        # This stretches the ray-parallel component of the offset and leaves the
        # perpendicular component exactly as it was, so the shell gains
        # thickness without a single extra primitive or trainable parameter.
        # The default multiplier is 1.0 and skips this block entirely, so every
        # arm trained before 17.8.22 decodes bit-identically.
        if depth_extent_multiplier != 1.0:
            offset_world = self._extend_along_ray(
                offset_world, ray_directions, depth_extent_multiplier, eps
            )

        means = xyz + offset_world  # [1,1,N, 1,1,3]
        
        
        #直接使用 offset_xyz 作为偏移量
        # means = xyz + offset_xyz
        
        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            opacities=opacities,
            # NOTE: These aren't yet rotated into world space, but they're only used for
            # exporting Gaussians to ply files. This needs to be fixed...
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )

    def _offset_to_world(
        self,
        offset_xyz: Tensor,
        resolution: Tensor,
    ) -> Tensor:
        """Map the raw offset head onto a world-space displacement.

        The two historical maps are saturating, and a saturating map on this
        particular quantity is an absorbing state: once the optimizer drives a
        voxel's offset to the rail, the gradient underflows to *exactly* zero in
        float32 and that Gaussian can never move again.  The decay is
        exponential -- ``sigmoid'`` like ``e^-|x|`` and ``tanh'`` like
        ``4e^-2|x|`` -- so it takes very little excursion to get there.

        This is not hypothetical.  Report 17.42 measured the same failure on
        DA3's depth-residual bound, which is the same ``tanh`` shape: after step
        14216 the bounded residual sat at exactly 0.50000 and the head's
        gradient norm at exactly 0.0000 for 6783 consecutive steps with zero
        recoveries, and the resulting checkpoint scored 3.24-8.06 PSNR with not
        one target above 10 dB.

        ``asinh`` replaces it: unbounded, odd, monotone, and with a slope that
        decays only like ``1/|x|``, so a far-driven offset keeps a
        representable gradient and can come back.  Growth is logarithmic, so
        this is a *soft* ceiling rather than no ceiling -- travelling several
        voxels still costs the parameter exponentially, which is what keeps the
        Gaussians voxel-aligned in practice.

        The slope at the origin is matched to the saturating map it replaces
        (``0.75 * resolution`` for the ratio-free default, ``ratio *
        resolution`` otherwise).  That matters for the decision to make this
        change at all: screen O read ``O_ambiguous`` (report 17.28.2), so the
        offset bound is *not* known to be binding.  Matching value and first
        derivative at zero means a run that never approaches the rail is
        unchanged, so the fix cannot cost anything if screen O's reading holds,
        and removes an absorbing state if it does not.
        """

        ratio = self.cfg.gaussian_offset_max_voxel_ratio
        if self.cfg.gaussian_offset_parameterization == "unbounded":
            slope = 0.75 if ratio is None else ratio
            return torch.asinh(offset_xyz) * resolution * slope
        if ratio is None:
            return (offset_xyz.sigmoid() - 0.5) * resolution * 3
        return offset_xyz.tanh() * resolution * ratio

    @staticmethod
    def _extend_along_ray(
        offset_world: Tensor,
        ray_directions: Tensor | None,
        multiplier: float,
        eps: float,
    ) -> Tensor:
        """Scale only the ray-parallel part of a world-space offset.

        Decomposing the offset as ``o = o_par + o_perp`` and returning
        ``multiplier * o_par + o_perp`` keeps the tangential bound at exactly
        the value every earlier arm used, so a comparison against them moves one
        degree of freedom rather than widening the whole cube.
        """

        if multiplier <= 0:
            raise ValueError("depth_extent_multiplier must be positive")
        if ray_directions is None:
            raise ValueError(
                "extending the shell along the view ray needs ray_directions; "
                "the caller must pass the per-pixel world-space ray"
            )
        if ray_directions.shape[-1] != 3:
            raise ValueError(
                "ray_directions must be world-space 3-vectors, got shape "
                f"{tuple(ray_directions.shape)}"
            )
        # `get_world_rays` already returns unit vectors, but normalizing here
        # makes the projection correct for any caller: an unnormalized direction
        # would scale the parallel component by |d|^2 instead of leaving it be.
        direction = F.normalize(ray_directions.to(offset_world.dtype), dim=-1, eps=eps)
        along = (offset_world * direction).sum(dim=-1, keepdim=True)
        return offset_world + (multiplier - 1.0) * along * direction

    def _broadcast_voxel_resolution(
        self,
        voxel_resolution: float | Tensor,
        reference: Tensor,
    ) -> Tensor:
        resolution = torch.as_tensor(
            voxel_resolution,
            device=reference.device,
            dtype=reference.dtype,
        )
        if resolution.ndim == 1:
            if resolution.shape[0] != reference.shape[0]:
                raise ValueError(
                    "voxel_resolution must have one value per batch item"
                )
            resolution = resolution.reshape(
                resolution.shape[0],
                *([1] * (reference.ndim - 1)),
            )
        elif resolution.ndim != 0:
            # The pixel-aligned control has no shared voxel edge: its Gaussian
            # footprint is per pixel, because a pixel subtends a world-space
            # extent proportional to its depth. Accept any resolution that
            # broadcasts against the parameters it scales, and reject the rest
            # rather than let a silent broadcast reshape the Gaussians.
            if resolution.ndim != reference.ndim:
                raise ValueError(
                    "voxel_resolution must be scalar, shape [batch], or match the "
                    f"rank of the parameters it scales ({reference.ndim}); got "
                    f"rank {resolution.ndim}"
                )
            for axis, (size, target) in enumerate(
                zip(resolution.shape, reference.shape)
            ):
                if size not in (1, target):
                    raise ValueError(
                        f"voxel_resolution axis {axis} has size {size}, which does "
                        f"not broadcast against {target}"
                    )
        if not torch.isfinite(resolution).all() or not torch.all(resolution > 0):
            raise ValueError("voxel_resolution values must be finite and positive")
        return resolution

    def raw_scale_from_value(self, value: float) -> float:
        """Return a raw head bias that decodes to the requested scale or ratio."""
        if not torch.isfinite(torch.tensor(value)) or value <= 0:
            raise ValueError("initial Gaussian scale must be finite and positive")
        if self.cfg.gaussian_scale_parameterization in VOXEL_SCALE_PARAMETERIZATIONS:
            minimum = self.cfg.gaussian_scale_min
            maximum = self.cfg.gaussian_scale_max
            if not minimum < value < maximum:
                raise ValueError(
                    "voxel-relative initial scale must lie strictly between "
                    f"[{minimum}, {maximum}], got {value}"
                )
            if self.cfg.gaussian_scale_parameterization == "voxel_relative_softplus":
                # Invert `min + softplus(raw + shift)`.  Note this method is
                # what a head with a scale bias would call, and W7's head does
                # not have one -- section 20.31.5 corrected: the init is pinned
                # by `gaussian_scale_init` inside the map itself, not from here.
                # Kept correct anyway so a later head that does carry a bias
                # cannot silently double-count the shift.
                excess = torch.tensor(value - minimum, dtype=torch.float64)
                return float(torch.log(torch.expm1(excess))) - self.softplus_init_shift
            fraction = (value - minimum) / (maximum - minimum)
            return float(torch.logit(torch.tensor(fraction, dtype=torch.float64)))

        if not self.cfg.gaussian_scale_min <= value <= self.cfg.gaussian_scale_max:
            raise ValueError(
                "world-space initial scale must lie within "
                f"[{self.cfg.gaussian_scale_min}, {self.cfg.gaussian_scale_max}]"
            )
        return float(torch.log(torch.expm1(torch.tensor(value, dtype=torch.float64))) + 4)

    def get_scale_multiplier(
        self,
        intrinsics: Float[Tensor, "*#batch 3 3"],
        pixel_size: Float[Tensor, "*#batch 2"],
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        return 7 + 3 * self.d_sh


def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0
