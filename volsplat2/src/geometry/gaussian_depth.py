"""Per-pixel depth from Gaussian centres, by projection and a min-z scatter.

WHY THIS EXISTS.  The depth distillation loss needs a student depth map for each
context view.  DA3 reads one off its head for nothing -- its Gaussians are
per-pixel, so `gaussians.depths` is already the quantity the loss wants.  Ours
are voxel aligned and carry no such tensor, so the first port rasterised the
Gaussians into every context camera instead.  That is correct and it is
expensive: at a forced ctx32, with the render already cut to a single supervised
view, LD-e lost 9 of 40 steps -- 22.5 per cent -- to out of memory, which is a
supervision signal that exists mostly on the narrow contexts and vanishes on the
wide ones, exactly backwards for an arm whose claim is about wide context.

THE COST LANDS IN THE FORWARD, and earlier versions of this paragraph said
backward.  All 9 of those steps are `step N SKIPPED, out of memory` in the
profile's log -- the forward guard's message -- and there is not one
`SKIPPED IN BACKWARD` line in the run, with the after-backward peak topping out
at 74.98 of 79.15 GiB.  The correction strengthens the case rather than weakens
it: the render is paid before the backward is reached, so it is subtracted from
the budget the whole rest of the step has to live inside.

WHAT THIS DOES INSTEAD.  Project every Gaussian centre into the view, take the
integer pixel it lands in, and keep the smallest camera-space z per pixel.  One
`scatter_reduce` per view.  No tiles, no sorting, no alpha compositing, and the
peak is one view's worth of `(gaussian, 3)` intermediates rather than a
rasteriser's working set -- which is what buys back the other 31 views.

WHAT IT IS NOT.  This is not the render, and the difference is not cosmetic:

  * The render alpha-composites, so it returns an EXPECTED depth weighted by
    opacity.  This returns the NEAREST centre's depth and ignores opacity
    entirely.  A nearly transparent Gaussian in front of the surface wins here
    and would barely register there.  `opacity_floor` is the dial on that, and
    it is a hard gate rather than a weight because a weight would need the
    compositing this function exists to avoid.
  * A centre lands in exactly one pixel.  The render splats it over its whole
    2D footprint.  So the student is SPARSER than a render at the same
    resolution, and how much sparser depends on how many Gaussians the scene
    got -- which is the one quantity this whole project makes vary.  That is
    the reason for `downsample` and for returning the coverage fraction: the
    caller can see how much of the view it actually supervised instead of
    assuming.

WHERE THE GRADIENT GOES.  To z, and only to z.  The pixel index passes through a
`floor`, which has zero gradient, so a Gaussian's lateral position gets nothing
from this term and its depth along the ray gets everything.  For a loss whose
job is to put the surface at the right distance that is the right split, and it
is worth being explicit that this term cannot move a Gaussian sideways.

Ties split the gradient evenly, which is `scatter_reduce`'s own behaviour for
`amin` and is what you want: two Gaussians at the same depth in the same pixel
are equally responsible for it.
"""

from typing import Callable

import torch
import torch.utils.checkpoint
from einops import einsum
from jaxtyping import Float
from torch import Tensor

# Camera-space z at or below this is behind the camera or on it, and projecting
# it produces a coordinate with no meaning.  `project_camera_space` guards the
# division with an epsilon and saturates to 1e8, so those points survive as
# enormous pixel indices; this is the gate that actually drops them.
_MINIMUM_Z = 1.0e-6


def nearest_gaussian_depth(
    means: Float[Tensor, "batch gaussian 3"],
    extrinsics: Float[Tensor, "batch view 4 4"],
    intrinsics: Float[Tensor, "batch view 3 3"],
    image_shape: tuple[int, int],
    opacities: Float[Tensor, "batch gaussian"] | None = None,
    opacity_floor: float = 0.0,
    downsample: int = 1,
    activation_checkpoint: bool = False,
) -> tuple[Float[Tensor, "batch view height width"], Float[Tensor, ""]]:
    """Nearest-centre depth per pixel, and the fraction of pixels that got one.

    `extrinsics` are camera-to-world and `intrinsics` are normalised, which is
    this repository's convention throughout `src/geometry/projection.py`.

    `image_shape` is the TEACHER's `(height, width)`.  With `downsample` above 1
    the returned grid is that shape floor-divided by it, and the caller is
    expected to subsample the teacher to match; the division is done here so
    there is one place that decides what the student's grid is.

    Pixels no centre reached come back as exactly 0.0, which is the same thing
    the render returns for them and which `LossDepth` already reads as invalid.

    The second return is a scalar in [0, 1]: covered pixels over total pixels,
    averaged over the batch and the views.  It is a diagnostic, it carries no
    gradient, and it is the number that says whether this student is supervising
    a view or decorating it.
    """

    if means.ndim != 3 or means.shape[-1] != 3:
        raise ValueError(
            f"means must be (batch, gaussian, 3), got {tuple(means.shape)}"
        )
    if extrinsics.shape[:2] != intrinsics.shape[:2]:
        raise ValueError(
            "extrinsics and intrinsics must agree on batch and view, got "
            f"{tuple(extrinsics.shape)} and {tuple(intrinsics.shape)}"
        )
    if extrinsics.shape[0] != means.shape[0]:
        raise ValueError(
            f"{extrinsics.shape[0]} camera scenes for {means.shape[0]} Gaussian "
            "scenes; these must be the same batch"
        )
    if int(downsample) < 1:
        raise ValueError(f"downsample must be at least 1, got {downsample!r}")

    height = int(image_shape[0]) // int(downsample)
    width = int(image_shape[1]) // int(downsample)
    if height < 1 or width < 1:
        raise ValueError(
            f"downsample {downsample} leaves nothing of a {tuple(image_shape)} "
            "view"
        )

    # An opacity gate is a property of the scene, not of the view, so it is
    # applied once here rather than inside the per-view body.  Selecting rather
    # than masking keeps the per-view work proportional to what survived.
    if opacities is not None and float(opacity_floor) > 0.0:
        keep = opacities.detach() >= float(opacity_floor)
        if not bool(keep.all()):
            if means.shape[0] != 1:
                # Different scenes keep different counts, so there is no single
                # gathered shape.  Batch 1 is what this arm runs and the general
                # case is not worth a ragged path nobody exercises.
                raise ValueError(
                    "opacity_floor with batch > 1 is not implemented; each "
                    "scene would keep a different number of Gaussians"
                )
            means = means[keep].unsqueeze(0)

    if means.shape[1] == 0:
        empty = means.new_zeros((means.shape[0], extrinsics.shape[1], height, width))
        return empty, means.new_zeros(())

    depths = []
    covered = []
    for view in range(extrinsics.shape[1]):
        body = _one_view_body(height, width)
        arguments = (means, extrinsics[:, view], intrinsics[:, view])
        if (
            activation_checkpoint
            and torch.is_grad_enabled()
            and means.requires_grad
        ):
            depth = torch.utils.checkpoint.checkpoint(
                body, *arguments, use_reentrant=False
            )
        else:
            depth = body(*arguments)
        depths.append(depth)
        covered.append((depth.detach() > 0).flatten(1).to(depth.dtype).mean(dim=-1))

    return torch.stack(depths, dim=1), torch.stack(covered).mean()


def _one_view_body(height: int, width: int) -> Callable[..., Tensor]:
    """The per-view computation, as a closure `checkpoint` can re-run.

    `checkpoint` re-executes this in the backward, so everything it closes over
    has to be a plain int -- a tensor captured here would be held alive by the
    closure and defeat the point of checkpointing it.
    """

    def body(
        means: Float[Tensor, "batch gaussian 3"],
        extrinsic: Float[Tensor, "batch 4 4"],
        intrinsic: Float[Tensor, "batch 3 3"],
    ) -> Float[Tensor, "batch height width"]:
        batch = means.shape[0]
        pixels = height * width

        # FLOAT32 REGARDLESS OF THE AUTOCAST REGION THIS IS CALLED IN.  A
        # bfloat16 z has about three decimal digits, which is coarser than the
        # depth differences this loss is trying to correct, and `scatter_reduce`
        # would then be choosing between Gaussians on rounding noise.
        means = means.float()
        extrinsic = extrinsic.float()
        intrinsic = intrinsic.float()

        # World to camera.  `extrinsic` is camera-to-world, so this is its
        # inverse applied to the centres.  Written out rather than routed
        # through `transform_world2cam` because that homogenizes first and this
        # path is the one whose intermediates are counted in gigabytes.
        rotation = extrinsic[:, :3, :3]
        translation = extrinsic[:, :3, 3]
        camera = einsum(
            rotation, means - translation[:, None, :], "b i j, b g i -> b g j"
        )
        z = camera[..., 2]

        # Normalised image coordinates, then the pixel each centre falls in.
        #
        # ONLY x AND y ARE DIVIDED, and the third component is an exact 1.0.
        # `project_camera_space` divides the whole vector by `z + eps`, which
        # leaves the third component at `z / (z + eps)` -- just under one -- and
        # the intrinsic then scales the principal point by it.  The error is
        # about 1e-7 relative and it is invisible everywhere except on a pixel
        # boundary, which is exactly where a `floor` is decided: a centre dead
        # on the optical axis at z = 1 lands one pixel up and to the left.
        # Building the homogeneous vector explicitly costs a `cat` and removes
        # the whole class.  The `einsum` rather than `fx * x + cx` keeps a
        # skewed intrinsic working.
        denominator = camera[..., 2:].clamp_min(_MINIMUM_Z)
        projected = torch.cat(
            [
                (camera[..., :2] / denominator).nan_to_num(
                    posinf=1.0e8, neginf=-1.0e8
                ),
                torch.ones_like(denominator),
            ],
            dim=-1,
        )
        uv = einsum(intrinsic, projected, "b i j, b g j -> b g i")[..., :2]

        column = (uv[..., 0] * width).floor().to(torch.long)
        row = (uv[..., 1] * height).floor().to(torch.long)

        in_front = z > _MINIMUM_Z
        on_screen = (
            (column >= 0) & (column < width) & (row >= 0) & (row < height)
        )
        valid = in_front & on_screen

        # Everything that missed is routed to one extra slot which is then
        # sliced away.  That slot receives no output gradient, so whichever
        # centre won it gets none either -- which is the correct answer for a
        # centre that is not in this view.  Writing an infinity into `z` for
        # them instead would put an infinity in the graph.
        index = torch.where(valid, row * width + column, pixels)
        index = index.clamp(0, pixels)

        scattered = z.new_full((batch, pixels + 1), float("inf")).scatter_reduce(
            1, index, z, reduce="amin", include_self=False
        )[:, :pixels]

        # Uncovered pixels come back as the initial infinity; 0.0 is what the
        # render returns for them and what `LossDepth` treats as invalid.
        # `where` selects rather than multiplies, so no infinity reaches the
        # backward as `inf * 0`.
        depth = torch.where(
            torch.isfinite(scattered), scattered, torch.zeros_like(scattered)
        )
        return depth.reshape(batch, height, width)

    return body


def subsample_teacher(
    teacher: Float[Tensor, "batch view height width"],
    downsample: int,
) -> Float[Tensor, "batch view height2 width2"]:
    """The teacher on the student's grid, by strided sampling.

    NEAREST AND NOT AVERAGED, on purpose.  Averaging depth across a depth
    discontinuity produces a value that is the depth of nothing -- halfway
    between the near object and the far one, a surface that is not in the scene
    -- and an occlusion boundary is exactly where the student is least able to
    argue.  A strided sample is one real reading from inside the block.

    The offset is the block's centre rather than its corner so the sampled pixel
    sits in the middle of the region the student's scatter cell covers.

    The trailing trim is not decoration.  `nearest_gaussian_depth` sizes its grid
    with a floor division, and a strided slice can return one row more than that
    when the offset happens to reach past the last whole block -- 515 rows at
    step 4 gives 129 sampled rows against a student with 128.  The loss refuses a
    student and teacher on different grids, so that mismatch would surface as a
    crash on some resolutions and not others.
    """

    step = int(downsample)
    if step < 1:
        raise ValueError(f"downsample must be at least 1, got {downsample!r}")
    if step == 1:
        return teacher
    offset = step // 2
    height = teacher.shape[-2] // step
    width = teacher.shape[-1] // step
    sampled = teacher[..., offset::step, offset::step]
    return sampled[..., :height, :width]
