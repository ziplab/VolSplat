"""Carry a joint pass's target poses into the frame the geometry lives in.

Report section 20.87 (JP).  The user's construction, in one paragraph:

  Run the frozen frontend **once** on ``context ∪ target`` -- the joint pass --
  and keep only its cameras.  Every view now has a pose, but they live in the
  joint pass's own frame.  The training step then runs the frontend on the
  **context alone**, and that pass is what produces the depth the Gaussians are
  built from, in *its* frame.  Solve the similarity transform that carries the
  joint pass's *context* poses onto the context-only pass's context poses, and
  apply that same transform to the joint pass's *target* poses.  Both ends of
  the render are then the model's own cameras, expressed in one frame.

WHY A SIMILARITY AND NOT A RIGID TRANSFORM.  The two passes see different view
sets, so they fix the gauge differently: the frontend's scale is only defined up
to the scene it was shown.  Rotation and translation alone cannot carry one onto
the other; the scale is the third unknown, and it is the one the render is most
sensitive to, because a wrong scale moves the target camera along its baseline.

WHY THE FULL TRANSFORM AND NOT THE SCALE ALONE.  ``da3/docs/da3gs_twopass.md``
is the reference construction for this whole idea, and its two-pass path keeps
only the scale: ``tgt_ext[..., :3, 3] *= s``, rotation untouched (2.2).  That is
correct *there* because DA3-GS's dataloader pins context view 0 to the identity
and normalises the scene scale, so both passes already share a gauge and the
scale is the only free parameter left.  Here the destination is
``projection_extrinsics`` -- the frame the geometry was actually unprojected in,
which is the dataset's world frame -- so that precondition does not hold and a
rotation and an offset are genuinely free.  The same reference contains this
variant too: ``align_colmap_ext_to_pred_ctx`` applies the whole ``(R, t, s)``
(4).  The full transform is also a superset of the scale-only one, and
``tests/test_jp_against_the_da3_reference.py`` shows that: put in the
reference's precondition and this solver returns R = I, t = 0 and reproduces the
reference's arithmetic to 1e-12.  So the divergence costs nothing when the
reference is right and is load-bearing when it is not, and
``joint_alignment_rotation_degrees`` / ``joint_alignment_translation`` are
logged so which of the two obtains is a measurement rather than an argument.

WHY THE SAME ESTIMATOR AS ``align_predicted_cameras_sim3``.  That function
already solves exactly this problem for the context-only pass against the
dataset cameras, and it is the estimator whose behaviour the sealed Sim(3)
geometry path depends on.  Re-deriving a second one here would put two
definitions of "the alignment" on this line.  So the estimator is the same
triple -- median-of-ratios scale over pairwise camera-center baselines, the SVD
orthogonalisation of the summed relative rotations, the median center residual
-- and ``tests/test_joint_pose_alignment.py`` pins the two together by running
both on the same input and comparing outputs, rather than by trusting this
docstring (JP-0b).  What this module adds is that it *returns the transform*,
which the sealed function does not: the whole point is to apply it to views that
were not used to solve for it.

FAILURE POLICY.  Every failure -- degenerate baselines, a non-finite camera, a
non-converging SVD -- falls back to the dataset target poses for that batch item
and marks it invalid.  It never raises.  Eight ranks are inside one collective
when this runs; a raise on rank 3 hangs the other seven.
"""

from __future__ import annotations

from typing import Optional

import torch

from .mv_vggt_omega import (
    _camera_centers_from_w2c,
    compute_metric_scale_with_fallback,
)


def poses_c2w_from_w2c(w2c: torch.Tensor) -> torch.Tensor:
    """[B, V, 3, 4] world-to-camera to [B, V, 4, 4] camera-to-world."""

    if w2c.ndim != 4 or w2c.shape[-2:] != (3, 4):
        raise ValueError(f"w2c must have shape [B, V, 3, 4], got {tuple(w2c.shape)}")
    batch_size, num_views = w2c.shape[:2]
    c2w = torch.zeros(
        batch_size, num_views, 4, 4, device=w2c.device, dtype=w2c.dtype
    )
    c2w[..., :3, :3] = w2c[..., :3].transpose(-1, -2)
    c2w[..., :3, 3] = _camera_centers_from_w2c(w2c)
    c2w[..., 3, 3] = 1
    return c2w


def solve_similarity_transform(
    source_w2c: torch.Tensor,
    destination_c2w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve (scale, rotation, translation) carrying source cameras onto dest.

    ``source_w2c`` is [B, V, 3, 4] and ``destination_c2w`` is [B, V, 4, 4], with
    the same B and V: these are the views the transform is *fitted on*, not the
    views it will be applied to.  Returns per-batch ``scale`` [B],
    ``rotation`` [B, 3, 3], ``translation`` [B, 3] and ``valid`` [B].  Invalid
    items carry an identity transform so the caller can apply it unconditionally
    and then choose per item what to keep.
    """

    if source_w2c.ndim != 4 or source_w2c.shape[-2:] != (3, 4):
        raise ValueError(
            f"source_w2c must have shape [B, V, 3, 4], got {tuple(source_w2c.shape)}"
        )
    if destination_c2w.ndim != 4 or destination_c2w.shape[-2:] != (4, 4):
        raise ValueError(
            "destination_c2w must have shape [B, V, 4, 4], got "
            f"{tuple(destination_c2w.shape)}"
        )
    if source_w2c.shape[:2] != destination_c2w.shape[:2]:
        raise ValueError("source and destination cameras must have matching B and V")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    batch_size, num_views = source_w2c.shape[:2]
    device, dtype = source_w2c.device, source_w2c.dtype

    scale = torch.ones(batch_size, device=device, dtype=dtype)
    rotation = (
        torch.eye(3, device=device, dtype=dtype)
        .expand(batch_size, 3, 3)
        .clone()
    )
    translation = torch.zeros(batch_size, 3, device=device, dtype=dtype)
    valid = torch.zeros(batch_size, device=device, dtype=torch.bool)

    # Two cameras are the minimum a baseline ratio can be read from.  One view
    # leaves the scale unobservable, and no fallback can invent it.
    if num_views < 2:
        return scale, rotation, translation, valid

    finite = (
        torch.isfinite(source_w2c).flatten(1).all(dim=1)
        & torch.isfinite(destination_c2w).flatten(1).all(dim=1)
    )
    if not bool(finite.any()):
        return scale, rotation, translation, valid

    # The scale estimator is the sealed one.  It is fed only the finite items;
    # a non-finite one would make it raise, and this function does not raise.
    finite_index = torch.nonzero(finite, as_tuple=False).flatten()
    scales, scale_valid = compute_metric_scale_with_fallback(
        source_w2c[finite_index],
        destination_c2w[finite_index],
        eps=eps,
    )
    scale[finite_index] = scales.to(dtype)
    valid[finite_index] = scale_valid

    source_rotation_c2w = source_w2c[..., :3].transpose(-1, -2)
    source_centers = _camera_centers_from_w2c(source_w2c)
    destination_rotation = destination_c2w[..., :3, :3]
    destination_centers = destination_c2w[..., :3, 3]

    for batch_index in range(batch_size):
        if not bool(valid[batch_index]):
            continue

        relative_rotations = torch.matmul(
            destination_rotation[batch_index],
            source_rotation_c2w[batch_index].transpose(-1, -2),
        )
        try:
            u, _, vh = torch.linalg.svd(relative_rotations.sum(dim=0))
        except RuntimeError:
            valid[batch_index] = False
            continue

        orientation = torch.matmul(u, vh)
        determinant = torch.det(orientation)
        correction = torch.eye(3, device=u.device, dtype=u.dtype)
        correction[-1, -1] = torch.where(
            determinant < 0,
            determinant.new_tensor(-1),
            determinant.new_tensor(1),
        )
        orientation = torch.matmul(torch.matmul(u, correction), vh)

        rotated_centers = torch.matmul(
            orientation,
            source_centers[batch_index].unsqueeze(-1),
        ).squeeze(-1)
        offsets = destination_centers[batch_index] - scale[batch_index] * rotated_centers
        offset = offsets.median(dim=0).values

        if not torch.isfinite(orientation).all() or not torch.isfinite(offset).all():
            valid[batch_index] = False
            continue

        rotation[batch_index] = orientation
        translation[batch_index] = offset

    scale = torch.where(valid, scale, torch.ones_like(scale))
    rotation = torch.where(
        valid[:, None, None],
        rotation,
        torch.eye(3, device=device, dtype=dtype).expand_as(rotation),
    )
    translation = torch.where(valid[:, None], translation, torch.zeros_like(translation))
    return scale, rotation, translation, valid


def apply_similarity_transform(
    poses_c2w: torch.Tensor,
    scale: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """Map camera-to-world poses through (scale, rotation, translation).

    A camera center moves as ``s R C + t``; the camera's orientation carries the
    rotation alone.  The scale never touches the orientation -- that is what
    makes the result a valid pose rather than a scaled frame.
    """

    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(
            f"poses_c2w must have shape [B, V, 4, 4], got {tuple(poses_c2w.shape)}"
        )
    batch_size = poses_c2w.shape[0]
    if scale.shape != (batch_size,):
        raise ValueError("scale must hold one value per batch item")
    if rotation.shape != (batch_size, 3, 3):
        raise ValueError("rotation must have shape [B, 3, 3]")
    if translation.shape != (batch_size, 3):
        raise ValueError("translation must have shape [B, 3]")

    transformed = poses_c2w.clone()
    transformed[..., :3, :3] = torch.matmul(
        rotation[:, None], poses_c2w[..., :3, :3]
    )
    transformed[..., :3, 3] = (
        scale[:, None, None]
        * torch.matmul(rotation[:, None], poses_c2w[..., :3, 3, None]).squeeze(-1)
        + translation[:, None]
    )
    return transformed


def _pose_disagreement(
    left_c2w: torch.Tensor,
    right_c2w: torch.Tensor,
    scene_scale: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-batch mean rotation error in degrees and center error, normalised.

    The center error is divided by the scene's own baseline so a ctx-32 scene
    spanning tens of units and a ctx-2 scene spanning fractions of one are read
    on the same axis (JP-1).
    """

    relative = torch.matmul(
        left_c2w[..., :3, :3].transpose(-1, -2), right_c2w[..., :3, :3]
    )
    cosine = (
        (relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1) / 2
    ).clamp(-1, 1)
    rotation_error = torch.rad2deg(torch.acos(cosine)).mean(dim=-1)
    center_error = (
        (left_c2w[..., :3, 3] - right_c2w[..., :3, 3])
        .square()
        .sum(dim=-1)
        .sqrt()
        .mean(dim=-1)
    ) / scene_scale.clamp_min(eps)
    return rotation_error, center_error


def align_joint_target_poses(
    joint_w2c: torch.Tensor,
    context_projection_c2w: torch.Tensor,
    dataset_target_c2w: torch.Tensor,
    joint_intrinsics: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor], dict[str, torch.Tensor]]:
    """The JP step: joint-pass target poses, shifted into the context frame.

    ``joint_w2c`` is [B, Vc + Vt, 3, 4] with the context views first, in the
    order they were concatenated for the joint pass.  ``context_projection_c2w``
    is [B, Vc, 4, 4] -- whatever cameras the geometry was actually unprojected
    with, which is the frame the Gaussians live in.  ``dataset_target_c2w`` is
    [B, Vt, 4, 4] and is used for two things and no others: as the fallback for
    invalid items, and as the reference the diagnostics are measured against.
    It never enters the returned poses for a valid item.

    Returns the target poses, the target intrinsics sliced out of
    ``joint_intrinsics`` (or None), and a diagnostics dict.
    """

    if joint_w2c.ndim != 4 or joint_w2c.shape[-2:] != (3, 4):
        raise ValueError(
            f"joint_w2c must have shape [B, V, 3, 4], got {tuple(joint_w2c.shape)}"
        )
    if context_projection_c2w.ndim != 4 or context_projection_c2w.shape[-2:] != (4, 4):
        raise ValueError("context_projection_c2w must have shape [B, Vc, 4, 4]")
    if dataset_target_c2w.ndim != 4 or dataset_target_c2w.shape[-2:] != (4, 4):
        raise ValueError("dataset_target_c2w must have shape [B, Vt, 4, 4]")

    num_context = context_projection_c2w.shape[1]
    num_target = dataset_target_c2w.shape[1]
    if joint_w2c.shape[0] != context_projection_c2w.shape[0] or (
        joint_w2c.shape[0] != dataset_target_c2w.shape[0]
    ):
        raise ValueError("joint, context and target cameras must share a batch size")
    if joint_w2c.shape[1] != num_context + num_target:
        raise ValueError(
            "the joint pass must cover context then target: expected "
            f"{num_context + num_target} views, got {joint_w2c.shape[1]}"
        )
    if joint_intrinsics is not None and joint_intrinsics.shape[:2] != joint_w2c.shape[:2]:
        raise ValueError("joint intrinsics must cover the same views as joint_w2c")

    working_dtype = torch.float32 if joint_w2c.dtype != torch.float64 else torch.float64
    joint = joint_w2c.detach().to(working_dtype)
    context = context_projection_c2w.detach().to(working_dtype)
    dataset_target = dataset_target_c2w.detach().to(working_dtype)

    scale, rotation, translation, valid = solve_similarity_transform(
        joint[:, :num_context], context, eps=eps
    )
    joint_c2w = poses_c2w_from_w2c(joint)
    aligned = apply_similarity_transform(joint_c2w, scale, rotation, translation)
    aligned_valid = valid & torch.isfinite(aligned).flatten(1).all(dim=1)

    aligned_target = torch.where(
        aligned_valid[:, None, None, None],
        aligned[:, num_context:],
        dataset_target,
    )

    # The scene's own scale, for JP-1's normalisation: the mean distance from a
    # context camera to the context centroid, read off the dataset cameras so
    # the axis does not move when the prediction does.
    centroid = context[..., :3, 3].mean(dim=1, keepdim=True)
    scene_scale = (context[..., :3, 3] - centroid).square().sum(-1).sqrt().mean(dim=1)

    context_rotation_error, context_center_error = _pose_disagreement(
        aligned[:, :num_context], context, scene_scale
    )
    target_rotation_error, target_center_error = _pose_disagreement(
        aligned_target, dataset_target, scene_scale
    )

    # How much of the solved transform is *not* a scale.  DA3-GS's two-pass
    # alignment (da3/docs/da3gs_twopass.md 2.2) keeps only the scale and leaves
    # the rotation alone, which is exact when both frames are pinned to the same
    # camera -- their dataloader pins context view 0 to the identity.  Here the
    # destination is the frame the geometry was unprojected in, which is not
    # that frame, so the rotation and the offset are solved too.  These two
    # numbers are what decides afterwards whether that extra generality was
    # doing any work, instead of the report arguing it (report 20.89.3).
    solved_angle = torch.rad2deg(
        torch.acos(
            (((rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1) / 2)).clamp(-1, 1)
        )
    )
    solved_offset = translation.square().sum(dim=-1).sqrt() / scene_scale.clamp_min(1e-12)

    diagnostics = {
        "joint_alignment_valid": aligned_valid,
        "joint_alignment_scale": scale,
        "joint_alignment_rotation_degrees": solved_angle,
        "joint_alignment_translation": solved_offset,
        "joint_context_rotation_error_degrees": context_rotation_error,
        "joint_context_center_error": context_center_error,
        "joint_target_rotation_error_degrees": target_rotation_error,
        "joint_target_center_error": target_center_error,
    }

    target_intrinsics = None
    if joint_intrinsics is not None:
        # Detached for the same reason the poses are: the render's cameras are
        # an autograd constant, so the photometric loss reaches the Gaussians
        # and nothing else (da3gs_twopass.md 2.3).
        target_intrinsics = joint_intrinsics[:, num_context:].detach()

    return (
        aligned_target.to(dataset_target_c2w.dtype),
        target_intrinsics,
        diagnostics,
    )
