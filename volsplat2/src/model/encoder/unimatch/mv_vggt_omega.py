from contextlib import nullcontext
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from ..common.vggt_lora import (
    inject_vggt_lora,
    iter_lora_parameters,
    merge_vggt_lora,
    set_vggt_lora_scale,
)


def _validate_metric_scale_inputs(
    predicted_w2c: torch.Tensor,
    target_c2w: torch.Tensor,
    eps: float,
) -> None:
    if predicted_w2c.ndim != 4 or predicted_w2c.shape[-2:] != (3, 4):
        raise ValueError(
            "predicted_w2c must have shape [B, V, 3, 4], "
            f"got {tuple(predicted_w2c.shape)}"
        )
    if target_c2w.ndim != 4 or target_c2w.shape[-2:] != (4, 4):
        raise ValueError(
            "target_c2w must have shape [B, V, 4, 4], "
            f"got {tuple(target_c2w.shape)}"
        )
    if predicted_w2c.shape[:2] != target_c2w.shape[:2]:
        raise ValueError("predicted and target cameras must have matching B and V")
    if predicted_w2c.shape[1] < 2:
        raise ValueError("metric scale alignment requires at least two context views")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if not torch.isfinite(predicted_w2c).all() or not torch.isfinite(target_c2w).all():
        raise ValueError("camera matrices used for scale alignment must be finite")


def compute_metric_scale(
    predicted_w2c: torch.Tensor,
    target_c2w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Estimate the per-scene scale from predicted and known camera baselines."""
    _validate_metric_scale_inputs(predicted_w2c, target_c2w, eps)

    rotation = predicted_w2c[..., :3]
    translation = predicted_w2c[..., 3]
    predicted_centers = -torch.matmul(
        rotation.transpose(-1, -2), translation.unsqueeze(-1)
    ).squeeze(-1)
    target_centers = target_c2w[..., :3, 3]

    scales = []
    for batch_idx in range(predicted_w2c.shape[0]):
        predicted_baselines = torch.pdist(predicted_centers[batch_idx])
        target_baselines = torch.pdist(target_centers[batch_idx])
        valid = (
            torch.isfinite(predicted_baselines)
            & torch.isfinite(target_baselines)
            & (predicted_baselines > eps)
            & (target_baselines > eps)
        )
        if not valid.any():
            raise ValueError(
                f"cannot align metric scale for batch {batch_idx}: "
                "all camera baselines are degenerate"
            )

        ratios = target_baselines[valid] / predicted_baselines[valid]
        scale = ratios.median()
        if not torch.isfinite(scale) or scale <= eps:
            raise ValueError(f"invalid metric scale for batch {batch_idx}: {scale}")
        scales.append(scale)

    return torch.stack(scales)


def compute_metric_scale_with_fallback(
    predicted_w2c: torch.Tensor,
    target_c2w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample scale, using one only for degenerate baselines."""
    _validate_metric_scale_inputs(predicted_w2c, target_c2w, eps)
    scales = []
    valid = []
    for batch_idx in range(predicted_w2c.shape[0]):
        try:
            scale = compute_metric_scale(
                predicted_w2c[batch_idx : batch_idx + 1],
                target_c2w[batch_idx : batch_idx + 1],
                eps=eps,
            )[0]
        except ValueError as error:
            if "all camera baselines are degenerate" not in str(error):
                raise
            scale = predicted_w2c.new_tensor(1.0)
            is_valid = False
        else:
            is_valid = True
        scales.append(scale)
        valid.append(is_valid)
    return torch.stack(scales), torch.tensor(
        valid,
        device=predicted_w2c.device,
        dtype=torch.bool,
    )


def _camera_centers_from_w2c(predicted_w2c: torch.Tensor) -> torch.Tensor:
    rotation = predicted_w2c[..., :3]
    translation = predicted_w2c[..., 3]
    return -torch.matmul(
        rotation.transpose(-1, -2), translation.unsqueeze(-1)
    ).squeeze(-1)


def align_predicted_cameras_sim3(
    predicted_w2c: torch.Tensor,
    target_c2w: torch.Tensor,
    scales: torch.Tensor,
    valid: torch.Tensor,
    *,
    robust_irls: bool = False,
    return_refined_scales: bool = False,
):
    """Align Omega camera poses to the dataset world coordinate system.

    Camera-center baselines determine scale, while the jointly predicted camera
    orientations remove the two-view rotational ambiguity of center-only Umeyama.
    Invalid samples fall back to the dataset poses and remain marked invalid by the
    caller, so every rank can finish the same forward/backward collectives.
    """
    _validate_metric_scale_inputs(predicted_w2c, target_c2w, eps=1e-12)
    batch_size, num_views = predicted_w2c.shape[:2]
    if tuple(scales.shape) != (batch_size,) or tuple(valid.shape) != (batch_size,):
        raise ValueError("scales and valid must contain one value per batch item")
    if valid.dtype != torch.bool:
        raise ValueError("valid must be boolean")

    predicted_rotation_c2w = predicted_w2c[..., :3].transpose(-1, -2)
    predicted_centers = _camera_centers_from_w2c(predicted_w2c)
    target_rotation_c2w = target_c2w[..., :3, :3]
    target_centers = target_c2w[..., :3, 3]

    alignment_valid = valid.clone()
    aligned_poses = target_c2w.clone()
    refined_scales = scales.clone()
    center_rmse = scales.new_zeros(batch_size)
    rotation_error_degrees = scales.new_zeros(batch_size)

    for batch_index in range(batch_size):
        if not bool(alignment_valid[batch_index]):
            continue

        relative_rotations = torch.matmul(
            target_rotation_c2w[batch_index],
            predicted_rotation_c2w[batch_index].transpose(-1, -2),
        )
        try:
            u, _, vh = torch.linalg.svd(relative_rotations.sum(dim=0))
        except RuntimeError:
            alignment_valid[batch_index] = False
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

        scale = scales[batch_index]
        rotated_centers = torch.matmul(
            orientation,
            predicted_centers[batch_index].unsqueeze(-1),
        ).squeeze(-1)
        offsets = target_centers[batch_index] - scale * rotated_centers
        translation = offsets.mean(dim=0) if num_views <= 2 else offsets.median(dim=0).values

        if robust_irls and num_views >= 4:
            s_init = scale
            p_c = predicted_centers[batch_index]
            t_c = target_centers[batch_index]
            for _ in range(5):
                r_cur = torch.matmul(orientation, predicted_rotation_c2w[batch_index])
                r_err = torch.matmul(target_rotation_c2w[batch_index].transpose(-1, -2), r_cur)
                cos_r = ((r_err.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
                ang_err = torch.acos(cos_r)
                rot_c = torch.matmul(orientation, p_c.unsqueeze(-1)).squeeze(-1)
                pos_err = torch.linalg.norm(t_c - (scale * rot_c + translation), dim=-1)
                sig_r = (1.4826 * ang_err.median()).clamp_min(1e-3)
                sig_t = (1.4826 * pos_err.median()).clamp_min(1e-3)
                w_r = (1.345 * sig_r / ang_err.clamp_min(1e-6)).clamp_max(1.0)
                w_t = (1.345 * sig_t / pos_err.clamp_min(1e-6)).clamp_max(1.0)
                w = (w_r * w_t).clamp_min(1e-4)
                w = w / w.sum().clamp_min(1e-8)
                try:
                    u_i, _, vh_i = torch.linalg.svd((relative_rotations * w[:, None, None]).sum(dim=0))
                    o_i = torch.matmul(u_i, vh_i)
                    c_i = torch.eye(3, device=u_i.device, dtype=u_i.dtype)
                    c_i[-1, -1] = torch.where(torch.det(o_i) < 0, o_i.new_tensor(-1.0), o_i.new_tensor(1.0))
                    o_i = torch.matmul(torch.matmul(u_i, c_i), vh_i)
                    if torch.isfinite(o_i).all():
                        orientation = o_i
                except RuntimeError:
                    break
                rot_c = torch.matmul(orientation, p_c.unsqueeze(-1)).squeeze(-1)
                mu_p = (w[:, None] * rot_c).sum(dim=0)
                mu_t = (w[:, None] * t_c).sum(dim=0)
                dp = rot_c - mu_p
                dt = t_c - mu_t
                denom_s = (w * (dp * dp).sum(dim=-1)).sum()
                num_s = (w * (dp * dt).sum(dim=-1)).sum()
                if torch.isfinite(denom_s) and denom_s > 1e-8 and num_s > 0:
                    s_new = (num_s / denom_s).clamp(min=0.5 * s_init, max=2.0 * s_init)
                    if torch.isfinite(s_new):
                        scale = s_new
                translation = mu_t - scale * mu_p

        refined_scales[batch_index] = scale
        rotated_centers = torch.matmul(
            orientation,
            predicted_centers[batch_index].unsqueeze(-1),
        ).squeeze(-1)
        aligned_centers = scale * rotated_centers + translation
        aligned_rotations = torch.matmul(
            orientation,
            predicted_rotation_c2w[batch_index],
        )

        if (
            not torch.isfinite(orientation).all()
            or not torch.isfinite(translation).all()
            or not torch.isfinite(aligned_centers).all()
            or not torch.isfinite(aligned_rotations).all()
        ):
            alignment_valid[batch_index] = False
            continue

        aligned_poses[batch_index, :, :3, :3] = aligned_rotations
        aligned_poses[batch_index, :, :3, 3] = aligned_centers
        center_rmse[batch_index] = (
            (aligned_centers - target_centers[batch_index])
            .square()
            .sum(dim=-1)
            .mean()
            .sqrt()
        )
        relative_error = torch.matmul(
            target_rotation_c2w[batch_index].transpose(-1, -2),
            aligned_rotations,
        )
        cosine = ((
            relative_error.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1
        ) / 2).clamp(-1, 1)
        rotation_error_degrees[batch_index] = torch.rad2deg(
            torch.acos(cosine)
        ).mean()

    if return_refined_scales:
        return (
            aligned_poses,
            center_rmse,
            rotation_error_degrees,
            alignment_valid,
            refined_scales,
        )
    return (
        aligned_poses,
        center_rmse,
        rotation_error_degrees,
        alignment_valid,
    )


def predicted_frame_cameras(
    predicted_w2c: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The frontend's own frame, kept at the frontend's own scale.

    Report 20.208.4 and 20.209.  ``predicted_camera_sim3`` reaches the sealed
    world inside the encoder, which means the voxel grid is built in the sealed
    world; the released systems build theirs in their own frame and are carried
    over afterwards by one similarity.  For a row that may sit beside those, ours
    has to be built in its own frame too.

    Only the pivot is imposed here, and it is a rigid change of origin onto the
    predicted first context camera.  No divisor is applied.  Report 20.209.3
    measured why, on two artifacts that predate this row.  Every length the
    encoder derives from the depth is covariant with the frame, so the frame's
    absolute scale changes nothing except through the one length that is not
    covariant, the lower clamp on the voxel edge; choosing a frame is therefore
    choosing how far that one constant drifts relative to the scene.  Dividing by
    a length read off the predicted camera centres is what the released yonosplat
    row does, and its own ``baseline_scale`` spans 23.33x across the 249 records
    of that row.  Leaving the frontend's scale alone makes the drift the frontend's
    own ``metric_scale``, which spans 6.89x across all 250.  The smaller of the two
    is also the one this code does not get to choose.

    Returns the camera-to-world stack ``[B, V, 4, 4]`` in that frame and the
    per-batch extent ``[B]``, the largest pairwise distance between the predicted
    camera centres.  The extent is not applied to anything, here or downstream:
    nothing divides by it.  It is returned so the frame a row was built in is
    readable from the row, and so the adapter can record per record whether that
    one clamp was reached.  Report 20.209.4 computed ahead of the run that it
    should not be, on any record, in either frame, and pre-registered that
    expectation; the recording is what turns the expectation into a fact.  Both
    quantities come from the frontend's output alone; the sealed cameras enter
    later and only to fit the similarity, which is what the ``P_sim3`` column
    licenses.
    """

    if predicted_w2c.ndim != 4 or predicted_w2c.shape[-2:] != (3, 4):
        raise ValueError(
            "predicted_w2c must have shape [B, V, 3, 4], "
            f"got {tuple(predicted_w2c.shape)}"
        )
    if predicted_w2c.shape[1] < 2:
        raise ValueError("the predicted frame requires at least two context views")
    if not torch.isfinite(predicted_w2c).all():
        raise ValueError("predicted cameras must be finite")

    batch_size, num_views = predicted_w2c.shape[:2]
    rotation = predicted_w2c[..., :3].transpose(-1, -2)
    centers = _camera_centers_from_w2c(predicted_w2c)

    camera_to_world = predicted_w2c.new_zeros(batch_size, num_views, 4, 4)
    camera_to_world[..., :3, :3] = rotation
    camera_to_world[..., :3, 3] = centers
    camera_to_world[..., 3, 3] = 1.0

    extents = []
    for batch_index in range(batch_size):
        distances = torch.cdist(
            centers[batch_index].double(), centers[batch_index].double()
        )
        extent = distances.max()
        if not torch.isfinite(extent) or extent <= eps:
            raise ValueError(
                f"predicted cameras of batch {batch_index} span no baseline, "
                "so the frame has no extent of its own"
            )
        extents.append(extent.to(predicted_w2c.dtype))
    extent = torch.stack(extents)

    pivot_inverse = torch.linalg.inv(camera_to_world[:, 0:1])
    return pivot_inverse @ camera_to_world, extent


def normalize_predicted_intrinsics(
    intrinsics_pixels: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Convert Omega's OpenCV pixel coordinates to VolSplat edge coordinates."""
    if intrinsics_pixels.ndim != 4 or intrinsics_pixels.shape[-2:] != (3, 3):
        raise ValueError("predicted intrinsics must have shape [B, V, 3, 3]")
    height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    if not torch.isfinite(intrinsics_pixels).all():
        raise ValueError("predicted intrinsics must be finite")

    normalized = intrinsics_pixels.clone()
    # encoding_to_camera already sets cx=W/2, cy=H/2 in edge coordinates (0.5000 exact)
    normalized[..., 0, :] /= width
    normalized[..., 1, :] /= height
    return normalized




@torch.no_grad()
def epipolar_refine_metric_scale(
    images: torch.Tensor,
    depth: torch.Tensor,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    """Parameter-free 2-stage coarse-to-fine 1D epipolar photometric+geometric metric scale alignment (~5-12ms).

    Refines the global metric scale multiplier of a scale-ambiguous depth frontend
    against provided posed cameras without relying on noisy 2-view predicted translation norms.
    """
    b, v, _, hh, ww = images.shape
    if v < 2 or intrinsics is None or extrinsics is None:
        return torch.ones(b, device=images.device, dtype=torch.float32)
    hs, ws = 64, max(64, int(round(64.0 * ww / max(hh, 1))))
    im_s = F.interpolate(images.reshape(b * v, 3, hh, ww).float(), size=(hs, ws), mode="bilinear", align_corners=False).reshape(b, v, 3, hs, ws)
    d_s = F.interpolate(depth.reshape(b * v, 1, hh, ww).float(), size=(hs, ws), mode="bilinear", align_corners=False).reshape(b, v, hs, ws)
    ys = (torch.arange(hs, device=images.device, dtype=torch.float32) + 0.5) / hs
    xs = (torch.arange(ws, device=images.device, dtype=torch.float32) + 0.5) / ws
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    uv1 = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1).reshape(-1, 3)

    def _eval_alphas(bi: int, sym_pairs: list[tuple[int, int]], alphas: torch.Tensor) -> torch.Tensor:
        ns = alphas.shape[0]
        total_err = torch.zeros(ns, device=images.device, dtype=torch.float32)
        total_w = torch.zeros(ns, device=images.device, dtype=torch.float32)
        for src, dst in sym_pairs:
            K_src = intrinsics[bi, src].float()
            K_dst = intrinsics[bi, dst].float()
            rel = torch.linalg.inv(extrinsics[bi, dst].float()) @ extrinsics[bi, src].float()
            R_rel = rel[:3, :3]
            t_rel = rel[:3, 3]
            rays_src = (torch.linalg.inv(K_src) @ uv1.T).T
            pts_src = rays_src * d_s[bi, src].reshape(-1, 1)
            Rpts = pts_src @ R_rel.T
            p_dst = alphas[:, None, None] * Rpts[None] + t_rel[None, None]
            z_dst = p_dst[..., 2]
            valid_z = z_dst > 0.05
            inv_z = 1.0 / z_dst.clamp_min(0.05)
            u_dst = K_dst[0, 0] * (p_dst[..., 0] * inv_z) + K_dst[0, 2]
            v_dst = K_dst[1, 1] * (p_dst[..., 1] * inv_z) + K_dst[1, 2]
            in_b = valid_z & (u_dst > 0.02) & (u_dst < 0.98) & (v_dst > 0.02) & (v_dst < 0.98)
            grid = torch.stack([u_dst * 2.0 - 1.0, v_dst * 2.0 - 1.0], dim=-1).view(ns, hs, ws, 2)
            dst_im_rep = im_s[bi, dst : dst + 1].expand(ns, -1, -1, -1)
            dst_d_rep = d_s[bi, dst : dst + 1, None].expand(ns, -1, -1, -1)
            warped_im = F.grid_sample(dst_im_rep, grid, mode="bilinear", padding_mode="border", align_corners=False)
            warped_d = F.grid_sample(dst_d_rep, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1) * alphas[:, None, None]
            rgb_err = (warped_im - im_s[bi, src : src + 1]).abs().mean(dim=1).reshape(ns, -1).clamp_max(0.25)
            geo_err = torch.abs(torch.log(z_dst.clamp_min(0.05) / warped_d.reshape(ns, -1).clamp_min(0.05))).clamp_max(0.35)
            w_m = in_b.float()
            total_err += ((rgb_err + 0.5 * geo_err) * w_m).sum(dim=1)
            total_w += w_m.sum(dim=1)
        return torch.where(total_w > 100.0, total_err / total_w.clamp_min(1.0), torch.full_like(total_err, 1e9))

    coarse_log = torch.linspace(-0.60, 0.60, 25, device=images.device, dtype=torch.float32)
    coarse_alphas = torch.exp(coarse_log)
    fine_offsets = torch.linspace(-0.06, 0.06, 13, device=images.device, dtype=torch.float32)
    out_alphas = []
    for bi in range(b):
        step = max(1, (v - 1) // 6)
        pairs = [(i, min(v - 1, i + step)) for i in range(0, v - 1, step)][:6]
        sym_pairs = pairs + [(j, i) for i, j in pairs]
        err_c = _eval_alphas(bi, sym_pairs, coarse_alphas)
        if float(err_c.min().item()) >= 1e8:
            out_alphas.append(torch.tensor(1.0, device=images.device, dtype=torch.float32))
            continue
        best_c = int(torch.argmin(err_c).item())
        fine_alphas = torch.exp(coarse_log[best_c] + fine_offsets)
        err_f = _eval_alphas(bi, sym_pairs, fine_alphas)
        best_f = int(torch.argmin(err_f).item())
        out_alphas.append(fine_alphas[best_f])
    return torch.stack(out_alphas)


def _compute_vggt_hw(
    height: int,
    width: int,
    max_long_side: Optional[int],
    patch_size: int,
) -> tuple[int, int]:
    if max_long_side is None or max_long_side <= 0 or max(height, width) <= max_long_side:
        return height, width
    scale = float(max_long_side) / float(max(height, width))
    h_new = max(patch_size, int(round(height * scale / patch_size)) * patch_size)
    w_new = max(patch_size, int(round(width * scale / patch_size)) * patch_size)
    return min(h_new, height), min(w_new, width)


class MultiViewDepthVGGTOmega(nn.Module):
    """Adapt the official VGGT-Omega model to VolSplat's depth interface."""

    patch_size = 16

    def __init__(
        self,
        align_metric_scale: bool = True,
        scale_epsilon: float = 1e-6,
        activation_checkpointing: bool = False,
        pretrained: Optional[nn.Module] = None,
        max_depth_bound_fraction: float = 1.0,
        geometry_mode: Literal[
            "dataset_camera_scaled_depth",
            "predicted_camera_sim3",
            "predicted_camera_native",
        ] = "dataset_camera_scaled_depth",
        spatial_feature_dtype: Literal["fp32", "bf16", "fp16"] = "fp32",
        lora_enabled: bool = False,
        lora_r: int = 32,
        lora_alpha: float = 32.0,
        lora_patch_embed_start: int = 12,
        dense_head_chunk_size: int = 4,
        max_long_side: Optional[int] = None,
        dense_head_bf16: bool = False,
        spatial_feature_skip_upsample: bool = False,
        epipolar_metric_scale_refine: bool = False,
        sim3_robust_irls: bool = False,
        unfreeze_camera_head: bool = False,
        cam_loss_weight: float = 0.25,
        cam_prox_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if (
            isinstance(max_depth_bound_fraction, bool)
            or not isinstance(max_depth_bound_fraction, (int, float))
            or not 0 < max_depth_bound_fraction <= 1
        ):
            raise ValueError(
                "max_depth_bound_fraction must be a number in (0, 1], got "
                f"{max_depth_bound_fraction!r}"
            )
        if pretrained is None:
            try:
                from vggt_omega.models import VGGTOmega
            except ImportError as exc:
                raise ImportError(
                    "VGGT-Omega is not installed. Install the pinned dependency from "
                    "volsplat.yml before constructing EncoderVolSplat."
                ) from exc
            pretrained = VGGTOmega()

        self.pretrained = pretrained
        self.align_metric_scale = align_metric_scale
        self.scale_epsilon = scale_epsilon
        self.activation_checkpointing = activation_checkpointing
        self.max_depth_bound_fraction = float(max_depth_bound_fraction)
        if geometry_mode not in (
            "dataset_camera_scaled_depth",
            "predicted_camera_sim3",
            "predicted_camera_native",
        ):
            raise ValueError(f"Unsupported VGGT geometry mode: {geometry_mode}")
        if geometry_mode == "predicted_camera_sim3" and not align_metric_scale:
            raise ValueError("predicted_camera_sim3 requires metric scale alignment")
        # The mirror image of the line above, and the reason this mode exists.
        # Metric scale alignment reads the dataset's extrinsics to put the
        # predicted depth on the sealed frame's scale, and a frame that has
        # already borrowed the sealed scale is not the frontend's own frame any
        # more.  This mode keeps the scale the frontend produced, so the two are
        # mutually exclusive by construction rather than by a caller remembering
        # to turn one off.
        if geometry_mode == "predicted_camera_native" and align_metric_scale:
            raise ValueError(
                "predicted_camera_native keeps the frontend's own scale and must "
                "not also align metric scale against the dataset extrinsics"
            )
        self.geometry_mode = geometry_mode
        # Stored as a dtype rather than a string so the forward path does no
        # lookup, and as `None` for fp32 so the default path reaches the same
        # `features.append` the sealed arms ran with no cast in between.
        spatial_feature_dtypes = {
            "fp32": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }
        if spatial_feature_dtype not in spatial_feature_dtypes:
            raise ValueError(
                "spatial_feature_dtype must be one of "
                f"{sorted(spatial_feature_dtypes)}, got {spatial_feature_dtype!r}"
            )
        self.spatial_feature_dtype = spatial_feature_dtypes[spatial_feature_dtype]
        self.lora_enabled = bool(lora_enabled)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_patch_embed_start = int(lora_patch_embed_start)
        self.dense_head_chunk_size = max(1, int(dense_head_chunk_size))
        self.max_long_side = None if max_long_side is None else int(max_long_side)
        self.dense_head_bf16 = bool(dense_head_bf16)
        self.spatial_feature_skip_upsample = bool(spatial_feature_skip_upsample)
        self.epipolar_metric_scale_refine = bool(epipolar_metric_scale_refine)
        self.sim3_robust_irls = bool(sim3_robust_irls)
        self.unfreeze_camera_head = bool(unfreeze_camera_head)
        self.cam_loss_weight = float(cam_loss_weight)
        self.cam_prox_weight = float(cam_prox_weight)
        self._cam_head_init_params = None
        self._last_cam_loss = None
        self._checkpointed_aggregator_validated = False
        self._lora_modules = []
        if self.lora_enabled:
            self._lora_modules = inject_vggt_lora(
                self.pretrained,
                r=self.lora_r,
                alpha=self.lora_alpha,
                patch_embed_start_block=self.lora_patch_embed_start,
            )
        self._frozen = False
        self.set_frozen(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen or self.lora_enabled:
            self.pretrained.eval()
        return self

    def set_lora_scale(self, scale: float) -> int:
        return set_vggt_lora_scale(self.pretrained, float(scale))

    def merge_lora_weights(self) -> int:
        merged = merge_vggt_lora(self.pretrained)
        self._lora_modules = []
        self.lora_enabled = False
        return merged

    def set_frozen(self, frozen: bool) -> int:
        """Freeze the model; in LoRA mode only LoRA A/B weights become trainable."""
        self._frozen = frozen
        if self.lora_enabled:
            for parameter in self.pretrained.parameters():
                parameter.requires_grad = False
            if not frozen:
                for parameter in iter_lora_parameters(self.pretrained):
                    parameter.requires_grad = True
            self.pretrained.eval()
            if frozen:
                return sum(p.numel() for p in self.pretrained.parameters())
            return sum(p.numel() for p in iter_lora_parameters(self.pretrained) if p.requires_grad)
        for parameter in self.pretrained.parameters():
            parameter.requires_grad = not frozen

        camera_head = getattr(self.pretrained, "camera_head", None)
        if camera_head is not None:
            for parameter in camera_head.parameters():
                parameter.requires_grad = bool(self.unfreeze_camera_head)
            if self.unfreeze_camera_head:
                self._cam_head_init_params = [
                    p.detach().float().clone() for p in camera_head.parameters()
                ]

        dense_head = getattr(self.pretrained, "dense_head", None)
        confidence_head = getattr(dense_head, "proj_conf", None)
        if confidence_head is not None:
            for parameter in confidence_head.parameters():
                parameter.requires_grad = False

        if frozen:
            self.pretrained.eval()
        return sum(
            parameter.numel()
            for parameter in self.pretrained.parameters()
            if parameter.requires_grad == (not frozen)
        )

    def frontend_telemetry_modules(self) -> dict[str, nn.Module]:
        """Frontend submodules `on_after_backward` watches for gradient flow.

        The keys are metric names.  These two are what every sealed Omega row
        logged under `grad_norm/vggt_aggregator` and `grad_norm/vggt_dense_head`,
        so they are fixed strings rather than anything derived -- renaming them
        would silently split one metric series into two.

        Frozen, both have no trainable parameters and the caller skips them;
        the entries exist so that an *unfrozen* frontend is watched too, which
        is the only configuration where a non-finite gradient here would
        otherwise go unnoticed.
        """

        if self.lora_enabled:
            return {"lora": self.pretrained.aggregator}
        mods = {
            "vggt_aggregator": self.pretrained.aggregator,
            "vggt_dense_head": self.pretrained.dense_head,
        }
        if self.unfreeze_camera_head and getattr(self.pretrained, "camera_head", None) is not None:
            mods["vggt_camera_head"] = self.pretrained.camera_head
        return mods

    def load_pretrained(self, checkpoint_path: str | Path):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"VGGT-Omega checkpoint not found: {checkpoint_path}")

        load_kwargs = {
            "map_location": "cpu",
            "weights_only": True,
            "mmap": True,
        }
        try:
            state_dict = torch.load(checkpoint_path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("weights_only")
            load_kwargs.pop("mmap")
            state_dict = torch.load(checkpoint_path, **load_kwargs)

        if not isinstance(state_dict, dict):
            raise TypeError(
                "VGGT-Omega checkpoint must contain a state dict, "
                f"got {type(state_dict).__name__}"
            )
        if self.lora_enabled:
            incompatible = self.pretrained.load_state_dict(state_dict, strict=False)
            bad_missing = [k for k in incompatible.missing_keys if not k.endswith(('.lora_A', '.lora_B'))]
            if bad_missing or incompatible.unexpected_keys:
                raise RuntimeError(f'VGGT-Omega LoRA load mismatch: missing={bad_missing[:8]}, unexpected={incompatible.unexpected_keys[:8]}')
        else:
            incompatible = self.pretrained.load_state_dict(state_dict, strict=True)
        return incompatible.missing_keys, incompatible.unexpected_keys

    @staticmethod
    def _require_attributes(component: object, names: tuple[str, ...], label: str) -> None:
        missing = [name for name in names if not hasattr(component, name)]
        if missing:
            raise RuntimeError(
                "VGGT-Omega activation checkpointing is incompatible with the "
                f"installed {label}: missing {', '.join(missing)}"
            )

    def _validate_checkpointed_aggregator(self) -> None:
        aggregator = self.pretrained.aggregator
        self._require_attributes(
            aggregator,
            (
                "_resnet_mean",
                "_resnet_std",
                "patch_embed",
                "camera_token",
                "register_token",
                "patch_token_start",
                "rope_embed",
                "frame_blocks",
                "inter_frame_blocks",
                "inter_frame_attention_types",
                "cached_layer_indices",
                "depth",
                "patch_size",
                "_run_frame_block",
                "_run_inter_frame_attention_block",
            ),
            "aggregator",
        )

        depth = aggregator.depth
        if not isinstance(depth, int) or depth <= 0:
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires aggregator.depth "
                f"to be a positive integer, got {depth!r}"
            )
        for name in (
            "frame_blocks",
            "inter_frame_blocks",
            "inter_frame_attention_types",
        ):
            value = getattr(aggregator, name)
            if not hasattr(value, "__len__") or len(value) != depth:
                raise RuntimeError(
                    "VGGT-Omega activation checkpointing requires "
                    f"len(aggregator.{name}) == aggregator.depth ({depth})"
                )
        if any(
            attention_type not in ("global", "register")
            for attention_type in aggregator.inter_frame_attention_types
        ):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing only supports global/register "
                "inter-frame attention"
            )
        if any(
            not isinstance(index, int) or index < 0 or index >= depth
            for index in aggregator.cached_layer_indices
        ):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing found an invalid cached layer index"
            )
        for name in ("rope_embed", "_run_frame_block", "_run_inter_frame_attention_block"):
            if not callable(getattr(aggregator, name)):
                raise RuntimeError(
                    "VGGT-Omega activation checkpointing requires callable "
                    f"aggregator.{name}"
                )
        for name in ("frame_blocks", "inter_frame_blocks"):
            if any(not callable(block) for block in getattr(aggregator, name)):
                raise RuntimeError(
                    "VGGT-Omega activation checkpointing requires every "
                    f"aggregator.{name} entry to be callable"
                )

        dino = aggregator.patch_embed
        self._require_attributes(
            dino,
            (
                "blocks",
                "chunked_blocks",
                "prepare_tokens_with_masks",
                "rope_embed",
                "norm",
                "n_storage_tokens",
                "untie_cls_and_patch_norms",
                "untie_global_and_local_cls_norm",
            ),
            "DINO patch embedder",
        )
        if dino.chunked_blocks:
            raise RuntimeError(
                "VGGT-Omega activation checkpointing does not support chunked DINO blocks"
            )
        if not hasattr(dino.blocks, "__len__") or len(dino.blocks) == 0:
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires non-empty DINO blocks"
            )
        if not callable(dino.prepare_tokens_with_masks):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires callable DINO "
                "prepare_tokens_with_masks"
            )
        if dino.rope_embed is not None and not callable(dino.rope_embed):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires callable DINO rope_embed"
            )
        if not callable(dino.norm) or any(not callable(block) for block in dino.blocks):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires callable DINO norm/blocks"
            )
        if dino.untie_cls_and_patch_norms and not hasattr(dino, "cls_norm"):
            raise RuntimeError(
                "VGGT-Omega activation checkpointing requires DINO cls_norm when "
                "class and patch normalizations are untied"
            )

    @staticmethod
    def _slice_expand_and_flatten(
        token_tensor: torch.Tensor,
        batch_size: int,
        num_frames: int,
    ) -> torch.Tensor:
        first_frame_token = token_tensor[:, 0:1].expand(
            batch_size, 1, *token_tensor.shape[2:]
        )
        other_frame_tokens = token_tensor[:, 1:].expand(
            batch_size, num_frames - 1, *token_tensor.shape[2:]
        )
        tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
        return tokens.view(batch_size * num_frames, *tokens.shape[2:])

    @staticmethod
    def _checkpoint_block(
        block: nn.Module,
        tokens: torch.Tensor,
        rope_sincos: Optional[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if rope_sincos is None:
            return activation_checkpoint(block, tokens, None, use_reentrant=False)

        rope_sin, rope_cos = rope_sincos

        def run_block(
            current_tokens: torch.Tensor,
            current_rope_sin: torch.Tensor,
            current_rope_cos: torch.Tensor,
        ) -> torch.Tensor:
            return block(current_tokens, (current_rope_sin, current_rope_cos))

        return activation_checkpoint(
            run_block,
            tokens,
            rope_sin,
            rope_cos,
            use_reentrant=False,
        )

    def _run_dino_checkpointed(self, images: torch.Tensor) -> torch.Tensor:
        dino = self.pretrained.aggregator.patch_embed
        tokens, patch_grid_size = dino.prepare_tokens_with_masks(images, masks=None)
        if (
            not isinstance(patch_grid_size, tuple)
            or len(patch_grid_size) != 2
        ):
            raise RuntimeError(
                "VGGT-Omega DINO prepare_tokens_with_masks returned an invalid grid size"
            )

        patch_height, patch_width = patch_grid_size
        freeze_until = self.lora_patch_embed_start if self.lora_enabled else 0
        rope_sincos = (
            dino.rope_embed(H=patch_height, W=patch_width)
            if dino.rope_embed is not None
            else None
        )
        for block_i, block in enumerate(dino.blocks):
            if block_i < freeze_until:
                with torch.no_grad():
                    tokens = block(tokens, rope_sincos)
                if block_i == freeze_until - 1:
                    tokens = tokens.detach()
            else:
                tokens = self._checkpoint_block(block, tokens, rope_sincos)

        prefix_length = dino.n_storage_tokens + 1
        if dino.untie_cls_and_patch_norms:
            patch_tokens = dino.norm(tokens[:, prefix_length:])
        elif dino.untie_global_and_local_cls_norm:
            # This is the single global image path (index zero in the official loop).
            patch_tokens = dino.norm(tokens[:, prefix_length:])
        else:
            patch_tokens = dino.norm(tokens)[:, prefix_length:]
        return patch_tokens

    def _run_aggregator_checkpointed(
        self,
        images: torch.Tensor,
    ) -> tuple[list[Optional[torch.Tensor]], int]:
        if not getattr(self, "_checkpointed_aggregator_validated", False):
            self._validate_checkpointed_aggregator()
            self._checkpointed_aggregator_validated = True
        aggregator = self.pretrained.aggregator
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")

        images = (images - aggregator._resnet_mean) / aggregator._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)
        camera_token = self._slice_expand_and_flatten(
            aggregator.camera_token, batch_size, num_frames
        )
        register_token = self._slice_expand_and_flatten(
            aggregator.register_token, batch_size, num_frames
        )
        patch_tokens = self._run_dino_checkpointed(images)
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape

        patch_grid_size = (
            height // aggregator.patch_size,
            width // aggregator.patch_size,
        )
        with torch.no_grad():
            rope_sin, rope_cos = aggregator.rope_embed(
                H=patch_grid_size[0], W=patch_grid_size[1]
            )
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )

        outputs: list[Optional[torch.Tensor]] = []
        for block_idx in range(aggregator.depth):

            def run_frame_block(
                current_tokens: torch.Tensor,
                *,
                current_block_idx: int = block_idx,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return aggregator._run_frame_block(
                    current_tokens,
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                    current_block_idx,
                    frame_rope,
                )

            tokens, frame_tokens = activation_checkpoint(
                run_frame_block,
                tokens,
                use_reentrant=False,
            )

            def run_inter_frame_block(
                current_tokens: torch.Tensor,
                *,
                current_block_idx: int = block_idx,
                attention_type: str = aggregator.inter_frame_attention_types[block_idx],
            ) -> torch.Tensor:
                return aggregator._run_inter_frame_attention_block(
                    current_tokens,
                    batch_size,
                    num_frames,
                    num_tokens,
                    embed_dim,
                    current_block_idx,
                    attention_type,
                )

            tokens = activation_checkpoint(
                run_inter_frame_block,
                tokens,
                use_reentrant=False,
            )
            if block_idx in aggregator.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)

        return outputs, aggregator.patch_token_start

    def _run_aggregator(self, images: torch.Tensor):
        grad_context = nullcontext() if not self._frozen else torch.no_grad()
        with grad_context:
            use_checkpointing = (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and not self._frozen
            )
            if images.is_cuda:
                amp_dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    if use_checkpointing:
                        return self._run_aggregator_checkpointed(images)
                    return self.pretrained.aggregator(images)
            if use_checkpointing:
                return self._run_aggregator_checkpointed(images)
            return self.pretrained.aggregator(images)

    @staticmethod
    def _spatial_features(
        aggregated_tokens_list,
        layer_indices,
        patch_token_start: int,
        batch_size: int,
        num_views: int,
        height: int,
        width: int,
        norm: nn.Module,
        feature_dtype: Optional[torch.dtype] = None,
        skip_upsample: bool = False,
    ) -> list[torch.Tensor]:
        patch_height = height // MultiViewDepthVGGTOmega.patch_size
        patch_width = width // MultiViewDepthVGGTOmega.patch_size
        target_size = (height // 8, width // 8)
        features = []

        for layer_idx in layer_indices:
            tokens = aggregated_tokens_list[layer_idx]
            if tokens is None:
                raise ValueError(f"VGGT-Omega did not cache required layer {layer_idx}")
            tokens = tokens[:, :, patch_token_start:]
            expected_tokens = patch_height * patch_width
            if tokens.shape[2] != expected_tokens:
                raise ValueError(
                    f"layer {layer_idx} has {tokens.shape[2]} patch tokens, "
                    f"expected {expected_tokens} for image size {(height, width)}"
                )
            tokens = tokens.float().reshape(
                batch_size * num_views,
                expected_tokens,
                tokens.shape[-1],
            )
            # Match the official DenseHead feature path exactly. The cached
            # aggregator tokens are not normalized and their distribution varies
            # substantially across layers and during sparse-regressor training.
            tokens = norm(tokens)
            feature = tokens.permute(0, 2, 1).reshape(
                batch_size * num_views,
                tokens.shape[-1],
                patch_height,
                patch_width,
            )
            if not skip_upsample:
                feature = F.interpolate(
                    feature.float(),
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
            # This is the tensor the frozen frontend hands downstream, and at 32
            # context views it is the largest single thing the voxel path has to
            # hold: [V, 2048, H/8, W/8] per layer, four layers, 7.5 GiB in fp32
            # at 512x960.  The aggregator that produced these tokens ran under
            # `torch.autocast(bfloat16)`, so the fp32 above is an upcast of bf16
            # data and carries no information the frontend did not already
            # round away.
            #
            # The cast is placed *here*, after the normalisation and the
            # bilinear resample, on purpose.  Both of those still run in fp32,
            # so their arithmetic is unchanged and only the stored result is
            # rounded; casting earlier would additionally resample in bf16,
            # which is a different and worse trade.  `None` keeps fp32 and is
            # the default, so every sealed evaluation identity reproduces
            # bit-for-bit without knowing this parameter exists.
            if feature_dtype is not None:
                feature = feature.to(feature_dtype)
            features.append(feature.contiguous())
        return features

    def _run_camera_head(
        self,
        aggregated_tokens_list,
        patch_token_start: int,
        image_size: tuple[int, int],
        *,
        device_type: str,
        build_intrinsics: bool,
    ):
        """The camera head, in one place so `forward` and the joint pass agree.

        Extracted verbatim from `forward` so report 20.87's joint pose pass runs
        the *same* head under the *same* contexts.  Two spellings of "ask Omega
        for the cameras" would be two chances to disagree about autocast or
        grad, and the JP alignment's whole premise is that the two passes'
        cameras are commensurable.
        """

        cam_grad_ctx = (
            nullcontext()
            if (self.unfreeze_camera_head and self.training and torch.is_grad_enabled())
            else torch.no_grad()
        )
        with cam_grad_ctx:
            with torch.autocast(device_type=device_type, enabled=False):
                cam_tokens = [t.detach() if t is not None else None for t in aggregated_tokens_list]
                pose_encoding = self.pretrained.camera_head(
                    cam_tokens,
                    patch_token_start=patch_token_start,
                )
            from vggt_omega.utils.pose_enc import encoding_to_camera

            predicted_w2c, predicted_intrinsics = encoding_to_camera(
                pose_encoding,
                image_size,
                build_intrinsics=build_intrinsics,
            )
        return pose_encoding, predicted_w2c, predicted_intrinsics

    @torch.no_grad()
    def predict_cameras(self, images: torch.Tensor) -> dict:
        """Report 20.87's joint pass: cameras for every view, nothing else.

        The dense head is *not* run.  The joint pass exists to place the target
        views in the frontend's own frame; its depth would be thrown away, and
        the dense head over `V_ctx + V_tgt` views is the expensive half.  What
        remains -- the aggregator's joint attention over all the views, then the
        camera head -- is the part that actually makes the target pose depend on
        having seen the context.
        """

        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(f"images must have shape [B, V, 3, H, W], got {tuple(images.shape)}")
        height, width = images.shape[-2:]
        vggt_h, vggt_w = _compute_vggt_hw(height, width, self.max_long_side, self.patch_size)
        if vggt_h % self.patch_size or vggt_w % self.patch_size:
            raise ValueError(
                f"VGGT-Omega requires H and W divisible by {self.patch_size}, "
                f"got {(vggt_h, vggt_w)}"
            )
        if (vggt_h, vggt_w) != (height, width):
            b_pc, v_pc = images.shape[:2]
            vggt_images = F.interpolate(
                images.reshape(b_pc * v_pc, 3, height, width),
                size=(vggt_h, vggt_w),
                mode="bilinear",
                align_corners=False,
            ).reshape(b_pc, v_pc, 3, vggt_h, vggt_w)
        else:
            vggt_images = images

        aggregated_tokens_list, patch_token_start = self._run_aggregator(vggt_images)
        _, predicted_w2c, predicted_intrinsics = self._run_camera_head(
            aggregated_tokens_list,
            patch_token_start,
            (vggt_h, vggt_w),
            device_type=images.device.type,
            build_intrinsics=True,
        )
        return {
            "predicted_w2c": predicted_w2c,
            "predicted_intrinsics": predicted_intrinsics,
            "normalized_intrinsics": normalize_predicted_intrinsics(
                predicted_intrinsics.float(), (vggt_h, vggt_w)
            ),
        }

    def _run_dense_head_checkpointed(
        self,
        aggregated_tokens_list,
        images: torch.Tensor,
        patch_token_start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dense_head = self.pretrained.dense_head
        device_type = images.device.type
        num_frames = images.shape[1]
        chunk_size = max(1, int(getattr(self, "dense_head_chunk_size", 4)))
        cached_indices = [i for i, t in enumerate(aggregated_tokens_list) if t is not None]
        cached_tensors = tuple(aggregated_tokens_list[i] for i in cached_indices)
        total_len = len(aggregated_tokens_list)

        depth_chunks = []
        conf_chunks = []
        for s in range(0, num_frames, chunk_size):
            e = min(num_frames, s + chunk_size)

            def _chunk_fn(*tensors, _s=s, _e=e):
                tok_list = [None] * total_len
                for idx_pos, layer_idx in enumerate(cached_indices):
                    tok_list[layer_idx] = tensors[idx_pos]
                with torch.autocast(device_type=device_type, enabled=False):
                    return dense_head._forward_impl(
                        tok_list,
                        images,
                        patch_token_start,
                        _s,
                        _e,
                    )

            d_c, c_c = activation_checkpoint(
                _chunk_fn,
                *cached_tensors,
                use_reentrant=False,
            )
            depth_chunks.append(d_c)
            conf_chunks.append(c_c)
        return torch.cat(depth_chunks, dim=1), torch.cat(conf_chunks, dim=1)

    @torch.no_grad()
    def predict_frozen_base_depth(
        self,
        images: torch.Tensor,
        extrinsics: Optional[torch.Tensor] = None,
        near: Optional[torch.Tensor] = None,
        far: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-VRAM frozen-teacher depth D_base computed with LoRA scale=0.0 under no_grad."""
        batch_size, num_views, _, height, width = images.shape
        vggt_h, vggt_w = _compute_vggt_hw(height, width, self.max_long_side, self.patch_size)
        if (vggt_h, vggt_w) != (height, width):
            vggt_images = F.interpolate(
                images.reshape(batch_size * num_views, 3, height, width),
                size=(vggt_h, vggt_w),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_size, num_views, 3, vggt_h, vggt_w)
        else:
            vggt_images = images
        self.set_lora_scale(0.0)
        try:
            if images.is_cuda:
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    aggregated_tokens_list, patch_token_start = self.pretrained.aggregator(vggt_images)
            else:
                aggregated_tokens_list, patch_token_start = self.pretrained.aggregator(vggt_images)

            dh_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if (self.dense_head_bf16 and images.is_cuda)
                else torch.autocast(device_type=images.device.type, enabled=False)
            )
            with dh_ctx:
                depth, _ = self.pretrained.dense_head(
                    aggregated_tokens_list,
                    images=vggt_images,
                    patch_token_start=patch_token_start,
                )
            depth = depth.squeeze(-1).float()
            if (vggt_h, vggt_w) != (height, width):
                depth = F.interpolate(
                    depth.reshape(batch_size * num_views, 1, vggt_h, vggt_w),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(batch_size, num_views, height, width)

            _, predicted_w2c, _ = self._run_camera_head(
                aggregated_tokens_list,
                patch_token_start,
                (height, width),
                device_type=images.device.type,
                build_intrinsics=False,
            )
            if (
                self.align_metric_scale
                and self.geometry_mode != "predicted_camera_native"
                and extrinsics is not None
            ):
                metric_scale, _ = compute_metric_scale_with_fallback(
                    predicted_w2c.detach().float(),
                    extrinsics.detach().float(),
                    eps=self.scale_epsilon,
                )
                metric_scale = metric_scale.to(device=depth.device, dtype=depth.dtype)
                depth = depth * metric_scale[:, None, None, None]

            clamp_is_commensurate = self.geometry_mode != "predicted_camera_native"
            if near is not None and far is not None and clamp_is_commensurate:
                near_t = near.to(device=depth.device, dtype=depth.dtype)[..., None, None]
                far_t = far.to(device=depth.device, dtype=depth.dtype)[..., None, None]
                depth = torch.maximum(torch.minimum(depth, far_t), near_t)
            return depth.detach()
        finally:
            self.set_lora_scale(1.0)

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: Optional[torch.Tensor] = None,
        extrinsics: Optional[torch.Tensor] = None,
        near: Optional[torch.Tensor] = None,
        far: Optional[torch.Tensor] = None,
        **_: object,
    ) -> dict:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(f"images must have shape [B, V, 3, H, W], got {images.shape}")

        batch_size, num_views, _, height, width = images.shape
        vggt_h, vggt_w = _compute_vggt_hw(height, width, self.max_long_side, self.patch_size)
        if vggt_h % self.patch_size or vggt_w % self.patch_size:
            raise ValueError(
                f"VGGT-Omega requires H and W divisible by {self.patch_size}, "
                f"got {(vggt_h, vggt_w)}"
            )
        if (vggt_h, vggt_w) != (height, width):
            vggt_images = F.interpolate(
                images.reshape(batch_size * num_views, 3, height, width),
                size=(vggt_h, vggt_w),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_size, num_views, 3, vggt_h, vggt_w)
        else:
            vggt_images = images

        aggregated_tokens_list, patch_token_start = self._run_aggregator(vggt_images)
        dense_grad_context = nullcontext() if not self._frozen else torch.no_grad()
        use_dense_ckpt = (
            self.activation_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and not self._frozen
        )
        with dense_grad_context:
            if use_dense_ckpt:
                depth, depth_conf = self._run_dense_head_checkpointed(
                    aggregated_tokens_list,
                    vggt_images,
                    patch_token_start,
                )
            else:
                dh_bf16 = self.dense_head_bf16 and images.is_cuda
                dh_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if dh_bf16
                    else torch.autocast(device_type=images.device.type, enabled=False)
                )
                with dh_ctx:
                    depth, depth_conf = self.pretrained.dense_head(
                        aggregated_tokens_list,
                        images=vggt_images,
                        patch_token_start=patch_token_start,
                    )

        if depth.shape[-1:] != (1,):
            raise ValueError(f"unexpected VGGT-Omega depth shape: {tuple(depth.shape)}")
        depth = depth.squeeze(-1).float()
        depth_conf = depth_conf.float()
        if (vggt_h, vggt_w) != (height, width):
            depth = F.interpolate(
                depth.reshape(batch_size * num_views, 1, vggt_h, vggt_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_size, num_views, height, width)
            depth_conf = F.interpolate(
                depth_conf.reshape(batch_size * num_views, 1, vggt_h, vggt_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch_size, num_views, height, width)

        need_intri = (
            self.geometry_mode in ("predicted_camera_sim3", "predicted_camera_native")
            or (self.unfreeze_camera_head and self.training)
        )
        pose_encoding, predicted_w2c, predicted_intrinsics = self._run_camera_head(
            aggregated_tokens_list,
            patch_token_start,
            (vggt_h, vggt_w),
            device_type=images.device.type,
            build_intrinsics=need_intri,
        )
        self._last_cam_loss = None
        if (
            self.unfreeze_camera_head
            and self.training
            and torch.is_grad_enabled()
            and predicted_intrinsics is not None
            and intrinsics is not None
            and extrinsics is not None
        ):
            fx_p = (predicted_intrinsics[..., 0, 0].float() / float(vggt_w)).clamp_min(1e-3)
            fy_p = (predicted_intrinsics[..., 1, 1].float() / float(vggt_h)).clamp_min(1e-3)
            fx_g = intrinsics[..., 0, 0].float().clamp_min(1e-3)
            fy_g = intrinsics[..., 1, 1].float().clamp_min(1e-3)
            loss_fov = (
                F.smooth_l1_loss(torch.log(fx_p), torch.log(fx_g), beta=0.02)
                + F.smooth_l1_loss(torch.log(fy_p), torch.log(fy_g), beta=0.02)
            )
            loss_rot = loss_fov.new_zeros(())
            loss_trans = loss_fov.new_zeros(())
            if num_views >= 2:
                p_R = predicted_w2c[..., :3].float().transpose(-1, -2)
                p_c = -torch.matmul(p_R, predicted_w2c[..., 3:4].float()).squeeze(-1)
                g_R = extrinsics[..., :3, :3].float()
                g_c = extrinsics[..., :3, 3].float()
                r_rel_p = torch.matmul(p_R[:, :-1].transpose(-1, -2), p_R[:, 1:])
                r_rel_g = torch.matmul(g_R[:, :-1].transpose(-1, -2), g_R[:, 1:])
                loss_rot = F.smooth_l1_loss(r_rel_p, r_rel_g, beta=0.05)
                dp = torch.matmul(p_R[:, :-1].transpose(-1, -2), (p_c[:, 1:] - p_c[:, :-1]).unsqueeze(-1)).squeeze(-1)
                dg = torch.matmul(g_R[:, :-1].transpose(-1, -2), (g_c[:, 1:] - g_c[:, :-1]).unsqueeze(-1)).squeeze(-1)
                sp = dp.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(1e-4)
                sg = dg.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True).clamp_min(1e-4)
                loss_trans = F.smooth_l1_loss(dp / sp, dg / sg, beta=0.1)
            loss_prox = loss_fov.new_zeros(())
            if self._cam_head_init_params is not None:
                n_prox = 0
                for p, p0 in zip(self.pretrained.camera_head.parameters(), self._cam_head_init_params):
                    diff = p.float() - p0.to(device=p.device, non_blocking=True)
                    loss_prox = loss_prox + diff.square().mean()
                    n_prox += 1
                if n_prox > 0:
                    loss_prox = loss_prox / float(n_prox)
            self._last_cam_loss = (
                self.cam_loss_weight * (2.0 * loss_fov + 0.5 * loss_rot + 0.5 * loss_trans)
                + self.cam_prox_weight * loss_prox
            )

        metric_scale = torch.ones(
            batch_size, device=depth.device, dtype=depth.dtype
        )
        metric_scale_valid = torch.ones(
            batch_size, device=depth.device, dtype=torch.bool
        )
        if self.align_metric_scale and self.geometry_mode != "predicted_camera_native":
            if extrinsics is None:
                raise ValueError("target c2w extrinsics are required for metric scale alignment")
            metric_scale, metric_scale_valid = compute_metric_scale_with_fallback(
                predicted_w2c.detach().float(),
                extrinsics.detach().float(),
                eps=self.scale_epsilon,
            )
            metric_scale = metric_scale.to(device=depth.device, dtype=depth.dtype)
            metric_scale_valid = metric_scale_valid.to(device=depth.device)
            depth = depth * metric_scale[:, None, None, None]
            if (
                self.epipolar_metric_scale_refine
                and self.geometry_mode == "dataset_camera_scaled_depth"
                and intrinsics is not None
                and extrinsics is not None
                and num_views >= 2
            ):
                epi_alpha = epipolar_refine_metric_scale(images, depth, extrinsics, intrinsics).to(device=depth.device, dtype=depth.dtype)
                depth = depth * epi_alpha[:, None, None, None]
                metric_scale = metric_scale * epi_alpha

        projection_intrinsics = intrinsics
        projection_extrinsics = extrinsics
        sim3_center_rmse = depth.new_zeros(batch_size)
        sim3_rotation_error_degrees = depth.new_zeros(batch_size)
        if self.geometry_mode == "predicted_camera_sim3":
            if predicted_intrinsics is None:
                raise RuntimeError("Omega did not return intrinsics for Sim(3) geometry")
            if extrinsics is None:
                raise ValueError("target c2w extrinsics are required for Sim(3) alignment")
            with torch.no_grad():
                (
                    projection_extrinsics,
                    sim3_center_rmse,
                    sim3_rotation_error_degrees,
                    sim3_alignment_valid,
                    refined_scales,
                ) = align_predicted_cameras_sim3(
                    predicted_w2c.detach().float(),
                    extrinsics.detach().float(),
                    metric_scale.float(),
                    metric_scale_valid,
                    robust_irls=self.sim3_robust_irls,
                    return_refined_scales=True,
                )
                if self.sim3_robust_irls:
                    scale_ratio = (refined_scales / metric_scale.float().clamp_min(1e-8)).to(device=depth.device, dtype=depth.dtype)
                    depth = depth * scale_ratio[:, None, None, None]
                    metric_scale = refined_scales.to(device=depth.device, dtype=depth.dtype)
                metric_scale_valid = metric_scale_valid & sim3_alignment_valid
                projection_intrinsics = normalize_predicted_intrinsics(
                    predicted_intrinsics.detach().float(),
                    (vggt_h, vggt_w),
                )
            projection_extrinsics = projection_extrinsics.to(
                device=depth.device, dtype=depth.dtype
            )
            projection_intrinsics = projection_intrinsics.to(
                device=depth.device, dtype=depth.dtype
            )
            sim3_center_rmse = sim3_center_rmse.to(
                device=depth.device, dtype=depth.dtype
            )
            sim3_rotation_error_degrees = sim3_rotation_error_degrees.to(
                device=depth.device, dtype=depth.dtype
            )

        predicted_camera_extent = depth.new_zeros(batch_size)
        if self.geometry_mode == "predicted_camera_native":
            if predicted_intrinsics is None:
                raise RuntimeError("Omega did not return intrinsics for the native frame")
            with torch.no_grad():
                native_c2w, predicted_camera_extent = predicted_frame_cameras(
                    predicted_w2c.detach().float()
                )
                projection_intrinsics = normalize_predicted_intrinsics(
                    predicted_intrinsics.detach().float(),
                    (vggt_h, vggt_w),
                )
            projection_extrinsics = native_c2w.to(
                device=depth.device, dtype=depth.dtype
            )
            projection_intrinsics = projection_intrinsics.to(
                device=depth.device, dtype=depth.dtype
            )
            predicted_camera_extent = predicted_camera_extent.to(
                device=depth.device, dtype=depth.dtype
            )
            # The depth is left exactly as the frontend produced it.  It and the
            # cameras above are already in one frame, and the only reason to
            # touch either would be to move that frame onto some other scale,
            # which 20.209.3 rules out.

        depth_near_clamp_fraction = depth.new_zeros(batch_size)
        depth_far_clamp_fraction = depth.new_zeros(batch_size)
        if (near is None) != (far is None):
            raise ValueError("near and far must either both be provided or both be omitted")
        # ``near`` and ``far`` are lengths of the dataset frame.  In every other
        # mode the depth has been put into that frame -- multiplied by the metric
        # scale, or left there untouched -- so comparing the two is comparing two
        # lengths.  ``predicted_camera_native`` keeps the depth in the frontend's
        # own frame, whose scale is fixed by the frontend's own normalisation and
        # by nothing the dataset knows about, so the bound and the depth are
        # lengths of two different frames and the comparison has no meaning.  At
        # the frontend's own scale a bound of 0.5 would sit above most of the
        # scene rather than beneath it, so applying it here would flatten the
        # reconstruction instead of trimming it (20.209.5, clause 3).  How far
        # apart the two scales run is not asserted here: it is the per-record
        # ``sim3_scale`` the adapter records.  The comparable quantity is the same
        # fraction taken after the fit that carries these primitives into the
        # sealed frame, which is a thing only the adapter can do, so it is
        # measured there and the two fractions stay zero here.
        clamp_is_commensurate = self.geometry_mode != "predicted_camera_native"
        if near is not None and far is not None and clamp_is_commensurate:
            near = near.to(device=depth.device, dtype=depth.dtype)[..., None, None]
            far = far.to(device=depth.device, dtype=depth.dtype)[..., None, None]
            if near.shape[:2] != depth.shape[:2] or far.shape[:2] != depth.shape[:2]:
                raise ValueError("near and far must have shape [B, V]")
            if not torch.all(far > near):
                raise ValueError("every far plane must be greater than its near plane")
            depth_near_clamp_fraction = (depth <= near).float().flatten(1).mean(1)
            depth_far_clamp_fraction = (depth >= far).float().flatten(1).mean(1)
            depth = torch.maximum(torch.minimum(depth, far), near)

        maximum_bound_fraction = torch.maximum(
            depth_near_clamp_fraction,
            depth_far_clamp_fraction,
        )
        vggt_geometry_valid = metric_scale_valid & (
            maximum_bound_fraction < self.max_depth_bound_fraction
        )

        layer_indices = self.pretrained.dense_head.intermediate_layer_idx
        intermediate_features = self._spatial_features(
            aggregated_tokens_list,
            layer_indices,
            patch_token_start,
            batch_size,
            num_views,
            vggt_h,
            vggt_w,
            self.pretrained.dense_head.norm,
            self.spatial_feature_dtype,
            skip_upsample=self.spatial_feature_skip_upsample,
        )

        return {
            "depth": depth,
            "depth_preds": [depth],
            "depth_conf": depth_conf,
            "features_mono_intermediate": intermediate_features,
            "pose_enc": pose_encoding,
            "predicted_w2c": predicted_w2c,
            "predicted_intrinsics": predicted_intrinsics,
            "projection_intrinsics": projection_intrinsics,
            "projection_extrinsics": projection_extrinsics,
            "metric_scale": metric_scale,
            "metric_scale_valid": metric_scale_valid,
            # Zero in every mode but ``predicted_camera_native``, where it is the
            # widest gap between the predicted camera centres, in the frontend's
            # own units.  Nothing upstream has been scaled by it, and 20.209.3
            # rejected the divisor that would have been: this is reported so the
            # frame a row was built in is readable from the row, not so that
            # anything downstream can renormalise by it.
            "predicted_camera_extent": predicted_camera_extent,
            "baseline_degenerate": ~metric_scale_valid,
            "depth_near_clamp_fraction": depth_near_clamp_fraction,
            "depth_far_clamp_fraction": depth_far_clamp_fraction,
            "vggt_geometry_valid": vggt_geometry_valid,
            "sim3_center_rmse": sim3_center_rmse,
            "sim3_rotation_error_degrees": sim3_rotation_error_degrees,
            "cost_volume": None,
            "match_prob": None,
            "match_probs": [],
            "features_cnn_all_scales": None,
            "features_mv": None,
        }
