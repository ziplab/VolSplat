from math import isqrt
import os
from typing import Literal, Tuple

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor
from torch.utils.checkpoint import checkpoint

try:
    from gsplat import rasterization
except ImportError:
    raise ImportError(
        "Dependency `gsplat` is required for rendering 3DGS. "
        "Install via: pip install git+https://github.com/nerfstudio-project/"
        "gsplat.git@0b4dddf04cb687367602c01196913cde6a743d70"
    )


DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]


_CUDA_SYNC_DIAGNOSTICS = os.environ.get(
    "VOLSPLAT_CUDA_SYNC_DIAGNOSTICS", "0"
).lower() in {"1", "true", "yes", "on"}


def cuda_sync_diagnostic(stage: str, tensor: Tensor | None = None) -> None:
    """Synchronize at a named CUDA stage when explicit diagnostics are enabled."""
    if not _CUDA_SYNC_DIAGNOSTICS or not torch.cuda.is_available():
        return
    device = tensor.device if tensor is not None and tensor.is_cuda else None
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device) / 2**30
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    print(
        f"[volsplat-cuda-sync] stage={stage} allocated_gib={allocated:.3f} "
        f"peak_gib={peak:.3f}",
        flush=True,
    )


class _SyncAfterBackward(torch.autograd.Function):
    """Diagnostic-only identity that surfaces sticky errors after a CUDA backward."""

    @staticmethod
    def forward(ctx, tensor: Tensor, stage: str) -> Tensor:
        ctx.stage = stage
        return tensor

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None]:
        cuda_sync_diagnostic(ctx.stage, grad)
        return grad, None


def xyzw_to_wxyz(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert quaternion from xyzw format to wxyz format.

    Args:
        quat_xyzw: Quaternion in xyzw format, [..., 4]

    Returns:
        Quaternion in wxyz format, [..., 4]
    """
    return torch.cat([quat_xyzw[..., 3:4], quat_xyzw[..., :3]], dim=-1)


def render_cuda(
    extrinsics: Float[Tensor, "camera 4 4"],
    intrinsics: Float[Tensor, "camera 3 3"],
    near: Float[Tensor, " camera"],
    far: Float[Tensor, " camera"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "camera 3"],
    gaussian_means: Float[Tensor, "scene gaussian 3"],
    gaussian_scales: Float[Tensor, "scene gaussian 3"],
    gaussian_rotations: Float[Tensor, "scene gaussian 4"],
    gaussian_sh_coefficients: Float[Tensor, "scene gaussian 3 d_sh"],
    gaussian_opacities: Float[Tensor, "scene gaussian"],
    scale_invariant: bool = True,
    use_sh: bool = True,
    num_views: int = 1,
    view_chunk_size: int | None = None,
    activation_checkpoint: bool = False,
    packed: bool = False,
    render_depth: bool = True,
    # gsplat 1.5.3's own defaults, restated so that reading this signature tells
    # you what every sealed checkpoint was rendered under.  eps2d dilates the
    # projected covariance by 0.3 px^2 -- a 0.5477 px floor on the rendered
    # footprint -- and "classic" does not compensate opacity for that dilation,
    # so a primitive below the floor paints a floor-sized kernel at its full
    # alpha.  Report 20.6.5 measured Arm W's median primitive below the floor at
    # every ladder, which makes these two the renderer half of that mechanism.
    # They are parameters rather than constants so the half can be turned off
    # and measured; the defaults keep every existing run bit-for-bit.
    rasterize_mode: Literal["classic", "antialiased"] = "classic",
    eps2d: float = 0.3,
    depth_render_mode: str = "D",
    radius_clip: float = 0.0,
) -> Tuple[
    Float[Tensor, "camera 3 height width"],
    Float[Tensor, "camera height width"] | None,
]:
    """Render gaussians using gsplat with multi-view batching support.

    Args:
        extrinsics: Camera extrinsics (c2w), [(batch_scene * num_views), 4, 4]
        intrinsics: Camera intrinsics (normalized), [(batch_scene * num_views), 3, 3]
        near: Near plane distance, [(batch_scene * num_views)]
        far: Far plane distance, [(batch_scene * num_views)]
        image_shape: Output image shape (height, width)
        background_color: Background color, [(batch_scene * num_views), 3]
        gaussian_means: Gaussian centers in world space, [batch_scene, gaussian, 3]
        gaussian_scales: Gaussian scales, [batch_scene, gaussian, 3]
        gaussian_rotations: Gaussian rotations as quaternions (xyzw), [batch_scene, gaussian, 4]
        gaussian_sh_coefficients: Spherical harmonics coefficients, [batch_scene, gaussian, 3, d_sh]
        gaussian_opacities: Gaussian opacities, [batch_scene, gaussian]
        scale_invariant: Whether to apply scale invariant transformation
        use_sh: Whether to use spherical harmonics for color
        num_views: Number of views per scene for multi-view batching
        view_chunk_size: Maximum target views in one rasterization call. ``None``
            preserves the original all-view call.
        activation_checkpoint: Recompute rasterization chunks during backward so
            only one chunk's CUDA autograd state is resident at a time.
        packed: Use gsplat's sparse packed projection. Dense gradients are kept
            in either mode so gradients remain compatible with the regressor.
        render_depth: Include accumulated depth in the rasterization. Disable
            this when only RGB is supervised to avoid retaining an unused
            fourth output channel and its autograd state.

    Returns:
        Tuple of (color, depth):
            color: Rendered RGB image, [(batch_scene * num_views), 3, height, width]
            depth: Rendered depth map, [(batch_scene * num_views), height,
                width], or ``None`` when ``render_depth`` is false.
    """
    total_batch, _, _ = extrinsics.shape
    if num_views <= 0:
        raise ValueError(f"num_views must be positive, got {num_views}")
    if total_batch % num_views:
        raise ValueError(
            f"Camera batch {total_batch} is not divisible by num_views={num_views}"
        )
    batch_scene = total_batch // num_views
    h, w = image_shape
    if view_chunk_size is None:
        view_chunk_size = num_views
    if view_chunk_size <= 0:
        raise ValueError(
            f"view_chunk_size must be positive or None, got {view_chunk_size}"
        )
    view_chunk_size = min(view_chunk_size, num_views)

    near_by_scene = near.view(batch_scene, num_views)
    far_by_scene = far.view(batch_scene, num_views)
    if not torch.all(near_by_scene > 0):
        raise ValueError("All near planes must be positive")
    if not torch.all(far_by_scene > near_by_scene):
        raise ValueError("Every far plane must be greater than its near plane")
    if not torch.allclose(
        near_by_scene,
        near_by_scene[:, :1].expand_as(near_by_scene),
    ) or not torch.allclose(
        far_by_scene,
        far_by_scene[:, :1].expand_as(far_by_scene),
    ):
        raise ValueError(
            "gsplat accepts one near/far pair per multi-view call; all views "
            "of a scene must therefore use identical clipping planes"
        )

    def scene_gaussians(tensor: torch.Tensor, name: str) -> torch.Tensor:
        if tensor.shape[0] == batch_scene:
            return tensor
        if tensor.shape[0] == total_batch:
            # Backward-compatible input from callers that replicated the same
            # scene Gaussians once per camera.
            return tensor.reshape(batch_scene, num_views, *tensor.shape[1:])[:, 0]
        raise ValueError(
            f"{name} batch must be {batch_scene} scenes or {total_batch} cameras, "
            f"got {tensor.shape[0]}"
        )

    gaussian_means = scene_gaussians(gaussian_means, "gaussian_means")
    gaussian_scales = scene_gaussians(gaussian_scales, "gaussian_scales")
    gaussian_rotations = scene_gaussians(gaussian_rotations, "gaussian_rotations")
    gaussian_sh_coefficients = scene_gaussians(
        gaussian_sh_coefficients, "gaussian_sh_coefficients"
    )
    gaussian_opacities = scene_gaussians(gaussian_opacities, "gaussian_opacities")

    render_scale = None
    # Apply scale invariant transformation if needed
    if scale_invariant:
        scene_scale = 1 / near.view(batch_scene, num_views)[:, 0]
        render_scale = scene_scale.repeat_interleave(num_views)
        extrinsics = extrinsics.clone()
        extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * render_scale[:, None]
        gaussian_scales = gaussian_scales * scene_scale[:, None, None]
        gaussian_means = gaussian_means * scene_scale[:, None, None]
        near = near * render_scale
        far = far * render_scale

    # Prepare SH coefficients
    if use_sh:
        _, _, _, n = gaussian_sh_coefficients.shape
        degree = isqrt(n) - 1
        shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()
    else:
        degree = None
        shs = gaussian_sh_coefficients.squeeze(-1).sigmoid().contiguous()

    # extrinsics is c2w (camera to world), gsplat expects w2c (world to camera)
    view_matrix = extrinsics.inverse().float()

    all_images = []
    all_depths = [] if render_depth else None

    # Render scene by scene, each with num_views views in a single call
    for i in range(batch_scene):
        # Build K matrix for all views in this scene
        K = torch.zeros((num_views, 3, 3), device=extrinsics.device, dtype=extrinsics.dtype)
        scene_intrinsics = intrinsics.view(batch_scene, num_views, 3, 3)[i]
        K[:, 0, 0] = scene_intrinsics[:, 0, 0] * w
        K[:, 1, 1] = scene_intrinsics[:, 1, 1] * h
        K[:, 0, 2] = scene_intrinsics[:, 0, 2] * w
        K[:, 1, 2] = scene_intrinsics[:, 1, 2] * h
        K[:, 2, 2] = 1.0

        # Get gaussians for this scene (same gaussians shared across views)
        i_means = gaussian_means[i]  # [N, 3]
        i_scales = gaussian_scales[i]  # [N, 3]
        i_quats_xyzw = gaussian_rotations[i]  # [N, 4] in xyzw format
        i_quats = xyzw_to_wxyz(i_quats_xyzw)  # Convert to wxyz for gsplat
        i_opacities = gaussian_opacities[i]  # [N,]
        i_colors = shs[i]  # [N, K, 3] or [N, 3]

        # Get all viewmats and backgrounds for this scene
        i_viewmats = view_matrix.view(batch_scene, num_views, 4, 4)[i]  # [num_views, 4, 4]
        i_backgrounds = background_color.view(batch_scene, num_views, 3)[i]  # [num_views, 3]

        near_plane = float(
            near.view(batch_scene, num_views)[i, 0].detach().item()
        )
        far_plane = float(
            far.view(batch_scene, num_views)[i, 0].detach().item()
        )

        def rasterize_view_chunk(
            means: Tensor,
            quats: Tensor,
            scales: Tensor,
            opacities: Tensor,
            colors: Tensor,
            chunk_viewmats: Tensor,
            chunk_intrinsics: Tensor,
            chunk_backgrounds: Tensor,
        ) -> Tensor:
            if _CUDA_SYNC_DIAGNOSTICS:
                cuda_sync_diagnostic("gsplat_before_forward", means)
                means = _SyncAfterBackward.apply(
                    means, "gsplat_after_backward"
                )

            # gsplat 1.5.3 cannot combine packed=True, multi-camera
            # backgrounds and RGB+D. Composite RGB from alpha explicitly in
            # packed mode; depth retains the original zero background.
            gsplat_backgrounds = None if packed else chunk_backgrounds
            render_colors, render_alphas, _ = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=chunk_viewmats,
                Ks=chunk_intrinsics,
                backgrounds=gsplat_backgrounds,
                render_mode=(f"RGB+{depth_render_mode}" if render_depth else "RGB"),
                width=w,
                height=h,
                packed=packed,
                sparse_grad=False,
                sh_degree=degree if use_sh else None,
                near_plane=near_plane,
                far_plane=far_plane,
                rasterize_mode=rasterize_mode,
                eps2d=eps2d,
                radius_clip=radius_clip,
            )
            if packed:
                rgb = render_colors[..., :3] + (
                    1 - render_alphas
                ) * chunk_backgrounds[:, None, None, :]
                render_colors = (
                    torch.cat((rgb, render_colors[..., -1:]), dim=-1)
                    if render_depth
                    else rgb
                )
            if _CUDA_SYNC_DIAGNOSTICS:
                cuda_sync_diagnostic("gsplat_after_forward", render_colors)
            return render_colors

        use_checkpoint = (
            activation_checkpoint
            and torch.is_grad_enabled()
            and view_chunk_size < num_views
            and any(
                tensor.requires_grad
                for tensor in (
                    i_means,
                    i_quats,
                    i_scales,
                    i_opacities,
                    i_colors,
                )
            )
        )
        scene_render_colors = []
        for start in range(0, num_views, view_chunk_size):
            end = min(start + view_chunk_size, num_views)
            args = (
                i_means,
                i_quats,
                i_scales,
                i_opacities,
                i_colors,
                i_viewmats[start:end],
                K[start:end],
                i_backgrounds[start:end],
            )
            if use_checkpoint:
                chunk_colors = checkpoint(
                    rasterize_view_chunk,
                    *args,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                chunk_colors = rasterize_view_chunk(*args)
            scene_render_colors.append(chunk_colors)

        render_colors = torch.cat(scene_render_colors, dim=0)
        all_images.append(
            rearrange(render_colors[..., :3], "v h w c -> v c h w")
        )
        if all_depths is not None:
            all_depths.append(render_colors[..., -1])

    # Stack and flatten back to (batch_scene * num_views)
    all_images = torch.cat(all_images, dim=0)  # [batch_scene * num_views, 3, H, W]
    if all_depths is not None:
        all_depths = torch.cat(all_depths, dim=0)
        if render_scale is not None:
            all_depths = all_depths / render_scale[:, None, None]

    return all_images, all_depths


def render_cuda_orthographic(
    extrinsics: Float[Tensor, "batch 4 4"],
    width: Float[Tensor, " batch"],
    height: Float[Tensor, " batch"],
    near: Float[Tensor, " batch"],
    far: Float[Tensor, " batch"],
    image_shape: tuple[int, int],
    background_color: Float[Tensor, "batch 3"],
    gaussian_means: Float[Tensor, "batch gaussian 3"],
    gaussian_scales: Float[Tensor, "batch gaussian 3"],
    gaussian_rotations: Float[Tensor, "batch gaussian 4"],
    gaussian_sh_coefficients: Float[Tensor, "batch gaussian 3 d_sh"],
    gaussian_opacities: Float[Tensor, "batch gaussian"],
    fov_degrees: float = 0.1,
    use_sh: bool = True,
) -> Float[Tensor, "batch 3 height width"]:
    """Render gaussians with orthographic projection using gsplat."""
    b, _, _ = extrinsics.shape
    h, w = image_shape

    if use_sh:
        _, _, _, n = gaussian_sh_coefficients.shape
        degree = isqrt(n) - 1
        shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()
    else:
        degree = None
        shs = gaussian_sh_coefficients.squeeze(-1).sigmoid().contiguous()

    # Create fake "orthographic" projection
    fov_x = torch.tensor(fov_degrees, device=extrinsics.device).deg2rad()
    tan_fov_x = (0.5 * fov_x).tan()
    distance_to_near = (0.5 * width) / tan_fov_x
    tan_fov_y = 0.5 * height / distance_to_near

    focal_length_x = w / (2 * tan_fov_x)
    focal_length_y = h / (2 * tan_fov_y)

    move_back = torch.eye(4, dtype=torch.float32, device=extrinsics.device)
    move_back[2, 3] = -distance_to_near
    extrinsics_adjusted = extrinsics @ move_back

    K = torch.zeros((b, 3, 3), device=extrinsics.device, dtype=extrinsics.dtype)
    K[:, 0, 0] = focal_length_x
    K[:, 1, 1] = focal_length_y
    K[:, 0, 2] = w / 2.0
    K[:, 1, 2] = h / 2.0
    K[:, 2, 2] = 1.0

    # extrinsics is c2w, gsplat expects w2c
    view_matrix = extrinsics_adjusted.inverse().float()
    all_images = []

    for i in range(b):
        i_means = gaussian_means[i]
        i_scales = gaussian_scales[i]
        i_quats_xyzw = gaussian_rotations[i]
        i_quats = xyzw_to_wxyz(i_quats_xyzw)  # Convert to wxyz for gsplat
        i_opacities = gaussian_opacities[i]
        i_colors = shs[i]
        i_viewmat = view_matrix[i:i+1]
        i_K = K[i:i+1]
        i_background = background_color[i:i+1]

        render_colors, render_alphas, info = rasterization(
            means=i_means,
            quats=i_quats,
            scales=i_scales,
            opacities=i_opacities,
            colors=i_colors,
            viewmats=i_viewmat,
            Ks=i_K,
            backgrounds=i_background,
            render_mode="RGB",
            width=w,
            height=h,
            packed=False,
            sh_degree=degree if use_sh else None,
        )

        image = rearrange(render_colors[0], "h w c -> c h w")
        all_images.append(image)

    return torch.stack(all_images)


def render_depth_cuda(
    extrinsics: Float[Tensor, "camera 4 4"],
    intrinsics: Float[Tensor, "camera 3 3"],
    near: Float[Tensor, " camera"],
    far: Float[Tensor, " camera"],
    image_shape: tuple[int, int],
    gaussian_means: Float[Tensor, "scene gaussian 3"],
    gaussian_scales: Float[Tensor, "scene gaussian 3"],
    gaussian_rotations: Float[Tensor, "scene gaussian 4"],
    gaussian_opacities: Float[Tensor, "scene gaussian"],
    scale_invariant: bool = True,
    mode: DepthRenderingMode = "depth",
    num_views: int = 1,
    view_chunk_size: int | None = None,
    activation_checkpoint: bool = False,
    packed: bool = False,
    rasterize_mode: str = "classic",
    eps2d: float = 0.3,
    depth_render_mode: str = "D",
) -> Float[Tensor, "camera height width"]:
    """Render depth using gsplat with multi-view batching support.

    This function uses the depth output from render_cuda directly,
    which is more efficient than rendering depth as a fake color.

    Args:
        extrinsics: Camera extrinsics (c2w), [(batch_scene * num_views), 4, 4]
        intrinsics: Camera intrinsics (normalized), [(batch_scene * num_views), 3, 3]
        near: Near plane distance, [(batch_scene * num_views)]
        far: Far plane distance, [(batch_scene * num_views)]
        image_shape: Output image shape (height, width)
        gaussian_means: Gaussian centers in world space, [(batch_scene * num_views), gaussian, 3]
        gaussian_scales: Gaussian scales, [(batch_scene * num_views), gaussian, 3]
        gaussian_rotations: Gaussian rotations as quaternions, [(batch_scene * num_views), gaussian, 4]
        gaussian_opacities: Gaussian opacities, [(batch_scene * num_views), gaussian]
        scale_invariant: Whether to apply scale invariant transformation
        mode: Depth rendering mode
        num_views: Number of views per scene for multi-view batching

    Returns:
        Rendered depth map, [(batch_scene * num_views), height, width]
    """
    b = extrinsics.shape[0]
    gaussian_batch = gaussian_means.shape[0]

    # Create dummy SH coefficients (single color channel for depth rendering)
    dummy_sh = torch.ones(
        (gaussian_batch, gaussian_means.shape[1], 3, 1),
        device=gaussian_means.device,
        dtype=gaussian_means.dtype
    )
    dummy_background = torch.zeros((b, 3), device=gaussian_means.device, dtype=gaussian_means.dtype)

    # Use render_cuda which now returns both color and depth
    _, depth = render_cuda(
        extrinsics,
        intrinsics,
        near,
        far,
        image_shape,
        dummy_background,
        gaussian_means,
        gaussian_scales,
        gaussian_rotations,
        dummy_sh,
        gaussian_opacities,
        scale_invariant=scale_invariant,
        use_sh=False,
        num_views=num_views,
        view_chunk_size=view_chunk_size,
        activation_checkpoint=activation_checkpoint,
        packed=packed,
        render_depth=True,
        rasterize_mode=rasterize_mode,
        eps2d=eps2d,
        depth_render_mode=depth_render_mode,
    )

    # Apply depth mode transformation
    if mode == "disparity":
        depth = 1.0 / (depth + 1e-8)
    elif mode == "log":
        depth = depth.clamp(min=near[:, None, None], max=far[:, None, None]).log()
    elif mode == "relative_disparity":
        # Normalize disparity to [0, 1] range
        disp = 1.0 / (depth + 1e-8)
        disp_min = disp.view(b, -1).min(dim=-1, keepdim=True)[0].unsqueeze(-1)
        disp_max = disp.view(b, -1).max(dim=-1, keepdim=True)[0].unsqueeze(-1)
        depth = (disp - disp_min) / (disp_max - disp_min + 1e-8)

    return depth
