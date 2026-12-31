from dataclasses import dataclass, field
import math
from typing import Literal, Optional, Sequence

import torch
from einops import rearrange
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint
import MinkowskiEngine as ME
import os
import cv2
import numpy as np
from PIL import Image
import datetime
from pathlib import Path
from plyfile import PlyData, PlyElement

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from ...geometry.projection import get_world_rays, sample_image_grid
from ..types import Gaussians

from .common.guassian_adapter_depth import (
    VOXEL_SCALE_PARAMETERIZATIONS,
    GaussianAdapter_depth,
    GaussianAdapterCfg,
)


from .encoder import Encoder
from .visualization.encoder_visualizer_depthsplat_cfg import EncoderVisualizerVolSplatCfg

from .unimatch.mv_vggt_omega import MultiViewDepthVGGTOmega
from .unimatch.joint_pose_alignment import align_joint_target_poses
from .unimatch.dpt_head import DPTHead

from .common.me_fea import project_features_to_me
from .common.moge3_shell import ProjectionAlignedVoxelShell
from .common.pixel_aligned_head import PixelAlignedGaussianHead
from .common.appearance_stem import (
    AppearanceCNNStem,
    FastAppearanceFPNStem,
    run_chunked_appearance_stem,
    run_chunked_fast_appearance_stem,
    run_fused_upsample_and_fast_appearance_stem,
)

from .common.sparse_net import (
    SparseGaussianHead,
    SparseLatticeAwareUNet,
    SparseMetricConvNeXt,
    SparseMetricUNet,
    SparseSerializedTransformer,
    SparseResidualPyramid,
    SparseUNetWithAttention,
    checkpoint_sparse,
)

def save_depth_images(depth_tensor: torch.Tensor, 
                      out_dir: str, 
                      prefix: str = "depth", 
                      cmap: int = cv2.COLORMAP_INFERNO,
                      invert: bool = True): # <--- 新增：默认反转，符合视觉习惯
    """
    保存深度图为伪彩色 PNG。
    Args:
        depth_tensor: [B, V, H, W] 或 [B, H, W]
        invert: 是否反转深度值 (推荐 True，让近处亮，远处暗)
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. 维度处理：确保是 [B, V, H, W]
    if depth_tensor.ndim == 3: # [B, H, W] -> [B, 1, H, W]
        depth_tensor = depth_tensor.unsqueeze(1)
        
    depth_np = depth_tensor.detach().cpu().float().numpy() # 确保转为 float
    B, V, H, W = depth_np.shape

    for b in range(B):
        for v in range(V):
            d = depth_np[b, v]

            # 2. 异常值处理
            if np.isnan(d).any() or np.isinf(d).any():
                d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

            # 3. 百分位裁剪 (核心步骤)
            d_min = np.percentile(d, 2)   #稍微激进一点点，去噪
            d_max = np.percentile(d, 98)

            if d_max > d_min:
                d = np.clip(d, d_min, d_max)
                d_norm = (d - d_min) / (d_max - d_min)
            else:
                d_norm = np.zeros_like(d)

            # 4. 反转 (让近处更亮，符合人类直觉)
            if invert:
                d_norm = 1.0 - d_norm

            # 5. 伪彩色映射
            d_8u = (d_norm * 255).astype(np.uint8)
            colored_bgr = cv2.applyColorMap(d_8u, cmap)
            
            # 6. 保存 (BGR -> RGB)
            image_pil = Image.fromarray(colored_bgr[:, :, ::-1]) 
            
            # 文件名处理：如果是单视角的，就不带 _v0 了，清爽一点
            if V == 1:
                fname = f"{prefix}_{b:03d}.png"
            else:
                fname = f"{prefix}_{b:03d}_v{v}.png"
                
            save_path = os.path.join(out_dir, fname)
            image_pil.save(save_path)
            
    print(f"✅ Saved depth maps to {out_dir}")


def save_output_images(
    output_color: torch.Tensor,
    save_dir: str = "./output_images",
    prefix: str = "output"
):
    """
    保存 output.color 张量中的所有图像为 PNG 文件。

    Args:
        output_color (Tensor): shape = [b, v, c, h, w]
        save_dir (str): 保存图片的目录
        prefix (str): 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)

    # 将 [b, v, c, h, w] 变为 [(b * v), c, h, w]
    images = rearrange(output_color, "b v c h w -> (b v) c h w")

    # 遍历每张图像保存
    for i, img_tensor in enumerate(images):
        # 确保数值范围在 [0, 1] 之间
        img_tensor = img_tensor.clamp(0, 1)

        # 转为 PIL 图像，需调整通道顺序为 HWC，并且转换为 uint8 类型
        img_tensor = img_tensor.permute(1, 2, 0)  # 从 (C, H, W) 转为 (H, W, C)
        # 使用 .detach() 来切断计算图，防止在转换时出现问题
        img_pil = Image.fromarray((img_tensor.detach().cpu().numpy() * 255).astype("uint8"))
        # 保存图像
        img_pil.save(os.path.join(save_dir, f"{prefix}_{i:04d}.png"))

    # print(f"Saved {len(images)} RGB images to {save_dir}")


def save_point_cloud_to_ply(points: torch.Tensor, save_dir: Path, prefix="point_cloud"):
    """
    将点云数据保存为PLY文件，每次调用生成唯一文件名

    参数:
        points: 点云数据，形状为 [N, 3]
        save_dir: 保存目录
        prefix: 文件名前缀
    """
    # 确保父目录存在
    save_dir.mkdir(parents=True, exist_ok=True)

    # 生成唯一文件名（使用时间戳）
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{prefix}_{timestamp}.ply"
    save_path = save_dir / filename

    # 转换为numpy数组
    points_np = points.detach().cpu().numpy().astype(np.float32)

    # 创建顶点数据结构
    vertex = np.zeros(points_np.shape[0], dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4')
    ])

    # 填充数据
    vertex['x'] = points_np[:, 0]
    vertex['y'] = points_np[:, 1]
    vertex['z'] = points_np[:, 2]

    # 创建PLY元素并保存
    vertex_element = PlyElement.describe(vertex, 'vertex')
    PlyData([vertex_element]).write(str(save_path))

    print(f"已保存点云到: {save_path} (包含 {points_np.shape[0]} 个点)")
    return save_path


def _surface_merge_unhealthy_flags(
    projection_stats: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Return one detached unhealthy flag per local batch item.

    Keep this check tensor-only so encoder forward never makes a rank-local
    control-flow decision. A rank-local exception before DDP backward leaves
    the remaining ranks blocked in their gradient collectives.
    """
    target_satisfied = projection_stats[
        "surface_requantization_target_satisfied"
    ].detach().float()
    saturated = projection_stats[
        "surface_requantization_saturated"
    ].detach().float()
    refinement_target_satisfied = projection_stats.get(
        "surface_refinement_target_satisfied",
        torch.ones_like(target_satisfied),
    ).detach().float()
    refinement_saturated = projection_stats.get(
        "surface_refinement_saturated",
        torch.zeros_like(saturated),
    ).detach().float()
    emergency_cap_hit = projection_stats["emergency_cap_hit"].detach().float()
    return (
        (~torch.isfinite(target_satisfied))
        | (target_satisfied != 1)
        | (~torch.isfinite(saturated))
        | (saturated != 0)
        | (~torch.isfinite(refinement_target_satisfied))
        | (refinement_target_satisfied != 1)
        | (~torch.isfinite(refinement_saturated))
        | (refinement_saturated != 0)
        | (~torch.isfinite(emergency_cap_hit))
        | (emergency_cap_hit != 0)
    )


def _surface_merge_health_stats(
    projection_stats: dict[str, torch.Tensor],
    *,
    strict: bool,
) -> dict[str, torch.Tensor]:
    unhealthy = _surface_merge_unhealthy_flags(projection_stats)
    healthy = (~unhealthy).float()
    return {
        "surface_merge_unhealthy": unhealthy.float(),
        # Non-strict mode remains observational. Strict mode asks the wrapper
        # to zero this rank's loss while retaining the full autograd graph.
        "surface_merge_loss_valid": (
            healthy if strict else torch.ones_like(healthy)
        ),
    }


def _raise_if_surface_merge_unhealthy(
    projection_stats: dict[str, torch.Tensor],
) -> None:
    """Raise for explicit, non-training diagnostics.

    Encoder forward deliberately does not call this function: rank-local
    exceptions are unsafe under DDP. Keeping it available preserves the useful
    single-process assertion behavior for tests and manual diagnostics.
    """
    unhealthy = _surface_merge_unhealthy_flags(projection_stats)
    if not bool(unhealthy.any()):
        return

    target_satisfied = projection_stats[
        "surface_requantization_target_satisfied"
    ].bool()
    saturated = projection_stats["surface_requantization_saturated"].bool()
    refinement_target_satisfied = projection_stats.get(
        "surface_refinement_target_satisfied",
        torch.ones_like(target_satisfied),
    ).bool()
    refinement_saturated = projection_stats.get(
        "surface_refinement_saturated",
        torch.zeros_like(saturated),
    ).bool()
    emergency_cap_hit = projection_stats["emergency_cap_hit"].bool()

    details = {
        "natural_voxel_to_pixel_ratio": projection_stats[
            "natural_voxel_to_pixel_ratio"
        ].detach().cpu().tolist(),
        "surface_voxel_resolution": projection_stats[
            "surface_voxel_resolution"
        ].detach().cpu().tolist(),
        "surface_requantization_ceiling": projection_stats[
            "surface_requantization_ceiling"
        ].detach().cpu().tolist(),
        "surface_requantization_steps": projection_stats[
            "surface_requantization_steps"
        ].detach().cpu().tolist(),
        "surface_refinement_floor": projection_stats.get(
            "surface_refinement_floor",
            torch.zeros_like(projection_stats["surface_voxel_resolution"]),
        ).detach().cpu().tolist(),
        "surface_refinement_steps": projection_stats.get(
            "surface_refinement_steps",
            torch.zeros_like(projection_stats["surface_requantization_steps"]),
        ).detach().cpu().tolist(),
        "target_satisfied": target_satisfied.detach().cpu().tolist(),
        "saturated": saturated.detach().cpu().tolist(),
        "refinement_target_satisfied": (
            refinement_target_satisfied.detach().cpu().tolist()
        ),
        "refinement_saturated": refinement_saturated.detach().cpu().tolist(),
        "emergency_cap_hit": emergency_cap_hit.detach().cpu().tolist(),
    }
    raise RuntimeError(
        "Strict surface-merge health check failed on this rank: "
        f"{details}"
    )


# Report section 20.77.1 fixes these before screen T1 runs.  Nearest rank, so
# every reported quantile is a displacement some Gaussian actually has: an
# interpolated quantile would invent a distance no primitive travelled, and the
# question T1 asks is "where is the typical primitive", not "what is a smooth
# summary of them".
OFFSET_DISTRIBUTION_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

# 0.5 voxel edges under the L-infinity norm is the half-edge: past it the
# Gaussian's centre is outside its own cube.  1.0 and 2.0 continue the same
# ruler.  Section 20.77.3 routes on these before any number exists.
OFFSET_DISTRIBUTION_THRESHOLDS = (0.5, 1.0, 2.0)


def _quantile_key(quantile: float) -> str:
    return f"gaussian_offset_to_voxel_p{int(round(quantile * 100)):02d}"


def _threshold_key(threshold: float) -> str:
    # One decimal always, so 1.0 reads `ge_1p0` rather than `ge_1`: the keys
    # are the ones report section 20.77.1 named before the screen ran.
    return (
        "gaussian_offset_to_voxel_fraction_ge_"
        + f"{threshold:.1f}".replace(".", "p")
    )


OFFSET_DISTRIBUTION_KEYS = (
    (
        "gaussian_offset_to_voxel_mean",
        "gaussian_offset_to_voxel_count",
        "gaussian_offset_to_voxel_distribution_max",
    )
    + tuple(_quantile_key(q) for q in OFFSET_DISTRIBUTION_QUANTILES)
    + tuple(_threshold_key(t) for t in OFFSET_DISTRIBUTION_THRESHOLDS)
)


def nearest_rank_quantile(ordered: torch.Tensor, quantile: float) -> torch.Tensor:
    """Pick the element at nearest rank from an ascending-sorted 1-D tensor."""

    count = ordered.numel()
    if count == 0:
        raise ValueError("nearest-rank quantile of an empty tensor is undefined")
    if not 0.0 < quantile <= 1.0:
        raise ValueError(f"quantile must lie in (0, 1]; got {quantile}")
    rank = min(max(int(math.ceil(quantile * count)) - 1, 0), count - 1)
    return ordered[rank]


def select_offset_values(
    offset_ratio: torch.Tensor,
    finite_offset_mask: torch.Tensor,
) -> torch.Tensor:
    """The valid, finite offset ratios as one flat float32 tensor."""

    return offset_ratio[finite_offset_mask].reshape(-1).to(torch.float32)


def offset_distribution_stats(values: torch.Tensor) -> dict[str, torch.Tensor]:
    """Summarize the per-Gaussian offset/voxel ratio, for screen T1 only.

    The encoder's own statistics block keeps a single `amax` of this tensor,
    which is what the training logs carry.  A maximum is the distance of the one
    Gaussian that travelled furthest; report section 20.77.0 records that the
    typical distance -- the one that decides whether displacement freedom is
    being used at all -- has never been measured.  This summarizes the *same*
    tensor rather than introducing a second definition of it, which is what gate
    T1-g2 checks by requiring `gaussian_offset_to_voxel_distribution_max` to
    equal the `gaussian_offset_to_voxel_max` already logged.

    Sorting is why this is not computed on every training step: it is guarded by
    `collect_offset_distribution_stats`, default False, so the trained path is
    unchanged (section 20.77.5).  Every value here is a scalar tensor, because
    `model_wrapper` logs `stats/<name>` for whatever the encoder returns.
    """

    if values.ndim != 1:
        raise ValueError(f"values must be 1-D; got shape {tuple(values.shape)}")
    count = values.numel()
    stats: dict[str, torch.Tensor] = {
        "gaussian_offset_to_voxel_count": values.new_tensor(float(count)),
    }
    if count == 0:
        # No usable value.  Emitting a zero mean here would be a claim that the
        # primitives do not move; the count is the honest answer and T1-g3 votes
        # the record out on it.
        return stats
    ordered, _ = torch.sort(values)
    stats["gaussian_offset_to_voxel_mean"] = values.mean()
    stats["gaussian_offset_to_voxel_distribution_max"] = ordered[-1]
    for quantile in OFFSET_DISTRIBUTION_QUANTILES:
        stats[_quantile_key(quantile)] = nearest_rank_quantile(ordered, quantile)
    for threshold in OFFSET_DISTRIBUTION_THRESHOLDS:
        stats[_threshold_key(threshold)] = (values >= threshold).to(
            torch.float32
        ).mean()
    return stats


def _valid_gaussian_pack_order(
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The row permutation `_pack_valid_gaussians` gathers with.

    Its own function because Arm Z's screen (report section 20.131.4) has to
    know which voxel each *packed* Gaussian row came from, and a second copy of
    this argsort living in the screen would be a different computation of the
    same thing the moment either drifted -- exactly what R-4 forbids.  One
    definition, two consumers.

    Returns `(order, packed_valid, valid_counts)`: the source index of each
    packed row, which packed rows are real rather than padding, and how many
    valid rows each batch entry had.
    """

    valid_counts = valid_mask.sum(dim=1)
    maximum_valid = int(valid_counts.max().item())
    if maximum_valid <= 0:
        raise RuntimeError("Cannot rasterize a batch with no valid Gaussians")

    order = torch.argsort(
        valid_mask.to(torch.int8),
        dim=1,
        descending=True,
        stable=True,
    )[:, :maximum_valid]
    packed_valid = (
        torch.arange(maximum_valid, device=valid_mask.device).unsqueeze(0)
        < valid_counts.unsqueeze(1)
    )
    return order, packed_valid, valid_counts


def _pack_valid_gaussians(
    gaussians: Gaussians,
    valid_mask: torch.Tensor,
) -> tuple[Gaussians, torch.Tensor]:
    """Remove inactive fixed surface slots before rasterization."""
    if valid_mask.dtype != torch.bool or valid_mask.ndim != 2:
        raise ValueError("valid_mask must be a boolean [batch, gaussian] tensor")
    if tuple(valid_mask.shape) != tuple(gaussians.opacities.shape):
        raise ValueError(
            "valid_mask must match Gaussian opacities; got "
            f"{tuple(valid_mask.shape)} and {tuple(gaussians.opacities.shape)}"
        )

    order, packed_valid, valid_counts = _valid_gaussian_pack_order(valid_mask)
    maximum_valid = order.shape[1]

    def gather(tensor: torch.Tensor) -> torch.Tensor:
        gather_index = order.reshape(
            order.shape[0],
            order.shape[1],
            *([1] * (tensor.ndim - 2)),
        ).expand(order.shape[0], order.shape[1], *tensor.shape[2:])
        return tensor.gather(1, gather_index)

    packed_opacities = gather(gaussians.opacities)
    packed_opacities = torch.where(
        packed_valid,
        packed_opacities,
        torch.zeros_like(packed_opacities),
    )
    return (
        Gaussians(
            means=gather(gaussians.means),
            covariances=gather(gaussians.covariances),
            scales=gather(gaussians.scales),
            rotations=gather(gaussians.rotations),
            harmonics=gather(gaussians.harmonics),
            opacities=packed_opacities,
        ),
        valid_counts,
    )


class DirectFeatureProjection(nn.Module):
    """Compact Omega projection with optional per-view feature normalization."""

    def __init__(self, in_channels: int, out_channels: int, groups: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.projection = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )
        if groups > 0:
            self.normalization = nn.GroupNorm(groups, out_channels)
            self.activation = nn.GELU()
        else:
            self.normalization = nn.Identity()
            self.activation = nn.Identity()

    @property
    def weight(self) -> nn.Parameter:
        return self.projection.weight

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.activation(self.normalization(self.projection(features)))


def _per_voxel_chunked(
    head: nn.Module,
    chunk_size: int,
    arguments: Sequence[Optional[torch.Tensor]],
) -> torch.Tensor:
    """Run a per-voxel Gaussian head over slices of rows, recomputing each slice.

    WHY THE HEADS AND NOT THE TRUNK.  Every level of `SparseUNetWithAttention`
    below the first is entered through a stride-2 convolution, so the trunk does
    most of its work on an eighth of the rows and its activations are not what
    fills the card.  The heads are the opposite shape: they hold
    `[voxel, slot, hidden]` and nothing reduces the voxel axis.  At the sizes the
    delivery arm reaches -- of order six million voxels at thirty-two context
    views -- one such tensor is several gigabytes, and the allocation that failed
    in the measured out-of-memory was inside `SurfaceSlotConditioner`, past every
    voxel knob the config owns.

    WHY SLICING IS EXACT.  Both heads are functions of a single voxel's own row.
    The only reduction either performs is over the slot axis
    (`slot_code.sum(dim=1)` in the representative head), every normalisation is
    an `nn.LayerNorm` over the channel axis, and no operator mixes rows.  Slicing
    the row axis therefore changes the result only through the matmul tiling that
    a different row count makes the BLAS library choose, which is why gate AC-3
    is written as a tolerance for `chunk_size > 0` and as bit-equality only for
    `chunk_size == 0`, where this function returns the original call unchanged.

    WHY SLICING ALONE IS NOT ENOUGH.  Chunking bounds the peak only when nothing
    is retained for the backward pass, which holds under `no_grad` and fails
    while training: without recomputation every slice's activations stay live and
    the sum is what it always was.  Each slice is therefore wrapped in
    `torch.utils.checkpoint` when a gradient is being built, following the
    pattern `SparseResidualPyramid` already uses in `common/sparse_net.py`.

    WHAT IT COSTS.  Report 20.292.3 measured the opposite case -- thirteen
    serialized transformer blocks recomputed -- at 12.71x the step time, and Arm
    HT died on that gate.  The region recomputed here is a handful of linears and
    GELUs rather than attention over a million rows, so the two are not
    comparable, but that reading is the reason gate AC-2 exists and is read
    before this switch is turned on for a real run.
    """
    if chunk_size <= 0:
        return head(*arguments)

    rows: Optional[int] = None
    for argument in arguments:
        if argument is None:
            continue
        if rows is None:
            rows = argument.shape[0]
        elif argument.shape[0] != rows:
            raise ValueError(
                "per-voxel head arguments disagree on the voxel count; chunking "
                "would slice them apart"
            )
    if rows is None:
        raise ValueError("a per-voxel head was called with no tensor arguments")
    if rows <= chunk_size:
        return head(*arguments)

    # `no_grad` already bounds the peak by itself, and wrapping a slice that will
    # never be differentiated would pay the recomputation for nothing.
    recompute = torch.is_grad_enabled()
    outputs = []
    for start in range(0, rows, chunk_size):
        stop = min(start + chunk_size, rows)
        sliced = [
            None if argument is None else argument[start:stop]
            for argument in arguments
        ]
        if recompute:
            outputs.append(
                torch.utils.checkpoint.checkpoint(
                    head, *sliced, use_reentrant=False
                )
            )
        else:
            outputs.append(head(*sliced))
    return torch.cat(outputs, dim=0)


class SurfaceSlotConditioner(nn.Module):
    """Add a shared, permutation-equivariant residual to Gaussian slots."""

    def __init__(
        self,
        *,
        voxel_channels: int,
        omega_channels: int,
        omega_projection_channels: int,
        hidden_channels: int,
        parameters_per_surface: int,
        local_geometry_channels: int = 0,
        residual_layer: bool = False,
        include_rgb: bool = False,
    ) -> None:
        super().__init__()
        channel_values = {
            "voxel_channels": voxel_channels,
            "omega_channels": omega_channels,
            "omega_projection_channels": omega_projection_channels,
            "hidden_channels": hidden_channels,
            "parameters_per_surface": parameters_per_surface,
        }
        for name, value in channel_values.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(local_geometry_channels, bool)
            or not isinstance(local_geometry_channels, int)
            or local_geometry_channels not in (0, 7)
        ):
            raise ValueError("local_geometry_channels must be either 0 or 7")

        self.voxel_channels = voxel_channels
        self.omega_channels = omega_channels
        self.omega_projection_channels = omega_projection_channels
        self.hidden_channels = hidden_channels
        self.parameters_per_surface = parameters_per_surface
        self.local_geometry_channels = local_geometry_channels

        # Bias-free projection makes the code depend only on the representative's
        # deviation from the corresponding voxel-mean Omega feature.
        self.omega_projection = nn.Linear(
            omega_channels,
            omega_projection_channels,
            bias=False,
        )
        self.voxel_projection = nn.Linear(voxel_channels, hidden_channels)
        self.slot_projection = nn.Linear(
            omega_projection_channels + 3,
            hidden_channels,
            bias=False,
        )
        self.output_projection = nn.Linear(
            hidden_channels,
            parameters_per_surface,
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        if local_geometry_channels:
            # Arm S5-a-I (report section 20.80.2).  Zero-initialised and
            # bias-free, so the conditioner starts as the exact function L3-A
            # trained: the extra term enters the hidden sum as a literal zero
            # and only the gradient can move it.
            self.local_geometry_projection = nn.Linear(
                local_geometry_channels,
                hidden_channels,
                bias=False,
            )
            nn.init.zeros_(self.local_geometry_projection.weight)
        self.include_rgb = bool(include_rgb)
        if self.include_rgb:
            self.rgb_projection = nn.Linear(6, hidden_channels, bias=False)
            nn.init.zeros_(self.rgb_projection.weight)
        self.residual_layer = bool(residual_layer)
        if self.residual_layer:
            self.res_norm = nn.LayerNorm(hidden_channels)
            self.res_in = nn.Linear(hidden_channels, hidden_channels)
            self.res_out = nn.Linear(hidden_channels, hidden_channels)
            nn.init.zeros_(self.res_out.weight)
            nn.init.zeros_(self.res_out.bias)

    def forward(
        self,
        slot_parameters: torch.Tensor,
        voxel_features: torch.Tensor,
        voxel_mean_omega: torch.Tensor,
        representative_omega: torch.Tensor,
        representative_local_xyz: torch.Tensor,
        representative_validity: torch.Tensor,
        local_geometry_statistics: Optional[torch.Tensor] = None,
        voxel_mean_rgb: Optional[torch.Tensor] = None,
        representative_rgb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if slot_parameters.ndim != 3:
            raise ValueError("slot_parameters must have shape [voxel, slot, parameter]")
        num_voxels, num_slots, num_parameters = slot_parameters.shape
        if num_parameters != self.parameters_per_surface:
            raise ValueError("slot parameter channels do not match the conditioner")
        if tuple(voxel_features.shape) != (num_voxels, self.voxel_channels):
            raise ValueError("voxel_features do not match the conditioner channels")
        if tuple(voxel_mean_omega.shape) != (num_voxels, self.omega_channels):
            raise ValueError("voxel_mean_omega does not match the conditioner channels")
        if tuple(representative_omega.shape) != (
            num_voxels,
            num_slots,
            self.omega_channels,
        ):
            raise ValueError("representative_omega must align with voxel slots")
        if tuple(representative_local_xyz.shape) != (num_voxels, num_slots, 3):
            raise ValueError("representative_local_xyz must align with voxel slots")
        if (
            representative_validity.dtype != torch.bool
            or tuple(representative_validity.shape) != (num_voxels, num_slots)
        ):
            raise ValueError("representative_validity must be a boolean voxel-slot mask")
        if hasattr(self, "local_geometry_projection"):
            expected_local_geometry_shape = (
                num_voxels,
                num_slots,
                self.local_geometry_channels,
            )
            if local_geometry_statistics is None or tuple(
                local_geometry_statistics.shape
            ) != expected_local_geometry_shape:
                raise ValueError(
                    "local_geometry_statistics must have shape "
                    f"{expected_local_geometry_shape}"
                )
            if not local_geometry_statistics.is_floating_point():
                raise ValueError("local_geometry_statistics must be floating point")
        elif local_geometry_statistics is not None:
            raise ValueError(
                "local_geometry_statistics were supplied to a conditioner without "
                "local geometry channels"
            )

        valid = representative_validity.unsqueeze(-1)
        representative_omega_code = self.omega_projection(representative_omega.to(dtype=self.omega_projection.weight.dtype))
        voxel_mean_omega_code = self.omega_projection(voxel_mean_omega.to(dtype=self.omega_projection.weight.dtype))
        omega_delta = torch.where(
            valid,
            representative_omega_code - voxel_mean_omega_code.unsqueeze(1),
            torch.zeros_like(representative_omega_code),
        )
        local_xyz = torch.where(
            valid,
            representative_local_xyz,
            torch.zeros_like(representative_local_xyz),
        )
        slot_code = torch.cat(
            (omega_delta, local_xyz),
            dim=-1,
        )

        # Project the voxel feature once, before broadcasting the compact hidden
        # representation over slots. This avoids materializing N x S x C_voxel.
        voxel_hidden = self.voxel_projection(voxel_features)
        slot_hidden = self.slot_projection(slot_code)
        if hasattr(self, "local_geometry_projection"):
            # Same treatment the representative geometry head gives these
            # channels: scrub non-finite moments, zero the invalid slots, and
            # add into the hidden sum before the nonlinearity.
            safe_local_geometry = torch.nan_to_num(
                local_geometry_statistics.to(dtype=slot_hidden.dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            safe_local_geometry = torch.where(
                valid,
                safe_local_geometry,
                torch.zeros_like(safe_local_geometry),
            )
            slot_hidden = slot_hidden + self.local_geometry_projection(
                safe_local_geometry
            )
        if getattr(self, "include_rgb", False) and voxel_mean_rgb is not None and representative_rgb is not None:
            rep_rgb = representative_rgb.to(dtype=slot_hidden.dtype)
            mean_rgb = voxel_mean_rgb.to(dtype=slot_hidden.dtype).unsqueeze(1)
            rgb_feat = torch.cat((rep_rgb, rep_rgb - mean_rgb), dim=-1)
            rgb_feat = torch.where(valid, rgb_feat, torch.zeros_like(rgb_feat))
            slot_hidden = slot_hidden + self.rgb_projection(rgb_feat)
        hidden = F.gelu(voxel_hidden.unsqueeze(1) + slot_hidden)
        if getattr(self, "residual_layer", False):
            hidden = hidden + self.res_out(F.gelu(self.res_in(self.res_norm(hidden))))
        residual = self.output_projection(hidden)
        residual = torch.where(valid, residual, torch.zeros_like(residual))
        return slot_parameters + residual


class RepresentativeGaussianHead(nn.Module):
    """Predict a complete Gaussian from each selected surface observation."""

    metadata_input_channels = 15

    def __init__(
        self,
        *,
        voxel_channels: int,
        omega_channels: int,
        omega_projection_channels: int,
        metadata_projection_channels: int,
        hidden_channels: int,
        num_surfaces: int,
        parameters_per_surface: int,
        initial_opacity: float,
        initial_scale_raw: float,
        rotation_identity_residual: bool,
    ) -> None:
        super().__init__()
        integer_channels = {
            "voxel_channels": voxel_channels,
            "omega_channels": omega_channels,
            "omega_projection_channels": omega_projection_channels,
            "metadata_projection_channels": metadata_projection_channels,
            "hidden_channels": hidden_channels,
            "num_surfaces": num_surfaces,
            "parameters_per_surface": parameters_per_surface,
        }
        for name, value in integer_channels.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if omega_projection_channels + metadata_projection_channels != hidden_channels:
            raise ValueError(
                "representative Omega and metadata projection widths must sum to "
                "the hidden width"
            )
        if parameters_per_surface < 11:
            raise ValueError(
                "Gaussian layout must contain opacity, offset, scale, and rotation"
            )
        if not 0 < initial_opacity < 1:
            raise ValueError("initial_opacity must lie strictly between zero and one")
        if not math.isfinite(initial_scale_raw):
            raise ValueError("initial_scale_raw must be finite")

        self.in_channels = voxel_channels
        self.out_channels = num_surfaces * parameters_per_surface
        self.num_gaussian_parameters = self.out_channels
        self.num_surfaces = num_surfaces
        self.parameters_per_surface = parameters_per_surface
        self.omega_channels = omega_channels
        self.hidden_channels = hidden_channels

        self.omega_normalization = nn.LayerNorm(omega_channels)
        self.omega_projection = nn.Linear(
            omega_channels,
            omega_projection_channels,
        )
        self.metadata_normalization = nn.LayerNorm(self.metadata_input_channels)
        self.metadata_projection = nn.Linear(
            self.metadata_input_channels,
            metadata_projection_channels,
        )
        self.voxel_normalization = nn.LayerNorm(voxel_channels)
        self.voxel_projection = nn.Linear(voxel_channels, hidden_channels)
        self.set_projection = nn.Linear(hidden_channels, hidden_channels)
        self.residual_normalization = nn.LayerNorm(hidden_channels)
        self.residual_in = nn.Linear(hidden_channels, hidden_channels)
        self.residual_out = nn.Linear(hidden_channels, hidden_channels)
        self.output_normalization = nn.LayerNorm(hidden_channels)
        self.output_projection = nn.Linear(
            hidden_channels,
            parameters_per_surface,
        )
        self._init_stable_output(
            initial_opacity=initial_opacity,
            initial_scale_raw=initial_scale_raw,
            rotation_identity_residual=rotation_identity_residual,
        )

    def _init_stable_output(
        self,
        *,
        initial_opacity: float,
        initial_scale_raw: float,
        rotation_identity_residual: bool,
    ) -> None:
        with torch.no_grad():
            self.output_projection.weight.zero_()
            bias = self.output_projection.bias
            bias.zero_()
            bias[0] = math.log(initial_opacity / (1 - initial_opacity))
            bias[4:7] = initial_scale_raw
            if not rotation_identity_residual:
                # Quaternion convention is xyzw.
                bias[10] = 1

    def forward(
        self,
        voxel_features: torch.Tensor,
        omega_features: torch.Tensor,
        rgb: torch.Tensor,
        local_xyz: torch.Tensor,
        confidence: torch.Tensor,
        source_view_directions: torch.Tensor,
        support: torch.Tensor,
        validity: torch.Tensor,
    ) -> torch.Tensor:
        if voxel_features.ndim != 2:
            raise ValueError("voxel_features must have shape [voxel, channel]")
        num_voxels = voxel_features.shape[0]
        expected_slots = (num_voxels, self.num_surfaces)
        expected_shapes = {
            "omega_features": (*expected_slots, self.omega_channels),
            "rgb": (*expected_slots, 3),
            "local_xyz": (*expected_slots, 3),
            "confidence": (*expected_slots, 1),
            "source_view_directions": (*expected_slots, 3),
            "support": (*expected_slots, 5),
        }
        values = {
            "omega_features": omega_features,
            "rgb": rgb,
            "local_xyz": local_xyz,
            "confidence": confidence,
            "source_view_directions": source_view_directions,
            "support": support,
        }
        if voxel_features.shape[1] != self.in_channels:
            raise ValueError("voxel feature channels do not match the representative head")
        for name, expected_shape in expected_shapes.items():
            if tuple(values[name].shape) != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
        if validity.dtype != torch.bool or tuple(validity.shape) != expected_slots:
            raise ValueError("validity must be a boolean voxel-slot mask")

        valid = validity.unsqueeze(-1)
        omega_features = torch.where(valid, omega_features, torch.zeros_like(omega_features))
        metadata = torch.cat(
            (rgb, local_xyz, confidence, source_view_directions, support),
            dim=-1,
        )
        metadata = torch.where(valid, metadata, torch.zeros_like(metadata))
        slot_code = torch.cat(
            (
                self.omega_projection(self.omega_normalization(omega_features)),
                self.metadata_projection(self.metadata_normalization(metadata)),
            ),
            dim=-1,
        )
        slot_code = torch.where(valid, slot_code, torch.zeros_like(slot_code))
        valid_count = valid.sum(dim=1).clamp_min(1).to(slot_code.dtype)
        set_code = slot_code.sum(dim=1) / valid_count
        hidden = F.gelu(
            slot_code
            + self.voxel_projection(
                self.voxel_normalization(voxel_features)
            ).unsqueeze(1)
            + self.set_projection(set_code).unsqueeze(1)
        )
        hidden = hidden + self.residual_out(
            F.gelu(self.residual_in(self.residual_normalization(hidden)))
        )
        parameters = self.output_projection(self.output_normalization(hidden))
        return torch.where(valid, parameters, torch.zeros_like(parameters))


class RepresentativeGeometryResidualHead(nn.Module):
    """Refine shared spatial Gaussian geometry with slot-specific evidence."""

    geometry_channels = 11

    def __init__(
        self,
        *,
        voxel_channels: int,
        omega_channels: int,
        omega_projection_channels: int,
        rgb_projection_channels: int,
        xyz_projection_channels: int,
        confidence_projection_channels: int,
        base_projection_channels: int,
        hidden_channels: int,
        num_surfaces: int,
        parameters_per_surface: int,
        local_geometry_channels: int = 0,
    ) -> None:
        super().__init__()
        integer_channels = {
            "voxel_channels": voxel_channels,
            "omega_channels": omega_channels,
            "omega_projection_channels": omega_projection_channels,
            "rgb_projection_channels": rgb_projection_channels,
            "xyz_projection_channels": xyz_projection_channels,
            "confidence_projection_channels": confidence_projection_channels,
            "base_projection_channels": base_projection_channels,
            "hidden_channels": hidden_channels,
            "num_surfaces": num_surfaces,
            "parameters_per_surface": parameters_per_surface,
        }
        for name, value in integer_channels.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(local_geometry_channels, bool)
            or not isinstance(local_geometry_channels, int)
            or local_geometry_channels not in (0, 7)
        ):
            raise ValueError("local_geometry_channels must be either 0 or 7")
        if parameters_per_surface < self.geometry_channels:
            raise ValueError(
                "Gaussian layout must contain opacity, offset, scale, and rotation"
            )

        slot_input_channels = (
            omega_projection_channels
            + rgb_projection_channels
            + xyz_projection_channels
            + confidence_projection_channels
            + base_projection_channels
        )
        self.in_channels = voxel_channels
        self.omega_channels = omega_channels
        self.hidden_channels = hidden_channels
        self.num_surfaces = num_surfaces
        self.parameters_per_surface = parameters_per_surface
        self.local_geometry_channels = local_geometry_channels

        # Normalize only homogeneous feature groups. Mixing these values in one
        # LayerNorm makes RGB and local geometry depend on camera-frame rotation
        # or the scheduled context support distribution.
        self.omega_normalization = nn.LayerNorm(omega_channels)
        self.omega_projection = nn.Linear(
            omega_channels,
            omega_projection_channels,
        )
        self.rgb_projection = nn.Linear(3, rgb_projection_channels)
        self.xyz_projection = nn.Linear(3, xyz_projection_channels)
        self.confidence_projection = nn.Linear(1, confidence_projection_channels)
        self.base_normalization = nn.LayerNorm(self.geometry_channels)
        self.base_projection = nn.Linear(
            self.geometry_channels,
            base_projection_channels,
        )
        self.slot_projection = nn.Linear(slot_input_channels, hidden_channels)
        self.voxel_normalization = nn.LayerNorm(voxel_channels)
        self.voxel_projection = nn.Linear(voxel_channels, hidden_channels)
        self.set_projection = nn.Linear(hidden_channels, hidden_channels)
        self.residual_normalization = nn.LayerNorm(hidden_channels)
        self.residual_in = nn.Linear(hidden_channels, hidden_channels)
        self.residual_out = nn.Linear(hidden_channels, hidden_channels)
        self.output_normalization = nn.LayerNorm(hidden_channels)
        self.output_projection = nn.Linear(
            hidden_channels,
            self.geometry_channels,
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        # Construct this after every historical layer so enabling the branch cannot
        # advance the initialization stream used by an existing parameter.
        if local_geometry_channels:
            self.local_geometry_projection = nn.Linear(
                local_geometry_channels,
                hidden_channels,
                bias=False,
            )
            nn.init.zeros_(self.local_geometry_projection.weight)

    def forward(
        self,
        base_parameters: torch.Tensor,
        voxel_features: torch.Tensor,
        omega_features: torch.Tensor,
        rgb: torch.Tensor,
        local_xyz: torch.Tensor,
        confidence: torch.Tensor,
        validity: torch.Tensor,
        *,
        local_geometry_statistics: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if base_parameters.ndim != 3:
            raise ValueError(
                "base_parameters must have shape [voxel, slot, parameter]"
            )
        num_voxels, num_surfaces, num_parameters = base_parameters.shape
        if (num_surfaces, num_parameters) != (
            self.num_surfaces,
            self.parameters_per_surface,
        ):
            raise ValueError("base Gaussian parameters do not match residual head")
        if tuple(voxel_features.shape) != (num_voxels, self.in_channels):
            raise ValueError("voxel features do not match residual head")
        expected_slots = (num_voxels, self.num_surfaces)
        expected_shapes = {
            "omega_features": (*expected_slots, self.omega_channels),
            "rgb": (*expected_slots, 3),
            "local_xyz": (*expected_slots, 3),
            "confidence": (*expected_slots, 1),
        }
        values = {
            "omega_features": omega_features,
            "rgb": rgb,
            "local_xyz": local_xyz,
            "confidence": confidence,
        }
        for name, expected_shape in expected_shapes.items():
            if tuple(values[name].shape) != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
        if validity.dtype != torch.bool or tuple(validity.shape) != expected_slots:
            raise ValueError("validity must be a boolean voxel-slot mask")
        if hasattr(self, "local_geometry_projection"):
            expected_local_geometry_shape = (
                *expected_slots,
                self.local_geometry_channels,
            )
            if local_geometry_statistics is None or tuple(
                local_geometry_statistics.shape
            ) != expected_local_geometry_shape:
                raise ValueError(
                    "local_geometry_statistics must have shape "
                    f"{expected_local_geometry_shape}"
                )
            if not local_geometry_statistics.is_floating_point():
                raise ValueError("local_geometry_statistics must be floating point")
            if local_geometry_statistics.device != base_parameters.device:
                raise ValueError(
                    "local_geometry_statistics must be on the same device as "
                    "base_parameters"
                )
        elif local_geometry_statistics is not None:
            raise ValueError(
                "local_geometry_statistics were supplied to a head without local "
                "geometry conditioning"
            )

        valid = validity.unsqueeze(-1)
        base_geometry = base_parameters[..., : self.geometry_channels]
        slot_code = torch.cat(
            (
                self.omega_projection(self.omega_normalization(omega_features)),
                self.rgb_projection(rgb - 0.5),
                self.xyz_projection(local_xyz),
                self.confidence_projection(confidence * 2 - 1),
                self.base_projection(self.base_normalization(base_geometry)),
            ),
            dim=-1,
        )
        slot_code = self.slot_projection(slot_code)
        slot_code = torch.where(valid, slot_code, torch.zeros_like(slot_code))
        valid_count = valid.sum(dim=1).clamp_min(1).to(slot_code.dtype)
        set_code = slot_code.sum(dim=1) / valid_count
        hidden = (
            slot_code
            + self.voxel_projection(
                self.voxel_normalization(voxel_features)
            ).unsqueeze(1)
            + self.set_projection(set_code).unsqueeze(1)
        )
        if hasattr(self, "local_geometry_projection"):
            safe_local_geometry = torch.nan_to_num(
                local_geometry_statistics.to(dtype=slot_code.dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            safe_local_geometry = torch.where(
                valid,
                safe_local_geometry,
                torch.zeros_like(safe_local_geometry),
            )
            hidden = hidden + self.local_geometry_projection(safe_local_geometry)
        hidden = F.gelu(hidden)
        hidden = hidden + self.residual_out(
            F.gelu(self.residual_in(self.residual_normalization(hidden)))
        )
        residual = self.output_projection(self.output_normalization(hidden))
        residual = torch.where(valid, residual, torch.zeros_like(residual))
        return torch.cat(
            (
                base_geometry + residual,
                base_parameters[..., self.geometry_channels :],
            ),
            dim=-1,
        )


class RepresentativeSHResidualHead(nn.Module):
    """Add a slot-specific raw spherical-harmonics residual to a shared head."""

    geometry_channels = 11

    def __init__(
        self,
        *,
        voxel_channels: int,
        omega_channels: int,
        omega_projection_channels: int,
        rgb_projection_channels: int,
        xyz_projection_channels: int,
        confidence_projection_channels: int,
        ray_projection_channels: int,
        support_projection_channels: int,
        base_projection_channels: int,
        hidden_channels: int,
        num_surfaces: int,
        parameters_per_surface: int,
    ) -> None:
        super().__init__()
        integer_channels = {
            "voxel_channels": voxel_channels,
            "omega_channels": omega_channels,
            "omega_projection_channels": omega_projection_channels,
            "rgb_projection_channels": rgb_projection_channels,
            "xyz_projection_channels": xyz_projection_channels,
            "confidence_projection_channels": confidence_projection_channels,
            "ray_projection_channels": ray_projection_channels,
            "support_projection_channels": support_projection_channels,
            "base_projection_channels": base_projection_channels,
            "hidden_channels": hidden_channels,
            "num_surfaces": num_surfaces,
            "parameters_per_surface": parameters_per_surface,
        }
        for name, value in integer_channels.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if parameters_per_surface <= self.geometry_channels:
            raise ValueError(
                "Gaussian layout must contain a non-empty SH residual suffix"
            )

        self.in_channels = voxel_channels
        self.omega_channels = omega_channels
        self.hidden_channels = hidden_channels
        self.num_surfaces = num_surfaces
        self.parameters_per_surface = parameters_per_surface
        self.sh_channels = parameters_per_surface - self.geometry_channels

        slot_input_channels = (
            omega_projection_channels
            + rgb_projection_channels
            + xyz_projection_channels
            + confidence_projection_channels
            + ray_projection_channels
            + support_projection_channels
            + base_projection_channels
        )
        self.omega_normalization = nn.LayerNorm(omega_channels)
        self.omega_projection = nn.Linear(
            omega_channels,
            omega_projection_channels,
        )
        self.rgb_projection = nn.Linear(3, rgb_projection_channels)
        self.xyz_projection = nn.Linear(3, xyz_projection_channels)
        self.confidence_projection = nn.Linear(1, confidence_projection_channels)
        self.ray_projection = nn.Linear(3, ray_projection_channels)
        self.support_projection = nn.Linear(5, support_projection_channels)
        self.base_sh_normalization = nn.LayerNorm(self.sh_channels)
        self.base_projection = nn.Linear(
            self.sh_channels,
            base_projection_channels,
        )
        self.slot_projection = nn.Linear(slot_input_channels, hidden_channels)
        self.voxel_normalization = nn.LayerNorm(voxel_channels)
        self.voxel_projection = nn.Linear(voxel_channels, hidden_channels)
        self.set_projection = nn.Linear(hidden_channels, hidden_channels)
        self.residual_normalization = nn.LayerNorm(hidden_channels)
        self.residual_in = nn.Linear(hidden_channels, hidden_channels)
        self.residual_out = nn.Linear(hidden_channels, hidden_channels)
        self.output_normalization = nn.LayerNorm(hidden_channels)
        self.output_projection = nn.Linear(hidden_channels, self.sh_channels)
        # Preserve the established shared head exactly at initialization.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        base_parameters: torch.Tensor,
        voxel_features: torch.Tensor,
        omega_features: torch.Tensor,
        rgb: torch.Tensor,
        local_xyz: torch.Tensor,
        confidence: torch.Tensor,
        source_view_directions: torch.Tensor,
        support: torch.Tensor,
        validity: torch.Tensor,
    ) -> torch.Tensor:
        if base_parameters.ndim != 3:
            raise ValueError(
                "base_parameters must have shape [voxel, slot, parameter]"
            )
        num_voxels, num_surfaces, num_parameters = base_parameters.shape
        if (num_surfaces, num_parameters) != (
            self.num_surfaces,
            self.parameters_per_surface,
        ):
            raise ValueError("base Gaussian parameters do not match SH residual head")
        if tuple(voxel_features.shape) != (num_voxels, self.in_channels):
            raise ValueError("voxel features do not match SH residual head")
        expected_slots = (num_voxels, self.num_surfaces)
        expected_shapes = {
            "omega_features": (*expected_slots, self.omega_channels),
            "rgb": (*expected_slots, 3),
            "local_xyz": (*expected_slots, 3),
            "confidence": (*expected_slots, 1),
            "source_view_directions": (*expected_slots, 3),
            "support": (*expected_slots, 5),
        }
        values = {
            "omega_features": omega_features,
            "rgb": rgb,
            "local_xyz": local_xyz,
            "confidence": confidence,
            "source_view_directions": source_view_directions,
            "support": support,
        }
        for name, expected_shape in expected_shapes.items():
            if tuple(values[name].shape) != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
        if validity.dtype != torch.bool or tuple(validity.shape) != expected_slots:
            raise ValueError("validity must be a boolean voxel-slot mask")

        valid = validity.unsqueeze(-1)
        omega_features = torch.where(
            valid, omega_features, torch.zeros_like(omega_features)
        )
        rgb = torch.where(valid, rgb, torch.zeros_like(rgb))
        local_xyz = torch.where(valid, local_xyz, torch.zeros_like(local_xyz))
        confidence = torch.where(
            valid, confidence, torch.zeros_like(confidence)
        )
        source_view_directions = torch.where(
            valid,
            source_view_directions,
            torch.zeros_like(source_view_directions),
        )
        support = torch.where(valid, support, torch.zeros_like(support))
        base_sh = base_parameters[..., self.geometry_channels :]
        base_sh_input = torch.where(valid, base_sh, torch.zeros_like(base_sh))
        slot_code = torch.cat(
            (
                self.omega_projection(self.omega_normalization(omega_features)),
                self.rgb_projection(rgb - 0.5),
                self.xyz_projection(local_xyz),
                self.confidence_projection(confidence * 2 - 1),
                self.ray_projection(source_view_directions),
                self.support_projection(support),
                self.base_projection(self.base_sh_normalization(base_sh_input)),
            ),
            dim=-1,
        )
        slot_code = self.slot_projection(slot_code)
        slot_code = torch.where(valid, slot_code, torch.zeros_like(slot_code))
        valid_count = valid.sum(dim=1).clamp_min(1).to(slot_code.dtype)
        set_code = slot_code.sum(dim=1) / valid_count
        hidden = F.gelu(
            slot_code
            + self.voxel_projection(
                self.voxel_normalization(voxel_features)
            ).unsqueeze(1)
            + self.set_projection(set_code).unsqueeze(1)
        )
        hidden = hidden + self.residual_out(
            F.gelu(self.residual_in(self.residual_normalization(hidden)))
        )
        residual = self.output_projection(self.output_normalization(hidden))
        residual = torch.where(valid, residual, torch.zeros_like(residual))
        return torch.cat(
            (
                base_parameters[..., : self.geometry_channels],
                base_sh + residual,
            ),
            dim=-1,
        )


@dataclass
class EncoderVolSplatCfg:
    """Configuration for the VGGT-Omega-backed VolSplat encoder."""
    name: Literal["volsplat"]
    d_feature: int
    num_surfaces: int
    visualizer: EncoderVisualizerVolSplatCfg
    gaussian_adapter: GaussianAdapterCfg
    gaussians_per_pixel: int
    downscale_factor: int
    shim_patch_size: int

    num_scales: int
    upsample_factor: int
    lowest_feature_resolution: int

    # Gaussian regressor
    gaussian_regressor_channels: int
    init_sh_input_img: bool

    # loss config
    return_depth: bool

    # only depth
    train_depth_only: bool

    vggt_feature_dim: int
    vggt_project_dim: int
    vggt_align_metric_scale: bool
    vggt_scale_epsilon: float
    vggt_max_depth_bound_fraction: float

    # voxel resolution
    voxel_resolution: float

    max_sparse_voxels_per_sample: Optional[int] = None
    vggt_activation_checkpointing: bool = False
    vggt_lora_enabled: bool = False
    vggt_lora_r: int = 32
    vggt_lora_alpha: float = 32.0
    vggt_lora_patch_embed_start: int = 12
    vggt_dense_head_chunk_size: int = 4
    vggt_geo_anchor_weight: float = 0.0
    pose_free_prob: float = 0.0
    # Task #269.  Number of voxel rows a per-voxel Gaussian head processes at a
    # time; 0 leaves the heads called exactly as before.  `_per_voxel_chunked`
    # carries the argument for why this is the knob that matters and why it is
    # sound.  Note that `vggt_activation_checkpointing` above cannot substitute
    # for it on any arm in the delivery lineage: `MultiViewVGGTOmega`'s
    # `_run_aggregator` gates recomputation on `not self._frozen`, so on a frozen
    # frontend that flag is inert.
    voxel_head_checkpoint_chunk: int = 0
    # The dtype the frozen frontend's spatial features are stored in.  At 32
    # context views and 512x960 these are 7.5 GiB in fp32 and the single largest
    # tensor the voxel path holds; the aggregator that produced them already ran
    # in bf16, so "bf16" stores what was computed rather than an upcast of it.
    # "fp32" is the default and is the path every sealed number was measured on.
    frontend_spatial_feature_dtype: Literal["fp32", "bf16", "fp16"] = "fp32"
    vggt_geometry_mode: Literal[
        "dataset_camera_scaled_depth",
        "predicted_camera_sim3",
        # Report 20.208.4 / 20.209.  Eval only, and never set by a training
        # recipe: the voxelisation happens in the frontend's own frame at the
        # frontend's own scale, and the fit onto the sealed world is applied to
        # the finished Gaussians by the SOTA suite's adapter, along the same
        # code path the three released fitted rows take.  It is mutually
        # exclusive with `vggt_align_metric_scale`, which the frontend enforces.
        "predicted_camera_native",
    ] = "dataset_camera_scaled_depth"
    # Section 20.17.3 constraint 2: the frontend is the *only* thing this switch
    # is allowed to change.  Everything downstream — voxeliser, regressor,
    # Gaussian head, losses — reads the same key set either way, so an arm pair
    # that differs only here isolates the frontend.
    # Report 20.87 (JP).  False is the sealed behaviour: the renderer gets the
    # dataset's target cameras and no second frontend pass happens, so every arm
    # trained before this field existed is unaffected by its presence.
    joint_pose_target_alignment: bool = False
    joint_pose_target_intrinsics: Literal["predicted", "dataset"] = "predicted"
    depth_backbone: Literal["vggt_omega", "da3_giant"] = "vggt_omega"
    da3_process_res: int = 504
    da3_camera_conditioning: Literal["sealed", "none"] = "sealed"
    da3_config_path: Optional[str] = None
    da3_weights_path: Optional[str] = None
    regressor_mode: Literal["legacy_2d", "direct_3d"] = "legacy_2d"
    direct_feature_channels_per_scale: int = 16
    appearance_cnn_stem: bool = False
    appearance_cnn_channels: int = 32
    appearance_cnn_chunk_size: int = 4
    appearance_cnn_stem_version: Literal["v1", "v2_fast"] = "v1"
    appearance_depth_refine: bool = False
    appearance_stem_bf16: bool = False
    vggt_max_long_side: Optional[int] = None
    encoder_input_shape: Optional[list[int]] = None
    vggt_dense_head_bf16: bool = False
    spatial_feature_skip_upsample: bool = False
    epipolar_metric_scale_refine: bool = False
    sim3_robust_irls: bool = False
    unfreeze_camera_head: bool = False
    cam_loss_weight: float = 0.25
    cam_prox_weight: float = 0.1
    voxel_level_content_mode: Literal["off", "nyquist_geom", "nyquist_mean", "nyquist_max"] = "off"
    sparse_residual_signed: bool = False
    opacity_cull_threshold: float = 0.0
    opacity_rectify_eps: float = 0.0
    train_pose_jitter_rot_deg: float = 0.0
    train_pose_jitter_trans_frac: float = 0.0
    radial_contraction: bool = False
    radial_contraction_quantile: float = 0.25
    surface_merge_view_balanced: bool = False
    surface_merge_use_vggt_confidence: bool = False
    voxel_resolution_mode: Literal["fixed", "pixel_footprint"] = "fixed"
    voxel_pixel_footprint_multiplier: float = 8.0
    voxel_resolution_min: float = 0.001
    # The lower bound has a job -- see `_forward_pixel_aligned`'s note: it keeps
    # the Minkowski voxelization from exploding when the depth median is small.
    # The upper bound has never had one. A too-coarse voxel costs quality, not
    # stability, so `null` means "no upper clamp" and is what a recipe should set
    # when it claims the count is governed by the footprint multiplier alone
    # (report 20.5, W1). 1.0 stays the default so sealed runs are unaffected.
    voxel_resolution_max: Optional[float] = 1.0
    # Arm CV (report 20.168.4).  The multiplier above sets one edge for the whole
    # sample; these two make it a function of what the voxel actually holds.  A
    # voxel whose points come from fewer than `covisibility_min_support` distinct
    # context views is not fusing anything, so it is split
    # `covisibility_subdivision_factor` times per axis; the rest keep the coarse
    # edge.  1 is off and is what every sealed arm runs.
    covisibility_subdivision_factor: int = 1
    covisibility_min_support: int = 2
    # Arm HGL (report 20.309).  One binary family of edges instead of one edge:
    # `voxel_levels` counts the levels at or above the base edge that the depth
    # footprint may coarsen a point onto, `voxel_level_consensus` makes that
    # choice a property of the coarse cell rather than of the viewing ray, and
    # `voxel_level_refine_min_support` drops a voxel one level below the base
    # edge when it holds fewer than that many distinct context views, i.e. when
    # its size is not buying a fusion.  1 / "off" / 0 is off and is what every
    # sealed arm runs.  Mutually exclusive with the two keys above: both decide a
    # per-voxel edge and they disagree about the coordinate convention.
    voxel_levels: int = 1
    voxel_level_consensus: Literal["off", "min", "median", "octree_bottom_up"] = "off"
    voxel_level_refine_min_support: int = 0
    surface_merge_append_statistics: bool = False
    surface_anchor_position_mode: Literal["mean", "confidence_medoid"] = "mean"
    surface_merge_min_view_confidence: float = 0.05
    surface_merge_view_confidence_floor: float = 0.1
    surface_merge_view_confidence_power: float = 0.5
    surface_merge_target_voxel_to_pixel_ratio: Optional[float] = None
    surface_merge_min_voxel_to_pixel_ratio: Optional[float] = None
    surface_merge_requantize_max_resolution: float = 0.4
    surface_merge_requantize_max_scale: float = 2.0
    surface_merge_requantize_max_steps: int = 4
    surface_merge_requantize_margin: float = 1.05
    surface_merge_requantize_geometry_ceiling: bool = False
    surface_merge_refine_min_resolution: float = 0.001
    surface_merge_refine_max_scale: float = 16.0
    surface_merge_refine_max_steps: int = 6
    surface_merge_refine_margin: float = 0.95
    surface_merge_strict_health: bool = False
    direct_feature_group_norm_groups: int = 0
    gaussian_head_stable_initialization: bool = False
    gaussian_head_initial_opacity: float = 0.02
    gaussian_head_initial_scale: float = 0.25
    sparse_norm_track_running_stats: bool = True
    sparse_regressor_type: Literal[
        "unet",
        "residual_pyramid",
        "metric_convnext",
        "metric_unet",
        "lattice_unet",
        "sparse_transformer",
    ] = "unet"
    sparse_unet_base_channels: int = 64
    sparse_unet_num_blocks: int = 3
    # Arm TR (report 20.281).  Read only by `sparse_transformer`, the one trunk
    # in this encoder that contains no convolution.  `sparse_unet_num_blocks`
    # counts its attention blocks, so depth means here what it means for every
    # other trunk and the two are comparable block for block; the keys below are
    # the ones a windowed attention needs and a convolution does not.
    sparse_transformer_num_heads: int = 4
    sparse_transformer_window_size: int = 1024
    sparse_transformer_mlp_ratio: int = 4
    sparse_transformer_checkpoint_blocks: bool = False
    # Recompute the sparse trunk's interior in backward instead of holding it.
    # `sparse_transformer_checkpoint_blocks` above only reaches the transformer
    # trunk, so it is inert for the delivery arm, which runs `unet`; this key
    # applies to whichever trunk `sparse_regressor_type` selected.  At 32 context
    # views the trunk's input alone is 1.5 GiB and its encoder/decoder levels and
    # skips are several times that, all of it alive at the residual add that
    # follows the call.  Off by default: every sealed number was measured without
    # it, and it costs one extra trunk forward per step.
    #
    # The `unet` trunk segments itself per block, so its recompute rebuilds one
    # level at a time; other trunks get a single whole-trunk segment, which frees
    # the same memory in forward but rebuilds everything at once in backward.
    sparse_trunk_checkpoint: bool = False
    # Recompute the sparse Gaussian head in backward instead of keeping its
    # interior alive.  `voxel_head_checkpoint_chunk` does not reach this arm: it
    # wraps `_per_voxel_chunked`, which is only called on the representative
    # branch, while the sparse branch runs `SparseGaussianHead` -- two stride-1
    # convolutions around a GELU -- and keeps both of its full-voxel-count
    # intermediates.  Row slicing cannot be reused here because a convolution
    # mixes rows, so the head gets one whole-module segment.
    #
    # Off by default, and inert outside training, so every sealed number keeps
    # the path it was measured on.
    sparse_head_checkpoint: bool = False
    # Ask MinkowskiEngine for the memory-efficient kernel-map strategy instead of
    # the speed-first default.  This is the only lever that reaches the memory
    # MinkowskiEngine allocates on its own C++ side; PyTorch's caching allocator
    # never sees those buffers, which is why at 32 context views the Gaussian
    # head's first convolution raises `std::bad_alloc` while PyTorch is still
    # holding cached blocks it would happily have lent out.  Set on the sparse
    # tensor built by the projection, and inherited from there by the trunk, the
    # skips and the head.
    #
    # Off by default: the sealed numbers were all measured under `DEFAULT`, and
    # the two strategies need not sum a convolution in the same order.  Costs
    # speed, which is the trade the ctx32 probe is buying.
    sparse_minkowski_memory_efficient: bool = False
    # Arm AV-B (report 20.222).  The dilation schedule is written in units of
    # the *coarse* voxel edge e0 and multiplied by `sparse_metric_lattice_factor`
    # to reach the lattice the sparse tensor actually lives on, so a run that
    # refines the shared lattice keeps the world-space receptive field it had
    # before.  `sparse_metric_dilations` is inert unless the type is
    # `metric_convnext`; `sparse_metric_lattice_factor` is read by
    # `metric_convnext`, `metric_unet` and `lattice_unet`, each of which spends
    # it differently, and is 1 on every uniform-lattice arm.
    # `list`, not `tuple`: Hydra hands dacite a plain list and the typed loader
    # runs with `check_types=True`, so a tuple annotation rejects *every*
    # composed config in the repository, not just an AV arm's.  The consumer
    # below converts to a tuple once, where the value is actually used.
    sparse_metric_dilations: list[int] = field(
        default_factory=lambda: [1, 2, 4, 8, 8, 4, 2, 1]
    )
    sparse_metric_lattice_factor: int = 1
    sparse_metric_mlp_ratio: int = 4
    surface_color_aggregation_mode: Literal["mean", "anchor", "surface"] = "mean"
    surface_representation_mode: Literal["aggregate", "multi_representative"] = "aggregate"
    surface_representative_color_weight: float = 1.0
    surface_representatives_view_diverse: bool = False
    surface_representatives_append_to_sparse_features: bool = False
    representative_feature_aggregation_mode: Literal[
        "point", "local_pool"
    ] = "point"
    representative_local_geometry_conditioning: bool = False
    direct_append_rgb_features: bool = False
    surface_slot_conditioner: bool = False
    surface_slot_conditioner_projection_channels: int = 8
    surface_slot_conditioner_hidden_channels: int = 32
    surface_slot_conditioner_residual_layer: bool = False
    surface_slot_conditioner_include_rgb: bool = False
    surface_gaussian_head_mode: Literal[
        "shared_voxel",
        "representative_full",
        "representative_geometry_residual",
        "representative_geometry_sh_residual",
    ] = "shared_voxel"
    representative_gaussian_head_hidden_channels: int = 128
    representative_gaussian_head_omega_channels: int = 96
    representative_gaussian_head_metadata_channels: int = 32
    representative_geometry_residual_hidden_channels: int = 128
    representative_geometry_residual_omega_channels: int = 64
    representative_geometry_residual_rgb_channels: int = 16
    representative_geometry_residual_xyz_channels: int = 16
    representative_geometry_residual_confidence_channels: int = 8
    representative_geometry_residual_base_channels: int = 32
    representative_sh_residual_hidden_channels: int = 128
    representative_sh_residual_omega_channels: int = 64
    representative_sh_residual_rgb_channels: int = 16
    representative_sh_residual_xyz_channels: int = 8
    representative_sh_residual_confidence_channels: int = 8
    representative_sh_residual_ray_channels: int = 16
    representative_sh_residual_support_channels: int = 16
    representative_sh_residual_base_channels: int = 32
    # Pixel-aligned control: one Gaussian per context pixel, no surface-voxel
    # merge. Everything else (frozen Omega frontend, projection features,
    # GaussianAdapter_depth parameterization, losses) is held fixed so the arm
    # isolates the representation.
    pixel_aligned_head: bool = False
    pixel_aligned_head_hidden_channels: int = 128
    pixel_aligned_head_layers: int = 2
    # Footprint in pixel widths. 1.0 means each Gaussian's offset bound (and, in
    # voxel_relative mode, its scale bound) is the world extent of exactly one
    # pixel at that pixel's depth -- the pixel-aligned analogue of a voxel edge.
    pixel_aligned_footprint_multiplier: float = 1.0
    # Report section 17.8.22, lever A. How much further than the tangential
    # bound a Gaussian may travel *along its own view ray*. 1.0 is the isotropic
    # cube every arm up to and including arm 4 used, and it skips the anisotropy
    # code entirely, so those arms decode bit-identically. Values above 1.0 give
    # the shell thickness -- the reachable set gains room behind the surface the
    # Omega depth unprojects to -- without adding one primitive or one trainable
    # parameter, which is what makes it a test of 17.8.21's "placement, not
    # budget" rather than a capacity change.
    pixel_aligned_depth_extent_multiplier: float = 1.0

    # MoGe-3 style projection-aligned voxel shell (arXiv:2607.17967 Sec. 3.2.1).
    # Refines the dense projection features and the frozen Omega depth on a
    # per-view sparse shell before the pixel-aligned head decodes them, so the
    # arm keeps the control's exact Gaussian budget (V*H*W, linear in V) while
    # recovering the 3D-local aggregation the surface-voxel merge was providing.
    # Requires `pixel_aligned_head`: the shell is a refinement of that decode,
    # not an alternative to it.
    moge3_shell: bool = False
    moge3_shell_log_depth_resolution: float = 200.0
    moge3_shell_base_channels: int = 64
    # A list rather than a tuple because dacite builds this straight from the
    # YAML sequence; the encoder converts it at construction.
    moge3_shell_dilations: list[int] = field(
        default_factory=lambda: [1, 2, 4, 2, 1]
    )
    moge3_shell_max_log_depth_step: float = 0.25
    moge3_shell_refine_depth: bool = True


VALID_VGGT_GEOMETRY_MODES = (
    "dataset_camera_scaled_depth",
    "predicted_camera_sim3",
    "predicted_camera_native",
)


def resolve_vggt_geometry_mode(
    orig_geo_mode: Optional[str],
    *,
    training: bool,
    pose_free_prob: float = 0.0,
    pose_free: Optional[bool] = None,
    geometry_mode: Optional[str] = None,
    rand_sample: Optional[float] = None,
) -> tuple[Optional[str], bool]:
    """Resolve effective VGGT geometry mode and pose-free flag for a forward pass.

    Decouples eval/inference pose-free activation from ``self.training``:
    - Explicit ``geometry_mode`` always takes precedence.
    - Explicit ``pose_free=True`` activates ``predicted_camera_sim3`` (or preserves an
      already-active pose-free mode such as ``predicted_camera_native``).
    - Explicit ``pose_free=False`` forces ``dataset_camera_scaled_depth`` (posed).
    - When neither override is passed:
      * If ``orig_geo_mode`` is already a pose-free mode, keep it active in both
        training and eval.
      * During training, ``pose_free_prob`` stochastically activates
        ``predicted_camera_sim3``.
      * During eval, ``pose_free_prob >= 1.0`` deterministically activates
        ``predicted_camera_sim3`` while fractional training values (e.g. ``0.55``)
        remain posed.
    """
    if geometry_mode is not None:
        if geometry_mode not in VALID_VGGT_GEOMETRY_MODES:
            raise ValueError(
                f"Unsupported geometry_mode={geometry_mode!r}; expected one of "
                f"{VALID_VGGT_GEOMETRY_MODES}"
            )
        return (
            geometry_mode,
            geometry_mode in ("predicted_camera_sim3", "predicted_camera_native"),
        )

    if pose_free is True:
        if orig_geo_mode in ("predicted_camera_sim3", "predicted_camera_native"):
            return orig_geo_mode, True
        return "predicted_camera_sim3", True

    if pose_free is False:
        return (
            "dataset_camera_scaled_depth" if orig_geo_mode is not None else None,
            False,
        )

    if orig_geo_mode in ("predicted_camera_sim3", "predicted_camera_native"):
        return orig_geo_mode, True

    if orig_geo_mode == "dataset_camera_scaled_depth":
        if training and pose_free_prob > 0.0:
            u = 0.0 if pose_free_prob >= 1.0 else (0.0 if rand_sample is None else float(rand_sample))
            if u < pose_free_prob:
                return "predicted_camera_sim3", True
        elif not training and pose_free_prob >= 1.0:
            return "predicted_camera_sim3", True

    return orig_geo_mode, False


class EncoderVolSplat(Encoder[EncoderVolSplatCfg]):
    """VolSplat encoder using VGGT-Omega depth and multi-view features."""

    def __init__(self, cfg: EncoderVolSplatCfg) -> None:
        super().__init__(cfg)

        # Screen T1 only (report section 20.77.5).  False means the statistics
        # block runs exactly as it did before this attribute existed: no sort,
        # no extra log key, no change to any trained arm.  Diagnostics turn it
        # on for a forward they do not train through; it is deliberately not a
        # config field, because a recipe that can silently carry it would make
        # two arms whose configs differ but whose weights cannot.
        self.collect_offset_distribution_stats = False
        self._offset_distribution_values: Optional[torch.Tensor] = None

        # Arm Z's screen only (report section 20.131.4), same reasoning as the
        # attribute above and deliberately not a config field either.  On, the
        # projection returns two extra per-voxel columns and this keeps the
        # batched copy for the caller; off, `return_voxel_evidence` is False and
        # not one line of that code runs.  Nothing here is read by the model.
        self.collect_voxel_evidence = False
        self._voxel_evidence: Optional[torch.Tensor] = None
        self._voxel_evidence_mask: Optional[torch.Tensor] = None
        self._voxel_evidence_point_count: Optional[torch.Tensor] = None
        self._voxel_evidence_gaussian_index: Optional[torch.Tensor] = None

        depth_backbone = getattr(cfg, "depth_backbone", "vggt_omega")
        geometry_mode = getattr(
            cfg,
            "vggt_geometry_mode",
            "dataset_camera_scaled_depth",
        )
        if depth_backbone == "vggt_omega":
            print("[EncoderVolSplat] Using VGGT-Omega visual backbone")
            self.depth_predictor = MultiViewDepthVGGTOmega(
                align_metric_scale=cfg.vggt_align_metric_scale,
                scale_epsilon=cfg.vggt_scale_epsilon,
                activation_checkpointing=cfg.vggt_activation_checkpointing,
                max_depth_bound_fraction=cfg.vggt_max_depth_bound_fraction,
                lora_enabled=bool(getattr(cfg, 'vggt_lora_enabled', False)),
                lora_r=int(getattr(cfg, 'vggt_lora_r', 32)),
                lora_alpha=float(getattr(cfg, 'vggt_lora_alpha', 32.0)),
                lora_patch_embed_start=int(getattr(cfg, 'vggt_lora_patch_embed_start', 12)),
                dense_head_chunk_size=int(getattr(cfg, 'vggt_dense_head_chunk_size', 4)),
                geometry_mode=geometry_mode,
                spatial_feature_dtype=getattr(
                    cfg, "frontend_spatial_feature_dtype", "fp32"
                ),
                max_long_side=getattr(cfg, "vggt_max_long_side", None),
                dense_head_bf16=bool(getattr(cfg, "vggt_dense_head_bf16", False)),
                spatial_feature_skip_upsample=bool(
                    getattr(cfg, "spatial_feature_skip_upsample", False)
                ),
                epipolar_metric_scale_refine=bool(
                    getattr(cfg, "epipolar_metric_scale_refine", False)
                ),
                sim3_robust_irls=bool(getattr(cfg, "sim3_robust_irls", False)),
                unfreeze_camera_head=bool(getattr(cfg, "unfreeze_camera_head", False)),
                cam_loss_weight=float(getattr(cfg, "cam_loss_weight", 0.25)),
                cam_prox_weight=float(getattr(cfg, "cam_prox_weight", 0.1)),
            )
        elif depth_backbone == "da3_giant":
            from src.model.encoder.unimatch.mv_da3_giant import MultiViewDepthDA3Giant

            print("[EncoderVolSplat] Using DA3-GIANT visual backbone")
            self.depth_predictor = MultiViewDepthDA3Giant(
                align_metric_scale=cfg.vggt_align_metric_scale,
                scale_epsilon=cfg.vggt_scale_epsilon,
                activation_checkpointing=cfg.vggt_activation_checkpointing,
                max_depth_bound_fraction=cfg.vggt_max_depth_bound_fraction,
                geometry_mode=geometry_mode,
                process_res=getattr(cfg, "da3_process_res", 504),
                camera_conditioning=getattr(cfg, "da3_camera_conditioning", "sealed"),
                config_path=getattr(cfg, "da3_config_path", None),
                weights_path=getattr(cfg, "da3_weights_path", None),
            )
        else:
            raise ValueError(f"Unsupported depth_backbone: {depth_backbone!r}")

        if cfg.regressor_mode not in ("legacy_2d", "direct_3d"):
            raise ValueError(f"Unsupported regressor_mode: {cfg.regressor_mode}")
        if cfg.direct_feature_channels_per_scale <= 0:
            raise ValueError(
                "direct_feature_channels_per_scale must be positive, got "
                f"{cfg.direct_feature_channels_per_scale}"
            )
        direct_norm_groups = getattr(cfg, "direct_feature_group_norm_groups", 0)
        if direct_norm_groups < 0 or (
            direct_norm_groups > 0
            and cfg.direct_feature_channels_per_scale % direct_norm_groups
        ):
            raise ValueError(
                "direct_feature_group_norm_groups must be zero or divide "
                "direct_feature_channels_per_scale"
            )
        if cfg.voxel_resolution_mode not in ("fixed", "pixel_footprint"):
            raise ValueError(
                f"Unsupported voxel_resolution_mode: {cfg.voxel_resolution_mode}"
            )
        if cfg.voxel_resolution <= 0:
            raise ValueError("voxel_resolution must be positive")
        if cfg.voxel_pixel_footprint_multiplier <= 0:
            raise ValueError("voxel_pixel_footprint_multiplier must be positive")
        if cfg.voxel_resolution_min <= 0:
            raise ValueError("Expected 0 < voxel_resolution_min")
        if (
            cfg.voxel_resolution_max is not None
            and not 0 < cfg.voxel_resolution_min <= cfg.voxel_resolution_max
        ):
            raise ValueError(
                "Expected 0 < voxel_resolution_min <= voxel_resolution_max"
            )
        subdivision_factor = getattr(cfg, "covisibility_subdivision_factor", 1)
        if (
            isinstance(subdivision_factor, bool)
            or not isinstance(subdivision_factor, int)
            or subdivision_factor < 1
        ):
            raise ValueError(
                "covisibility_subdivision_factor must be an integer >= 1"
            )
        minimum_support = getattr(cfg, "covisibility_min_support", 2)
        if (
            isinstance(minimum_support, bool)
            or not isinstance(minimum_support, int)
            or minimum_support < 2
        ):
            raise ValueError("covisibility_min_support must be an integer >= 2")
        if subdivision_factor > 1 and cfg.voxel_resolution_mode != "pixel_footprint":
            # The subdivision refines a footprint-derived edge.  Against a fixed
            # world edge it would just be a smaller fixed edge, which is a
            # different experiment and not the one 20.168.4 pre-registers.
            raise ValueError(
                "covisibility_subdivision_factor > 1 requires "
                "voxel_resolution_mode='pixel_footprint'"
            )
        levels = getattr(cfg, "voxel_levels", 1)
        if isinstance(levels, bool) or not isinstance(levels, int) or levels < 0:
            raise ValueError("voxel_levels must be 0 (auto unbounded octree) or an integer >= 1")
        consensus = getattr(cfg, "voxel_level_consensus", "off")
        if consensus not in ("off", "min", "median", "octree_bottom_up"):
            raise ValueError(
                "voxel_level_consensus must be 'off', 'min', 'median' or 'octree_bottom_up'"
            )
        level_support = getattr(cfg, "voxel_level_refine_min_support", 0)
        if (
            isinstance(level_support, bool)
            or not isinstance(level_support, int)
            or level_support == 1
            or level_support < 0
        ):
            raise ValueError(
                "voxel_level_refine_min_support must be 0 (off) or an integer >= 2"
            )
        hierarchical = (levels == 0) or (levels > 1) or (level_support > 0)
        if hierarchical and subdivision_factor > 1:
            raise ValueError(
                "voxel_levels/voxel_level_refine_min_support and "
                "covisibility_subdivision_factor are mutually exclusive"
            )
        if hierarchical and cfg.voxel_resolution_mode != "pixel_footprint":
            # The hierarchy is a family built around a footprint-derived edge and
            # its levels are read off the per-point footprint.  Against a fixed
            # world edge the levels would be measuring a constant, which is a
            # different experiment and not the one 20.309 pre-registers.
            raise ValueError(
                "hierarchical voxel levels require "
                "voxel_resolution_mode='pixel_footprint'"
            )
        if (levels == 0 or levels > 1) and consensus == "off":
            # 20.309.3 step 2 is not optional decoration.  Without it the level
            # is a property of the viewing ray, so one surface seen from two
            # distances is measured with two rulers and the coarsening half
            # fragments the very cells it is supposed to merge.
            raise ValueError(
                "voxel_levels > 1 requires voxel_level_consensus 'min' or 'median'"
            )
        if hierarchical and not getattr(cfg, "surface_merge_append_statistics", False):
            # The per-voxel edge leaves the projection through the statistics
            # dict, so without this key the hierarchy would build its partition
            # and then hand the Gaussian head the lattice *unit* as every
            # voxel's edge.  `project_features_to_me` already refuses that, but
            # it refuses at the first forward -- step 0, with eight cards
            # already taken.  Refusing at construction costs nothing and the
            # smoke catches it on CPU.
            raise ValueError(
                "hierarchical voxel levels require surface_merge_append_statistics"
            )
        if getattr(cfg, "pixel_aligned_footprint_multiplier", 1.0) <= 0:
            raise ValueError("pixel_aligned_footprint_multiplier must be positive")
        depth_extent = getattr(cfg, "pixel_aligned_depth_extent_multiplier", 1.0)
        if depth_extent <= 0:
            raise ValueError("pixel_aligned_depth_extent_multiplier must be positive")
        if depth_extent != 1.0 and not getattr(cfg, "pixel_aligned_head", False):
            # The anisotropy is applied on the pixel-aligned decode path only.
            # The merge path's anchors are voxel centres with no single view ray
            # attached, so silently ignoring the field there would let a config
            # claim a lever it never pulled.
            raise ValueError(
                "pixel_aligned_depth_extent_multiplier requires pixel_aligned_head"
            )
        if getattr(cfg, "moge3_shell", False) and not getattr(
            cfg, "pixel_aligned_head", False
        ):
            # Caught at construction rather than at the first forward, so eight
            # ranks do not load a frozen 1B frontend before finding out.
            raise ValueError("moge3_shell requires pixel_aligned_head")
        if cfg.surface_anchor_position_mode not in ("mean", "confidence_medoid"):
            raise ValueError(
                "surface_anchor_position_mode must be mean or confidence_medoid"
            )
        surface_color_aggregation_mode = getattr(
            cfg,
            "surface_color_aggregation_mode",
            "mean",
        )
        if surface_color_aggregation_mode not in ("mean", "anchor", "surface"):
            raise ValueError(
                "surface_color_aggregation_mode must be mean, anchor, or surface"
            )
        if (
            surface_color_aggregation_mode == "anchor"
            and cfg.surface_anchor_position_mode != "confidence_medoid"
        ):
            raise ValueError(
                "anchor surface colors require confidence_medoid anchors"
            )
        surface_representation_mode = getattr(
            cfg,
            "surface_representation_mode",
            "aggregate",
        )
        if surface_representation_mode not in ("aggregate", "multi_representative"):
            raise ValueError(
                "surface_representation_mode must be aggregate or multi_representative"
            )
        if surface_representation_mode == "multi_representative":
            if cfg.num_surfaces <= 1:
                raise ValueError("multi_representative mode requires num_surfaces > 1")
            if cfg.surface_anchor_position_mode != "confidence_medoid":
                raise ValueError(
                    "multi_representative mode requires confidence_medoid anchors"
                )
            if surface_color_aggregation_mode != "surface":
                raise ValueError(
                    "multi_representative mode requires surface color aggregation"
                )
        elif surface_color_aggregation_mode == "surface":
            raise ValueError(
                "surface color aggregation requires multi_representative mode"
            )
        representative_color_weight = getattr(
            cfg,
            "surface_representative_color_weight",
            1.0,
        )
        if representative_color_weight < 0:
            raise ValueError("surface_representative_color_weight must be non-negative")
        representative_view_diverse = getattr(
            cfg,
            "surface_representatives_view_diverse",
            False,
        )
        if not isinstance(representative_view_diverse, bool):
            raise ValueError("surface_representatives_view_diverse must be a boolean")
        if representative_view_diverse and surface_representation_mode != "multi_representative":
            raise ValueError(
                "view-diverse surface representatives require multi_representative mode"
            )
        if not isinstance(getattr(cfg, "direct_append_rgb_features", False), bool):
            raise ValueError("direct_append_rgb_features must be a boolean")
        init_sh_input_img = getattr(cfg, "init_sh_input_img", True)
        if not isinstance(init_sh_input_img, bool):
            raise ValueError("init_sh_input_img must be a boolean")
        if (
            surface_color_aggregation_mode in ("anchor", "surface")
            and not init_sh_input_img
        ):
            raise ValueError(
                f"{surface_color_aggregation_mode} surface colors require "
                "init_sh_input_img"
            )
        if not isinstance(
            getattr(
                cfg,
                "surface_representatives_append_to_sparse_features",
                False,
            ),
            bool,
        ):
            raise ValueError(
                "surface_representatives_append_to_sparse_features must be a boolean"
            )
        if (
            getattr(cfg, "surface_representatives_append_to_sparse_features", False)
            and not init_sh_input_img
        ):
            raise ValueError(
                "representative sparse RGB features require init_sh_input_img"
            )
        slot_conditioner_enabled = getattr(cfg, "surface_slot_conditioner", False)
        if not isinstance(slot_conditioner_enabled, bool):
            raise ValueError("surface_slot_conditioner must be a boolean")
        if slot_conditioner_enabled:
            if cfg.regressor_mode != "direct_3d":
                raise ValueError("surface_slot_conditioner requires direct_3d mode")
            if surface_representation_mode != "multi_representative":
                raise ValueError(
                    "surface_slot_conditioner requires multi_representative mode"
                )
            for name, default in (
                ("surface_slot_conditioner_projection_channels", 8),
                ("surface_slot_conditioner_hidden_channels", 32),
            ):
                value = getattr(cfg, name, default)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise ValueError(f"{name} must be a positive integer")
        surface_gaussian_head_mode = getattr(
            cfg,
            "surface_gaussian_head_mode",
            "shared_voxel",
        )
        if surface_gaussian_head_mode not in (
            "shared_voxel",
            "representative_full",
            "representative_geometry_residual",
            "representative_geometry_sh_residual",
        ):
            raise ValueError(
                "surface_gaussian_head_mode must be shared_voxel, "
                "representative_full, representative_geometry_residual, or "
                "representative_geometry_sh_residual"
            )
        representative_local_geometry_conditioning = getattr(
            cfg,
            "representative_local_geometry_conditioning",
            False,
        )
        if not isinstance(representative_local_geometry_conditioning, bool):
            raise ValueError(
                "representative_local_geometry_conditioning must be a boolean"
            )
        if representative_local_geometry_conditioning:
            if surface_representation_mode != "multi_representative":
                raise ValueError(
                    "local geometry conditioning requires multi_representative mode"
                )
            # Arm S5-a-I (report section 20.80.2) unpicks the head coupling: the
            # seven channels need *a* consumer, not specifically a
            # representative geometry head.  The slot conditioner is the other
            # consumer, and it is the one that leaves
            # `surface_gaussian_head_mode` at `shared_voxel` -- which is what
            # makes S5-a-I a one-variable change against L3-A.
            if (
                surface_gaussian_head_mode
                not in (
                    "representative_geometry_residual",
                    "representative_geometry_sh_residual",
                )
                and not slot_conditioner_enabled
            ):
                raise ValueError(
                    "local geometry conditioning requires a representative geometry "
                    "residual head or the surface slot conditioner"
                )
        representative_feature_aggregation_mode = getattr(
            cfg,
            "representative_feature_aggregation_mode",
            "point",
        )
        if representative_feature_aggregation_mode not in (
            "point",
            "local_pool",
        ):
            raise ValueError(
                "representative_feature_aggregation_mode must be point or "
                "local_pool"
            )
        representative_regression_head = surface_gaussian_head_mode in (
            "representative_full",
            "representative_geometry_residual",
            "representative_geometry_sh_residual",
        )
        if representative_feature_aggregation_mode == "local_pool":
            if surface_representation_mode != "multi_representative":
                raise ValueError(
                    "local_pool feature aggregation requires "
                    "multi_representative mode"
                )
            if not representative_regression_head:
                raise ValueError(
                    "local_pool feature aggregation requires a "
                    "representative regression head"
                )
        if surface_gaussian_head_mode == "representative_full":
            if cfg.regressor_mode != "direct_3d":
                raise ValueError("representative_full head requires direct_3d mode")
            if surface_representation_mode != "multi_representative":
                raise ValueError(
                    "representative_full head requires multi_representative mode"
                )
            if not init_sh_input_img:
                raise ValueError("representative_full head requires init_sh_input_img")
            if getattr(
                cfg,
                "surface_representatives_append_to_sparse_features",
                False,
            ):
                raise ValueError(
                    "representative_full head requires permutation-invariant voxel "
                    "features; disable surface_representatives_append_to_sparse_features"
                )
            if slot_conditioner_enabled:
                raise ValueError(
                    "representative_full head replaces surface_slot_conditioner"
                )
            representative_head_channels = {
                "representative_gaussian_head_hidden_channels": getattr(
                    cfg,
                    "representative_gaussian_head_hidden_channels",
                    128,
                ),
                "representative_gaussian_head_omega_channels": getattr(
                    cfg,
                    "representative_gaussian_head_omega_channels",
                    96,
                ),
                "representative_gaussian_head_metadata_channels": getattr(
                    cfg,
                    "representative_gaussian_head_metadata_channels",
                    32,
                ),
            }
            for name, value in representative_head_channels.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise ValueError(f"{name} must be a positive integer")
            if (
                representative_head_channels[
                    "representative_gaussian_head_omega_channels"
                ]
                + representative_head_channels[
                    "representative_gaussian_head_metadata_channels"
                ]
                != representative_head_channels[
                    "representative_gaussian_head_hidden_channels"
                ]
            ):
                raise ValueError(
                    "representative Gaussian Omega and metadata widths must sum "
                    "to the hidden width"
                )
        elif surface_gaussian_head_mode in (
            "representative_geometry_residual",
            "representative_geometry_sh_residual",
        ):
            if cfg.regressor_mode != "direct_3d":
                raise ValueError(
                    "representative_geometry_residual head requires direct_3d mode"
                )
            if surface_representation_mode != "multi_representative":
                raise ValueError(
                    "representative_geometry_residual head requires "
                    "multi_representative mode"
                )
            if not init_sh_input_img:
                raise ValueError(
                    "representative_geometry_residual head requires init_sh_input_img"
                )
            if slot_conditioner_enabled:
                raise ValueError(
                    "representative_geometry_residual head replaces "
                    "surface_slot_conditioner"
                )
            for name, default in (
                ("representative_geometry_residual_hidden_channels", 128),
                ("representative_geometry_residual_omega_channels", 64),
                ("representative_geometry_residual_rgb_channels", 16),
                ("representative_geometry_residual_xyz_channels", 16),
                ("representative_geometry_residual_confidence_channels", 8),
                ("representative_geometry_residual_base_channels", 32),
            ):
                value = getattr(cfg, name, default)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise ValueError(f"{name} must be a positive integer")
            if surface_gaussian_head_mode == "representative_geometry_sh_residual":
                for name, default in (
                    ("representative_sh_residual_hidden_channels", 128),
                    ("representative_sh_residual_omega_channels", 64),
                    ("representative_sh_residual_rgb_channels", 16),
                    ("representative_sh_residual_xyz_channels", 8),
                    ("representative_sh_residual_confidence_channels", 8),
                    ("representative_sh_residual_ray_channels", 16),
                    ("representative_sh_residual_support_channels", 16),
                    ("representative_sh_residual_base_channels", 32),
                ):
                    value = getattr(cfg, name, default)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value <= 0
                    ):
                        raise ValueError(f"{name} must be a positive integer")
        if not 0 <= cfg.surface_merge_min_view_confidence <= 1:
            raise ValueError("surface_merge_min_view_confidence must be in [0, 1]")
        if not 0 < cfg.surface_merge_view_confidence_floor <= 1:
            raise ValueError(
                "surface_merge_view_confidence_floor must be in (0, 1]"
            )
        if cfg.surface_merge_view_confidence_power <= 0:
            raise ValueError(
                "surface_merge_view_confidence_power must be positive"
            )
        target_ratio = cfg.surface_merge_target_voxel_to_pixel_ratio
        if target_ratio is not None and not 0 < target_ratio <= 1:
            raise ValueError(
                "surface_merge_target_voxel_to_pixel_ratio must be null or in (0, 1]"
            )
        minimum_ratio = getattr(
            cfg,
            "surface_merge_min_voxel_to_pixel_ratio",
            None,
        )
        if minimum_ratio is not None and not 0 < minimum_ratio <= 1:
            raise ValueError(
                "surface_merge_min_voxel_to_pixel_ratio must be null or in (0, 1]"
            )
        if (
            minimum_ratio is not None
            and target_ratio is not None
            and minimum_ratio > target_ratio
        ):
            raise ValueError("surface merge minimum ratio must not exceed target ratio")
        if cfg.surface_merge_requantize_max_resolution <= 0:
            raise ValueError(
                "surface_merge_requantize_max_resolution must be positive"
            )
        if cfg.surface_merge_requantize_max_scale < 1:
            raise ValueError(
                "surface_merge_requantize_max_scale must be at least 1"
            )
        if (
            isinstance(cfg.surface_merge_requantize_max_steps, bool)
            or not isinstance(cfg.surface_merge_requantize_max_steps, int)
            or cfg.surface_merge_requantize_max_steps < 0
        ):
            raise ValueError(
                "surface_merge_requantize_max_steps must be a non-negative integer"
            )
        if cfg.surface_merge_requantize_margin < 1:
            raise ValueError("surface_merge_requantize_margin must be at least 1")
        if not isinstance(cfg.surface_merge_requantize_geometry_ceiling, bool):
            raise ValueError(
                "surface_merge_requantize_geometry_ceiling must be a boolean"
            )
        if getattr(cfg, "surface_merge_refine_min_resolution", 0.001) <= 0:
            raise ValueError("surface_merge_refine_min_resolution must be positive")
        if getattr(cfg, "surface_merge_refine_max_scale", 16.0) < 1:
            raise ValueError("surface_merge_refine_max_scale must be at least 1")
        refine_steps = getattr(cfg, "surface_merge_refine_max_steps", 6)
        if (
            isinstance(refine_steps, bool)
            or not isinstance(refine_steps, int)
            or refine_steps < 0
        ):
            raise ValueError(
                "surface_merge_refine_max_steps must be a non-negative integer"
            )
        refine_margin = getattr(cfg, "surface_merge_refine_margin", 0.95)
        if not 0 < refine_margin < 1:
            raise ValueError(
                "surface_merge_refine_margin must lie strictly between zero and one"
            )
        if not isinstance(cfg.surface_merge_strict_health, bool):
            raise ValueError("surface_merge_strict_health must be a boolean")
        if not isinstance(
            getattr(cfg, "sparse_norm_track_running_stats", True), bool
        ):
            raise ValueError("sparse_norm_track_running_stats must be a boolean")
        voxel_head_checkpoint_chunk = getattr(cfg, "voxel_head_checkpoint_chunk", 0)
        if (
            isinstance(voxel_head_checkpoint_chunk, bool)
            or not isinstance(voxel_head_checkpoint_chunk, int)
            or voxel_head_checkpoint_chunk < 0
        ):
            raise ValueError(
                "voxel_head_checkpoint_chunk must be a non-negative integer; 0 "
                "leaves the per-voxel heads called exactly as before"
            )
        sparse_unet_base_channels = getattr(cfg, "sparse_unet_base_channels", 64)
        sparse_unet_num_blocks = getattr(cfg, "sparse_unet_num_blocks", 3)
        sparse_regressor_type = getattr(cfg, "sparse_regressor_type", "unet")
        if sparse_regressor_type not in (
            "unet",
            "residual_pyramid",
            "metric_convnext",
            "metric_unet",
            "lattice_unet",
            "sparse_transformer",
        ):
            raise ValueError(
                "sparse_regressor_type must be 'unet', 'residual_pyramid', "
                "'metric_convnext', 'metric_unet', 'lattice_unet' or "
                "'sparse_transformer'"
            )
        sparse_transformer_num_heads = getattr(cfg, "sparse_transformer_num_heads", 4)
        sparse_transformer_window_size = getattr(
            cfg, "sparse_transformer_window_size", 1024
        )
        sparse_transformer_checkpoint_blocks = getattr(
            cfg, "sparse_transformer_checkpoint_blocks", False
        )
        sparse_transformer_mlp_ratio = getattr(cfg, "sparse_transformer_mlp_ratio", 4)
        for name, value in (
            ("sparse_transformer_num_heads", sparse_transformer_num_heads),
            ("sparse_transformer_window_size", sparse_transformer_window_size),
            ("sparse_transformer_mlp_ratio", sparse_transformer_mlp_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(sparse_transformer_checkpoint_blocks, bool):
            raise ValueError("sparse_transformer_checkpoint_blocks must be a boolean")
        sparse_metric_dilations = tuple(
            int(value)
            for value in getattr(
                cfg, "sparse_metric_dilations", (1, 2, 4, 8, 8, 4, 2, 1)
            )
        )
        sparse_metric_lattice_factor = getattr(
            cfg, "sparse_metric_lattice_factor", 1
        )
        sparse_metric_mlp_ratio = getattr(cfg, "sparse_metric_mlp_ratio", 4)
        for name, value in (
            ("sparse_metric_lattice_factor", sparse_metric_lattice_factor),
            ("sparse_metric_mlp_ratio", sparse_metric_mlp_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(sparse_unet_base_channels, bool)
            or not isinstance(sparse_unet_base_channels, int)
            or sparse_unet_base_channels <= 0
        ):
            raise ValueError("sparse_unet_base_channels must be a positive integer")
        if (
            isinstance(sparse_unet_num_blocks, bool)
            or not isinstance(sparse_unet_num_blocks, int)
            or sparse_unet_num_blocks <= 0
        ):
            raise ValueError("sparse_unet_num_blocks must be a positive integer")
        if cfg.surface_merge_strict_health and target_ratio is None:
            raise ValueError(
                "surface_merge_strict_health requires "
                "surface_merge_target_voxel_to_pixel_ratio"
            )

        # 如果只训练深度，不需要创建 Gaussian 相关模块
        if not cfg.train_depth_only:
            # gaussians adapter
            self.gaussian_adapter = GaussianAdapter_depth(cfg.gaussian_adapter)
            parameters_per_surface = self.gaussian_adapter.d_in + 3 + 1
            num_gaussian_parameters = cfg.num_surfaces * parameters_per_surface

            if cfg.regressor_mode == "direct_3d":
                self.direct_feature_projs = nn.ModuleList(
                    [
                        DirectFeatureProjection(
                            cfg.vggt_feature_dim,
                            cfg.direct_feature_channels_per_scale,
                            direct_norm_groups,
                        )
                        for _ in range(4)
                    ]
                )
                omega_projection_channels = (
                    4 * cfg.direct_feature_channels_per_scale
                )
                if getattr(cfg, 'appearance_cnn_stem', False):
                    stem_ver = getattr(cfg, 'appearance_cnn_stem_version', 'v1')
                    if stem_ver == 'v2_fast':
                        self.appearance_cnn_stem = FastAppearanceFPNStem(
                            in_channels=3,
                            base_channels=int(getattr(cfg, 'appearance_cnn_channels', 24)),
                            out_channels=omega_projection_channels,
                            enable_depth_refine=bool(getattr(cfg, 'appearance_depth_refine', False)),
                        )
                    else:
                        self.appearance_cnn_stem = AppearanceCNNStem(
                            in_channels=3,
                            hidden_channels=int(getattr(cfg, 'appearance_cnn_channels', 48)),
                            out_channels=omega_projection_channels,
                        )
                else:
                    self.appearance_cnn_stem = None
                sparse_in_channels = omega_projection_channels
                if getattr(cfg, "direct_append_rgb_features", False):
                    sparse_in_channels += 3
                # ``sparse_in_channels`` picks up voxel-only extras below; the
                # pixel-aligned control reads the dense features instead.
                dense_feature_channels = sparse_in_channels
            else:
                dpt_config = {
                    "in_channels": cfg.vggt_project_dim,
                    "features": 96,
                    "out_channels": [96, 192, 384, 768],
                }
                self.vggt_feature_projs = nn.ModuleList(
                    [
                        nn.Conv2d(
                            cfg.vggt_feature_dim,
                            cfg.vggt_project_dim,
                            kernel_size=1,
                            bias=False,
                        )
                        for _ in range(4)
                    ]
                )
                self.feature_upsampler = DPTHead(
                    **dpt_config,
                    downsample_factor=cfg.upsample_factor,
                    return_feature=True,
                    num_scales=cfg.num_scales,
                    concat_cnn_features=False,
                    concat_mv_features=False,
                    concat_features=False,
                )
                feature_upsampler_channels = dpt_config["features"]
                first_concat_channels = 3 + 1 + feature_upsampler_channels
                channels = cfg.gaussian_regressor_channels
                self.gaussian_regressor = nn.Sequential(
                    nn.Conv2d(first_concat_channels, channels, 3, 1, 1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, 1, 1),
                )
                sparse_in_channels = channels
                dense_feature_channels = sparse_in_channels

            if cfg.surface_merge_append_statistics:
                # XYZ spread, log pixel count, unique-view support, confidence,
                # and the actual world-space voxel resolution after requantization.
                sparse_in_channels += 7
            if getattr(
                cfg,
                "surface_representatives_append_to_sparse_features",
                False,
            ):
                if surface_representation_mode != "multi_representative":
                    raise ValueError(
                        "representative sparse features require multi_representative mode"
                    )
                sparse_in_channels += cfg.num_surfaces * 3

            # Keep the historical attribute name for checkpoint and metric
            # compatibility while allowing a matched sparse-regressor switch.
            sparse_norm_track_running_stats = getattr(
                cfg,
                "sparse_norm_track_running_stats",
                True,
            )
            if sparse_regressor_type == "unet":
                self.spare_unet = SparseUNetWithAttention(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    num_blocks=sparse_unet_num_blocks,
                    base_channels=sparse_unet_base_channels,
                    use_attention=False,
                    norm_track_running_stats=sparse_norm_track_running_stats,
                    checkpoint_blocks=bool(
                        getattr(cfg, "sparse_trunk_checkpoint", False)
                    ),
                    signed_residual=bool(
                        getattr(cfg, "sparse_residual_signed", False)
                    ),
                )
            elif sparse_regressor_type == "metric_convnext":
                # AV-B.  `sparse_norm_track_running_stats` is not threaded in on
                # purpose: this trunk normalises per voxel over the channel
                # axis and carries no running statistics, so there is nothing
                # for that key to switch and accepting it would imply there was.
                self.spare_unet = SparseMetricConvNeXt(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    base_channels=sparse_unet_base_channels,
                    metric_dilations=sparse_metric_dilations,
                    lattice_factor=sparse_metric_lattice_factor,
                    mlp_ratio=sparse_metric_mlp_ratio,
                )
            elif sparse_regressor_type == "metric_unet":
                # AV-B2 (report 20.222.6).  The resolution skeleton is the
                # UNet's, so `sparse_unet_num_blocks` means here what it means
                # there and the two trunks are comparable level by level.
                # `sparse_metric_dilations` is deliberately not passed: this
                # trunk buys its reach with strides, and a dilation schedule
                # would be a second, silently redundant way of asking for the
                # same span.  `sparse_norm_track_running_stats` is left out for
                # the reason the branch above gives.
                self.spare_unet = SparseMetricUNet(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    num_blocks=sparse_unet_num_blocks,
                    base_channels=sparse_unet_base_channels,
                    lattice_factor=sparse_metric_lattice_factor,
                    mlp_ratio=sparse_metric_mlp_ratio,
                )
            elif sparse_regressor_type == "sparse_transformer":
                # Arm TR (report 20.281).  The only trunk here with no
                # convolution in it.  `sparse_metric_*` are not passed: they set
                # a reach in lattice cells, and this trunk's reach is a count of
                # voxels along a space-filling curve, so accepting them would
                # imply a knob that does nothing.  `sparse_norm_track_running_
                # stats` is left out for the reason `metric_convnext` gives --
                # every normalisation here is over the channel axis of a single
                # voxel and carries no running statistic to switch.
                self.spare_unet = SparseSerializedTransformer(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    base_channels=sparse_unet_base_channels,
                    num_blocks=sparse_unet_num_blocks,
                    num_heads=sparse_transformer_num_heads,
                    window_size=sparse_transformer_window_size,
                    mlp_ratio=sparse_transformer_mlp_ratio,
                    checkpoint_blocks=sparse_transformer_checkpoint_blocks,
                )
            elif sparse_regressor_type == "lattice_unet":
                # AV-B0 (report 20.222.8).  The incumbent trunk, unchanged, with
                # `log2(lattice_factor)` stride-2 levels wrapped around it, so
                # every one of its levels spans the same world distance on a
                # refined lattice that it spanned on the coarse one.  At
                # `lattice_factor == 1` this branch builds a module that carries
                # exactly the incumbent's parameters and returns the incumbent's
                # output, which is what makes an AV-B0-minus-L3-A reading one
                # variable (tests/test_lattice_aware_unet.py, R-b0-1).
                # `sparse_metric_dilations` and `sparse_metric_mlp_ratio` belong
                # to the two metric trunks and are not passed here; this trunk
                # has neither a dilation schedule nor an inverted bottleneck.
                self.spare_unet = SparseLatticeAwareUNet(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    num_blocks=sparse_unet_num_blocks,
                    base_channels=sparse_unet_base_channels,
                    use_attention=False,
                    norm_track_running_stats=sparse_norm_track_running_stats,
                    lattice_factor=sparse_metric_lattice_factor,
                )
            else:
                self.spare_unet = SparseResidualPyramid(
                    in_channels=sparse_in_channels,
                    out_channels=sparse_in_channels,
                    base_channels=sparse_unet_base_channels,
                    norm_track_running_stats=sparse_norm_track_running_stats,
                )

            # Create Gaussian head
            stable_head = getattr(cfg, "gaussian_head_stable_initialization", False)
            initial_opacity = getattr(cfg, "gaussian_head_initial_opacity", 0.02)
            if not 0 < initial_opacity < 1:
                raise ValueError(
                    "gaussian_head_initial_opacity must lie strictly between 0 and 1"
                )
            initial_scale = getattr(cfg, "gaussian_head_initial_scale", 0.25)
            if surface_gaussian_head_mode == "representative_full":
                initial_scale_raw = self.gaussian_adapter.raw_scale_from_value(
                    initial_scale
                )
                self.gaussian_head = RepresentativeGaussianHead(
                    voxel_channels=sparse_in_channels,
                    omega_channels=omega_projection_channels,
                    omega_projection_channels=getattr(
                        cfg,
                        "representative_gaussian_head_omega_channels",
                        96,
                    ),
                    metadata_projection_channels=getattr(
                        cfg,
                        "representative_gaussian_head_metadata_channels",
                        32,
                    ),
                    hidden_channels=getattr(
                        cfg,
                        "representative_gaussian_head_hidden_channels",
                        128,
                    ),
                    num_surfaces=cfg.num_surfaces,
                    parameters_per_surface=parameters_per_surface,
                    initial_opacity=initial_opacity,
                    initial_scale_raw=initial_scale_raw,
                    rotation_identity_residual=(
                        cfg.gaussian_adapter.gaussian_rotation_identity_residual
                    ),
                )
            elif stable_head:
                initial_scale_raw = self.gaussian_adapter.raw_scale_from_value(
                    initial_scale
                )
                self.gaussian_head = SparseGaussianHead(
                    sparse_in_channels,
                    num_gaussian_parameters,
                    num_surfaces=cfg.num_surfaces,
                    parameters_per_surface=parameters_per_surface,
                    stable_initialization=True,
                    initial_opacity=initial_opacity,
                    initial_scale_raw=initial_scale_raw,
                    rotation_identity_residual=(
                        cfg.gaussian_adapter.gaussian_rotation_identity_residual
                    ),
                )
            else:
                self.gaussian_head = SparseGaussianHead(
                    sparse_in_channels,
                    num_gaussian_parameters,
                )

            self.dense_feature_channels = dense_feature_channels
            if getattr(cfg, "pixel_aligned_head", False):
                # Built inside the same RNG fork discipline used by the other
                # optional heads so enabling this control does not shift the
                # baseline's random stream.
                with torch.random.fork_rng(devices=[]):
                    self.pixel_aligned_gaussian_head = PixelAlignedGaussianHead(
                        dense_feature_channels,
                        parameters_per_surface,
                        num_surfaces=cfg.num_surfaces,
                        hidden_channels=cfg.pixel_aligned_head_hidden_channels,
                        num_layers=cfg.pixel_aligned_head_layers,
                        initial_opacity=initial_opacity,
                        initial_scale_raw=self.gaussian_adapter.raw_scale_from_value(
                            initial_scale
                        ),
                        rotation_identity_residual=(
                            cfg.gaussian_adapter.gaussian_rotation_identity_residual
                        ),
                    )
                if getattr(cfg, "moge3_shell", False):
                    # Same fork_rng discipline: the shell is zero-initialized at
                    # its output, so at step 0 this arm's forward is bit-for-bit
                    # the control's and any later delta is attributable.
                    with torch.random.fork_rng(devices=[]):
                        self.moge3_voxel_shell = ProjectionAlignedVoxelShell(
                            dense_feature_channels,
                            log_depth_resolution=(
                                cfg.moge3_shell_log_depth_resolution
                            ),
                            base_channels=cfg.moge3_shell_base_channels,
                            dilations=tuple(cfg.moge3_shell_dilations),
                            max_log_depth_step=(
                                cfg.moge3_shell_max_log_depth_step
                            ),
                            refine_depth=cfg.moge3_shell_refine_depth,
                        )

            if surface_gaussian_head_mode in (
                "representative_geometry_residual",
                "representative_geometry_sh_residual",
            ):
                # Preserve every baseline parameter and the global RNG/data cursor.
                # The zero output layer also makes the decoded step-zero Gaussians
                # exactly identical to the shared spatial head.
                with torch.random.fork_rng(devices=[]):
                    self.representative_geometry_residual_head = (
                        RepresentativeGeometryResidualHead(
                            voxel_channels=sparse_in_channels,
                            omega_channels=omega_projection_channels,
                            omega_projection_channels=getattr(
                                cfg,
                                "representative_geometry_residual_omega_channels",
                                64,
                            ),
                            rgb_projection_channels=getattr(
                                cfg,
                                "representative_geometry_residual_rgb_channels",
                                16,
                            ),
                            xyz_projection_channels=getattr(
                                cfg,
                                "representative_geometry_residual_xyz_channels",
                                16,
                            ),
                            confidence_projection_channels=getattr(
                                cfg,
                                "representative_geometry_residual_confidence_channels",
                                8,
                            ),
                            base_projection_channels=getattr(
                                cfg,
                                "representative_geometry_residual_base_channels",
                                32,
                            ),
                            hidden_channels=getattr(
                                cfg,
                                "representative_geometry_residual_hidden_channels",
                                128,
                            ),
                            num_surfaces=cfg.num_surfaces,
                            parameters_per_surface=parameters_per_surface,
                            local_geometry_channels=(
                                7
                                if representative_local_geometry_conditioning
                                else 0
                            ),
                        )
                    )

            if surface_gaussian_head_mode == "representative_geometry_sh_residual":
                with torch.random.fork_rng(devices=[]):
                    self.representative_sh_residual_head = (
                        RepresentativeSHResidualHead(
                            voxel_channels=sparse_in_channels,
                            omega_channels=omega_projection_channels,
                            omega_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_omega_channels",
                                64,
                            ),
                            rgb_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_rgb_channels",
                                16,
                            ),
                            xyz_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_xyz_channels",
                                8,
                            ),
                            confidence_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_confidence_channels",
                                8,
                            ),
                            ray_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_ray_channels",
                                16,
                            ),
                            support_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_support_channels",
                                16,
                            ),
                            base_projection_channels=getattr(
                                cfg,
                                "representative_sh_residual_base_channels",
                                32,
                            ),
                            hidden_channels=getattr(
                                cfg,
                                "representative_sh_residual_hidden_channels",
                                128,
                            ),
                            num_surfaces=cfg.num_surfaces,
                            parameters_per_surface=parameters_per_surface,
                        )
                    )

            if slot_conditioner_enabled:
                # The extra module must not advance the run RNG: identical seeds
                # keep all pre-existing parameters and the data cursor comparable.
                with torch.random.fork_rng(devices=[]):
                    self.surface_slot_conditioner = SurfaceSlotConditioner(
                        voxel_channels=sparse_in_channels,
                        omega_channels=omega_projection_channels,
                        omega_projection_channels=getattr(
                            cfg,
                            "surface_slot_conditioner_projection_channels",
                            8,
                        ),
                        hidden_channels=getattr(
                            cfg,
                            "surface_slot_conditioner_hidden_channels",
                            32,
                        ),
                        parameters_per_surface=parameters_per_surface,
                        # Only when there is no representative geometry head to
                        # consume them.  With such a head the channels already
                        # go there, and giving the conditioner a second copy
                        # would silently change the parameter count of the
                        # sealed arm that uses that path.
                        local_geometry_channels=(
                            7
                            if (
                                representative_local_geometry_conditioning
                                and not representative_regression_head
                            )
                            else 0
                        ),
                        residual_layer=bool(
                            getattr(cfg, "surface_slot_conditioner_residual_layer", False)
                        ),
                        include_rgb=bool(
                            getattr(cfg, "surface_slot_conditioner_include_rgb", False)
                            and getattr(cfg, "direct_append_rgb_features", False)
                        ),
                    )

            if getattr(cfg, "pixel_aligned_head", False):
                # Drop the merge machinery this arm never reaches. Leaving it
                # constructed would be wrong three ways: DDP runs with
                # find_unused_parameters=False and aborts on a parameter that
                # gets no gradient; the dead weights would enter the optimizer
                # and the checkpoint; and `named_parameters()` would report 2.4M
                # trainable parameters for an arm that actually trains 0.36M,
                # which is exactly the number a capacity-vs-representation
                # comparison turns on.
                for unused_module in (
                    "spare_unet",
                    "gaussian_head",
                    "surface_slot_conditioner",
                    "representative_geometry_residual_head",
                    "representative_sh_residual_head",
                ):
                    if hasattr(self, unused_module):
                        delattr(self, unused_module)

    def _run_sparse_trunk(self, sparse_input: "ME.SparseTensor") -> "ME.SparseTensor":
        """Call the sparse trunk, optionally recomputing its interior in backward.

        The trunk is the last large thing alive when the ctx32 forward runs out
        of memory: the failure lands on the residual add immediately after this
        call, at which point every encoder level, decoder level and skip the
        trunk saved for backward is still resident.  Checkpointing frees all of
        that for the price of one extra trunk forward.

        ``torch.utils.checkpoint`` only understands tensors, and a
        ``ME.SparseTensor`` is a feature matrix plus a coordinate map that lives
        in a manager shared across the whole forward.  Only the features are
        differentiable and only the features are large, so the features are what
        crosses the checkpoint boundary; the coordinate map key and manager are
        captured by reference and the sparse tensor is rebuilt on each side.
        That also means the recompute reuses the manager's cached kernel maps
        rather than rebuilding them, so the second forward is cheaper than the
        first.

        Granularity is chosen by the trunk.  ``SparseUNetWithAttention``
        segments itself per block, which is strictly better: one whole-trunk
        segment frees the interior in forward but rebuilds all of it at once in
        backward, and at 32 context views that moved the OOM from the residual
        add into the recompute rather than removing it.  Trunks that do not
        offer per-block segmentation get the whole-trunk fallback below.
        """
        if getattr(self.spare_unet, "checkpoint_blocks", False):
            # Already segmented per block.  Wrapping it again would add an outer
            # segment that recomputes every block a second time for nothing.
            return self.spare_unet(sparse_input)

        if not (
            getattr(self.cfg, "sparse_trunk_checkpoint", False)
            and self.training
            and torch.is_grad_enabled()
            and sparse_input.F.requires_grad
        ):
            return self.spare_unet(sparse_input)

        return checkpoint_sparse(
            self.spare_unet,
            sparse_input,
            running_stats_owner=self.spare_unet,
        )

    def _run_sparse_head(self, sparse_input):
        """Run the sparse Gaussian head, optionally recomputing it in backward.

        WHY THE HEAD IS WORTH A SEGMENT.  The trunk enters every level below the
        first through a stride-2 convolution, so it does most of its work on a
        fraction of the rows.  The head does not downsample at all: both of
        `SparseGaussianHead`'s convolutions run at the full voxel count, so its
        two intermediates are each `voxels x out_channels` and both stay alive
        until backward.  At 32 context views that is the largest un-segmented
        block left in the encoder.

        WHY NOT `voxel_head_checkpoint_chunk`.  That key wraps
        `_per_voxel_chunked`, which slices the row axis -- valid only for the
        representative head, whose every operator is a function of one voxel's
        own row.  A convolution mixes neighbouring rows, so slicing this head
        would change its output.  One whole-module segment is the exact
        alternative.

        The `running_stats_owner` argument is what keeps a recompute from
        folding momentum into any normalisation twice.  `SparseGaussianHead` as
        written has none, but passing the module costs nothing and does not
        depend on that staying true.
        """
        if not (
            getattr(self.cfg, "sparse_head_checkpoint", False)
            and self.training
            and torch.is_grad_enabled()
            and sparse_input.F.requires_grad
        ):
            return self.gaussian_head(sparse_input)

        return checkpoint_sparse(
            self.gaussian_head,
            sparse_input,
            running_stats_owner=self.gaussian_head,
        )

    @staticmethod
    def _project_frontend_features(
        projections: nn.ModuleList,
        features: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Run the per-scale 1x1 projections, tolerating a low-precision input.

        ``frontend_spatial_feature_dtype`` lets the frozen frontend hand its
        spatial features over in bf16 -- at 32 context views and 512x960 they are
        7.5 GiB in fp32 and the single largest tensor the voxel path holds.  The
        projection weights stay fp32, so those two dtypes have to be reconciled
        somewhere, and *where* decides whether the storage saving survives.

        Upcasting the input at the convolution would rebuild the full fp32
        tensor, and because the projection weight requires grad the convolution
        would then save that fp32 copy for backward -- 7.5 GiB saved on top of
        the 3.75 GiB of bf16 storage, strictly worse than never casting at all.
        Running the convolution under autocast instead keeps the saved-for-
        backward activation in bf16, which is the whole point.

        The result is cast back to the weight dtype immediately, while it is
        still at H/8 x W/8 and 16 channels per scale.  Everything downstream --
        the concatenation, the bilinear upsample to full resolution, the sparse
        trunk -- therefore sees exactly the dtype it saw before this knob
        existed.  When the frontend hands over fp32, which is the default and
        the path every sealed number was measured on, both the autocast and the
        cast are skipped and this is the original list comprehension.
        """
        # Read the dtype off a parameter rather than a ``.weight`` attribute so
        # this works for both projection families: the direct_3d one exposes
        # ``weight``, the legacy one is a plain module stack that may not.
        weight_dtype = next(projections[0].parameters()).dtype
        feature_dtype = features[0].dtype
        if feature_dtype == weight_dtype:
            return [
                projection(feature)
                for projection, feature in zip(projections, features)
            ]

        with torch.autocast(device_type=features[0].device.type, dtype=feature_dtype):
            projected = [
                projection(feature)
                for projection, feature in zip(projections, features)
            ]
        return [feature.to(weight_dtype) for feature in projected]

    def _prepare_projection_features(
        self,
        features_mono_intermediate: list[torch.Tensor],
        image_flat: torch.Tensor,
        depth_flat: torch.Tensor,
    ) -> torch.Tensor:
        if len(features_mono_intermediate) != 4:
            raise ValueError(
                "VGGT-Omega must provide exactly four intermediate features, got "
                f"{len(features_mono_intermediate)}"
            )

        if self.cfg.regressor_mode == "direct_3d":
            use_bf16_stem = bool(getattr(self.cfg, 'appearance_stem_bf16', False)) and image_flat.is_cuda
            projected = self._project_frontend_features(
                self.direct_feature_projs,
                features_mono_intermediate,
            )
            feature_shapes = {feature.shape[-2:] for feature in projected}
            if len(feature_shapes) != 1:
                raise ValueError(
                    "direct_3d requires all projected Omega features to share a "
                    f"spatial shape, got {sorted(feature_shapes)}"
                )
            features = torch.cat(projected, dim=1)
            del projected
            self._last_depth_refine_delta = None
            if getattr(self, 'appearance_cnn_stem', None) is not None and isinstance(self.appearance_cnn_stem, FastAppearanceFPNStem):
                want_dd = bool(getattr(self.cfg, 'appearance_depth_refine', False))
                res_stem = run_fused_upsample_and_fast_appearance_stem(
                    self.appearance_cnn_stem,
                    features,
                    image_flat,
                    chunk_size=int(getattr(self.cfg, 'appearance_cnn_chunk_size', 4)),
                    use_checkpoint=self.training,
                    use_bf16=use_bf16_stem,
                    return_depth_delta=want_dd,
                )
                if want_dd and isinstance(res_stem, tuple):
                    features, self._last_depth_refine_delta = res_stem
                else:
                    features = res_stem
            else:
                tgt_h, tgt_w = image_flat.shape[-2:]
                if features.shape[-2] * 6 < tgt_h or features.shape[-1] * 6 < tgt_w:
                    mid_h, mid_w = max(features.shape[-2] * 4, tgt_h // 4), max(features.shape[-1] * 4, tgt_w // 4)
                    features = F.interpolate(features.float(), size=(mid_h, mid_w), mode="bilinear", align_corners=False)
                features = F.interpolate(
                    features.float(),
                    size=(tgt_h, tgt_w),
                    mode="bilinear",
                    align_corners=False,
                )
                if use_bf16_stem:
                    features = features.to(dtype=torch.bfloat16)
                if getattr(self, 'appearance_cnn_stem', None) is not None:
                    features = run_chunked_appearance_stem(
                        self.appearance_cnn_stem,
                        features,
                        image_flat,
                        chunk_size=int(getattr(self.cfg, 'appearance_cnn_chunk_size', 4)),
                        use_checkpoint=self.training,
                    )
            if getattr(self.cfg, "direct_append_rgb_features", False):
                features = torch.cat((features, (image_flat - 0.5).to(dtype=features.dtype)), dim=1)
            return features

        projected = self._project_frontend_features(
            self.vggt_feature_projs,
            features_mono_intermediate,
        )
        upsampled_features = self.feature_upsampler(
            projected,
            downsample_factor=self.cfg.upsample_factor,
        )
        return self.gaussian_regressor(
            torch.cat((image_flat, depth_flat, upsampled_features), dim=1)
        )

    def load_vggt_weights(self, checkpoint_path):
        return self.depth_predictor.load_pretrained(checkpoint_path)

    def set_vggt_frozen(self, frozen: bool) -> int:
        return self.depth_predictor.set_frozen(frozen)

    def _resolve_surface_voxel_resolution(
        self,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, height, width = depth.shape
        if self.cfg.voxel_resolution_mode == "fixed":
            return depth.new_full((batch_size,), self.cfg.voxel_resolution)

        if tuple(intrinsics.shape[:2]) != tuple(depth.shape[:2]):
            raise ValueError("Depth and intrinsics must have matching batch/view axes")
        with torch.no_grad():
            # Vectorized strided median (4x4 subsample -> 0 GPU-CPU syncs, <0.2ms, <0.1% diff vs full median)
            d_sub = depth[:, :, ::4, ::4].float()
            d_clean = torch.where(torch.isfinite(d_sub) & (d_sub > 0), d_sub, torch.full_like(d_sub, float('nan')))
            view_med_d = torch.nanmedian(d_clean.flatten(2), dim=-1).values  # [B, V]
            fx = intrinsics[..., 0, 0].abs().float() * width
            fy = intrinsics[..., 1, 1].abs().float() * height
            fp = torch.sqrt((fx * fy).clamp_min(1e-8))
            vf = torch.where(torch.isfinite(view_med_d) & (view_med_d > 0) & torch.isfinite(fp) & (fp > 0), view_med_d / fp, torch.full_like(view_med_d, float('nan')))
            pixel_footprint = torch.nanmedian(vf, dim=-1).values  # [B]
            res = (pixel_footprint * self.cfg.voxel_pixel_footprint_multiplier).clamp(
                self.cfg.voxel_resolution_min,
                self.cfg.voxel_resolution_max,
            )
        return res.to(device=depth.device, dtype=depth.dtype)
        

    def _sparse_to_batched(self, features, coordinates, batch_size, return_mask=False):
        if batch_size == 1:
            batched = features.unsqueeze(0).unsqueeze(0)
            if return_mask:
                mask = torch.ones((1, 1, features.shape[0]), dtype=torch.bool, device=features.device)
                return batched, mask
            return batched
        device = features.device
        _, c = features.shape

        batch_features_list = []
        batch_sizes = []
        max_voxels = 0

        for batch_idx in range(batch_size):
            mask = coordinates[:, 0] == batch_idx
            batch_feats = features[mask]  # [N_i, C]
            batch_features_list.append(batch_feats)
            batch_sizes.append(batch_feats.shape[0])
            max_voxels = max(max_voxels, batch_feats.shape[0])

        # Create padded tensor [b, 1, N_max, C]
        batched_features = torch.zeros(
            batch_size,
            1,
            max_voxels,
            c,
            device=device,
            dtype=features.dtype,
        )

        # Create valid data mask [b, 1, N_max]
        if return_mask:
            valid_mask = torch.zeros(batch_size, 1, max_voxels, dtype=torch.bool, device=device)

        for batch_idx, batch_feats in enumerate(batch_features_list):
            n_voxels = batch_feats.shape[0]
            batched_features[batch_idx, 0, :n_voxels, :] = batch_feats
            if return_mask:
                valid_mask[batch_idx, 0, :n_voxels] = True

        if return_mask:
            return batched_features, valid_mask
        return batched_features

    @property
    def joint_pose_target_alignment_enabled(self) -> bool:
        return bool(getattr(self.cfg, "joint_pose_target_alignment", False))

    def align_target_cameras(
        self,
        context: dict,
        target: dict,
        projection_extrinsics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Report 20.87's JP step: the render's target cameras, from the model.

        One frozen pass over ``context ∪ target`` puts every view in the
        frontend's own frame; the transform that carries *its context poses*
        onto ``projection_extrinsics`` -- the cameras the Gaussians were
        actually unprojected with -- is solved on the context views alone and
        then applied to the target views, which the fit never saw.  The dataset
        target cameras are handed in only as the fallback for a degenerate item
        and as the reference the JP-1 diagnostics are measured against.

        The target images are resized to the context resolution when the two
        differ, which they do at 756 evaluation.  A pose does not depend on the
        resolution it was read at, and the predicted intrinsics come back in
        edge-normalised coordinates, which do not either.
        """

        predict = getattr(self.depth_predictor, "predict_cameras", None)
        if predict is None:
            raise RuntimeError(
                "joint_pose_target_alignment needs a frontend that can return "
                f"cameras alone; {type(self.depth_predictor).__name__} cannot"
            )

        context_images = context["image"]
        target_images = target["image"]
        if target_images.shape[-2:] != context_images.shape[-2:]:
            batch, views = target_images.shape[:2]
            target_images = F.interpolate(
                rearrange(target_images, "b v c h w -> (b v) c h w"),
                size=tuple(context_images.shape[-2:]),
                mode="bilinear",
                align_corners=False,
            )
            target_images = rearrange(
                target_images, "(b v) c h w -> b v c h w", b=batch, v=views
            )

        joint = predict(torch.cat((context_images, target_images), dim=1))
        target_extrinsics, target_intrinsics, diagnostics = align_joint_target_poses(
            joint["predicted_w2c"].float(),
            projection_extrinsics.float(),
            target["extrinsics"].float(),
            joint_intrinsics=joint["normalized_intrinsics"],
        )
        target_extrinsics = target_extrinsics.to(
            device=target["extrinsics"].device, dtype=target["extrinsics"].dtype
        )
        if getattr(self.cfg, "joint_pose_target_intrinsics", "predicted") == "dataset":
            target_intrinsics = target["intrinsics"]
        else:
            valid = diagnostics["joint_alignment_valid"]
            target_intrinsics = torch.where(
                valid[:, None, None, None],
                target_intrinsics.to(
                    device=target["intrinsics"].device,
                    dtype=target["intrinsics"].dtype,
                ),
                target["intrinsics"],
            )
        statistics = {
            key: value.detach().float() for key, value in diagnostics.items()
        }
        return target_extrinsics, target_intrinsics, statistics

    def forward(
        self,
        context: dict,
        global_step: int,
        deterministic: bool = False,
        visualization_dump: Optional[dict] = None,
        scene_names: Optional[list] = None,
        ues_voxelnet: bool = True,
        pose_free: Optional[bool] = None,
        geometry_mode: Optional[str] = None,
        return_projection_features: bool = False,
    ):
        b, v = context["image"].shape[:2]
        if context["image"].is_cuda:
            torch.cuda.reset_peak_memory_stats(context["image"].device)

        base_depth = None
        if (
            self.training
            and getattr(self.cfg, 'vggt_lora_enabled', False)
            and float(getattr(self.cfg, 'vggt_geo_anchor_weight', 0.0)) > 0.0
            and hasattr(self.depth_predictor, 'predict_frozen_base_depth')
        ):
            base_depth = self.depth_predictor.predict_frozen_base_depth(
                images=context['image'],
                extrinsics=context.get('extrinsics'),
                near=context.get('near'),
                far=context.get('far'),
            )

        orig_geo_mode = getattr(self.depth_predictor, 'geometry_mode', None)
        orig_align_metric_scale = getattr(self.depth_predictor, 'align_metric_scale', None)
        pf_prob = float(getattr(self.cfg, 'pose_free_prob', 0.0))
        rand_sample = None
        if (
            geometry_mode is None
            and pose_free is None
            and self.training
            and 0.0 < pf_prob < 1.0
            and orig_geo_mode == 'dataset_camera_scaled_depth'
        ):
            rand_sample = float(torch.rand((), device=context['image'].device).item())
        effective_geo_mode, use_pose_free = resolve_vggt_geometry_mode(
            orig_geo_mode,
            training=self.training,
            pose_free_prob=pf_prob,
            pose_free=pose_free,
            geometry_mode=geometry_mode,
            rand_sample=rand_sample,
        )
        if effective_geo_mode is not None and hasattr(self.depth_predictor, 'geometry_mode'):
            self.depth_predictor.geometry_mode = effective_geo_mode
        if orig_align_metric_scale is not None and effective_geo_mode is not None:
            if effective_geo_mode == 'predicted_camera_native':
                self.depth_predictor.align_metric_scale = False
            elif effective_geo_mode == 'predicted_camera_sim3':
                self.depth_predictor.align_metric_scale = True
            else:
                self.depth_predictor.align_metric_scale = bool(orig_align_metric_scale)
        try:
            results_dict = self.depth_predictor(
                images=context["image"],
                intrinsics=context.get("intrinsics"),
                extrinsics=context.get("extrinsics"),
                near=context.get("near"),
                far=context.get("far"),
            )
        finally:
            if orig_geo_mode is not None and hasattr(self.depth_predictor, 'geometry_mode'):
                self.depth_predictor.geometry_mode = orig_geo_mode
            if orig_align_metric_scale is not None and hasattr(self.depth_predictor, 'align_metric_scale'):
                self.depth_predictor.align_metric_scale = orig_align_metric_scale
        self._last_pose_free_batch = bool(use_pose_free)
        self._last_geometry_mode = effective_geo_mode

        # 获取深度预测结果
        depth = results_dict['depth']  # [B, V, H, W] 度量深度
        depth_confidence = results_dict["depth_conf"]
        projection_intrinsics = results_dict.get(
            "projection_intrinsics", context.get("intrinsics")
        )
        projection_extrinsics = results_dict.get(
            "projection_extrinsics", context.get("extrinsics")
        )
        if projection_intrinsics is None or projection_extrinsics is None:
            raise RuntimeError("VGGT geometry path did not provide projection cameras")

        finite_depth = torch.isfinite(depth)
        encoder_stats = {
            "depth_min": depth.detach().amin(),
            "depth_mean": depth.detach().mean(),
            "depth_max": depth.detach().amax(),
            "depth_nonfinite_fraction": (~finite_depth).float().mean(),
            "depth_near_clamp_fraction": results_dict[
                "depth_near_clamp_fraction"
            ].detach(),
            "depth_far_clamp_fraction": results_dict[
                "depth_far_clamp_fraction"
            ].detach(),
            "metric_scale_mean": results_dict["metric_scale"].detach().mean(),
            "metric_scale_min": results_dict["metric_scale"].detach().amin(),
            "metric_scale_max": results_dict["metric_scale"].detach().amax(),
            "metric_scale_valid": results_dict["metric_scale_valid"].detach().float(),
            "baseline_degenerate": results_dict["baseline_degenerate"].detach().float(),
            "vggt_geometry_valid": results_dict["vggt_geometry_valid"].detach().float(),
            "sim3_center_rmse": results_dict.get(
                "sim3_center_rmse", depth.new_zeros(b)
            ).detach(),
            "sim3_rotation_error_degrees": results_dict.get(
                "sim3_rotation_error_degrees", depth.new_zeros(b)
            ).detach(),
            "depth_confidence_mean": depth_confidence.detach().mean(),
            "depth_confidence_min": depth_confidence.detach().amin(),
            "depth_confidence_max": depth_confidence.detach().amax(),
            # Zero in every mode but `predicted_camera_native`.  Carried up so a
            # row of that mode can state which frame it was built in without a
            # second forward pass; nothing here or downstream divides by it
            # (report 20.209.3).
            "predicted_camera_extent": results_dict.get(
                "predicted_camera_extent", depth.new_zeros(b)
            ).detach(),
        }
        if depth.is_cuda:
            encoder_stats.update(
                {
                    "gpu_allocated_after_omega_gib": depth.new_tensor(
                        torch.cuda.memory_allocated(depth.device) / 2**30
                    ),
                    "gpu_peak_after_omega_gib": depth.new_tensor(
                        torch.cuda.max_memory_allocated(depth.device) / 2**30
                    ),
                }
            )

        voxel_resolution = self._resolve_surface_voxel_resolution(
            depth,
            projection_intrinsics,
        )

        # ========== 只训练深度模式 ==========
        if self.cfg.train_depth_only:
            return {
                "gaussians": None,
                "depths": depth  # [B, V, H, W]
            }

        features_mono_intermediate = results_dict.pop('features_mono_intermediate')
        image_flat = rearrange(context["image"], "b v c h w -> (b v) c h w")
        depth_flat = rearrange(depth, "b v h w -> (b v) () h w")
        out = self._prepare_projection_features(
            features_mono_intermediate,
            image_flat,
            depth_flat,
        )
        del features_mono_intermediate
        d_ref = getattr(self, '_last_depth_refine_delta', None)
        if d_ref is not None:
            depth = (depth * torch.exp(d_ref.reshape(b, v, depth.shape[-2], depth.shape[-1]))).clamp(min=1e-4)
            self._last_depth_refine_delta = None
        # Optional lightweight synthetic pose jitter during posed training (hardens 3D SparseUNet for Pose-Free!)
        if self.training and not use_pose_free:
            j_rot = float(getattr(self.cfg, 'train_pose_jitter_rot_deg', 0.0))
            j_tr = float(getattr(self.cfg, 'train_pose_jitter_trans_frac', 0.0))
            if (j_rot > 0.0 or j_tr > 0.0) and v > 1:
                with torch.no_grad():
                    pe = projection_extrinsics.clone()
                    # Keep view 0 anchored; jitter views 1..V-1
                    if j_rot > 0.0:
                        ang = torch.randn((b, v - 1, 3), device=pe.device, dtype=torch.float32) * (j_rot * 3.14159265 / 180.0)
                        # Small-angle Rodrigues rotation matrix
                        theta = ang.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        k = ang / theta
                        K_mat = torch.zeros((b, v - 1, 3, 3), device=pe.device, dtype=torch.float32)
                        K_mat[..., 0, 1], K_mat[..., 0, 2] = -k[..., 2], k[..., 1]
                        K_mat[..., 1, 0], K_mat[..., 1, 2] = k[..., 2], -k[..., 0]
                        K_mat[..., 2, 0], K_mat[..., 2, 1] = -k[..., 1], k[..., 0]
                        I3 = torch.eye(3, device=pe.device, dtype=torch.float32)
                        R_j = I3 + torch.sin(theta).unsqueeze(-1) * K_mat + (1.0 - torch.cos(theta).unsqueeze(-1)) * (K_mat @ K_mat)
                        pe[:, 1:, :3, :3] = (pe[:, 1:, :3, :3].float() @ R_j).to(pe.dtype)
                    if j_tr > 0.0:
                        centers = pe[:, :, :3, 3].float()
                        b_scale = (centers[:, 1:] - centers[:, :-1]).norm(dim=-1).median(dim=-1).values.clamp_min(0.05)
                        dt = torch.randn((b, v - 1, 3), device=pe.device, dtype=torch.float32) * (j_tr * b_scale[:, None, None])
                        pe[:, 1:, :3, 3] = (pe[:, 1:, :3, 3].float() + dt).to(pe.dtype)
                    projection_extrinsics = pe

        if getattr(self.cfg, "pixel_aligned_head", False):
            # The no-voxel control returns here: no surface merge, no sparse
            # regressor, one Gaussian per context pixel.
            return self._forward_pixel_aligned(
                context=context,
                dense_features=out,
                depth=depth,
                projection_intrinsics=projection_intrinsics,
                projection_extrinsics=projection_extrinsics,
                image_flat=image_flat,
                encoder_stats=encoder_stats,
                b=b,
                v=v,
                return_projection_features=return_projection_features,
            )

        surface_gaussian_head_mode = getattr(
            self.cfg,
            "surface_gaussian_head_mode",
            "shared_voxel",
        )
        representative_full_head = surface_gaussian_head_mode == "representative_full"
        representative_regression_head = surface_gaussian_head_mode in (
            "representative_full",
            "representative_geometry_residual",
            "representative_geometry_sh_residual",
        )
        representative_conditioning_kwargs = {}
        if hasattr(self, "surface_slot_conditioner"):
            representative_conditioning_kwargs[
                "return_representative_conditioning"
            ] = True
        if representative_regression_head:
            representative_conditioning_kwargs[
                "return_representative_regression_inputs"
            ] = True
        if getattr(
            self.cfg,
            "representative_local_geometry_conditioning",
            False,
        ):
            representative_conditioning_kwargs[
                "return_representative_local_geometry"
            ] = True
        projection_result = project_features_to_me(
                projection_intrinsics,
                projection_extrinsics,
                out,
                depth=depth, 
                voxel_resolution=voxel_resolution,
                b=b,
                v=v,
                max_sparse_voxels_per_sample=self.cfg.max_sparse_voxels_per_sample,
                return_stats=True,
                auxiliary_features=(image_flat if self.cfg.init_sh_input_img else None),
                return_auxiliary=True,
                confidence=(
                    depth_confidence
                    if self.cfg.surface_merge_use_vggt_confidence
                    else None
                ),
                view_balanced=self.cfg.surface_merge_view_balanced,
                append_voxel_statistics=self.cfg.surface_merge_append_statistics,
                anchor_position_mode=self.cfg.surface_anchor_position_mode,
                min_view_confidence=self.cfg.surface_merge_min_view_confidence,
                view_confidence_floor=self.cfg.surface_merge_view_confidence_floor,
                view_confidence_power=self.cfg.surface_merge_view_confidence_power,
                target_voxel_to_pixel_ratio=(
                    self.cfg.surface_merge_target_voxel_to_pixel_ratio
                ),
                minimum_voxel_to_pixel_ratio=getattr(
                    self.cfg,
                    "surface_merge_min_voxel_to_pixel_ratio",
                    None,
                ),
                revoxelize_max_resolution=(
                    self.cfg.surface_merge_requantize_max_resolution
                ),
                revoxelize_max_scale=self.cfg.surface_merge_requantize_max_scale,
                revoxelize_max_rounds=(
                    self.cfg.surface_merge_requantize_max_steps
                ),
                revoxelize_margin=self.cfg.surface_merge_requantize_margin,
                revoxelize_geometry_ceiling=(
                    self.cfg.surface_merge_requantize_geometry_ceiling
                ),
                refine_min_resolution=getattr(
                    self.cfg,
                    "surface_merge_refine_min_resolution",
                    0.001,
                ),
                refine_max_scale=getattr(
                    self.cfg,
                    "surface_merge_refine_max_scale",
                    16.0,
                ),
                refine_max_rounds=getattr(
                    self.cfg,
                    "surface_merge_refine_max_steps",
                    6,
                ),
                refine_margin=getattr(
                    self.cfg,
                    "surface_merge_refine_margin",
                    0.95,
                ),
                auxiliary_aggregation_mode=(
                    getattr(
                        self.cfg,
                        "surface_color_aggregation_mode",
                        "mean",
                    )
                ),
                surface_representatives=(
                    self.cfg.num_surfaces
                    if getattr(
                        self.cfg,
                        "surface_representation_mode",
                        "aggregate",
                    )
                    == "multi_representative"
                    else 1
                ),
                representative_color_weight=getattr(
                    self.cfg,
                    "surface_representative_color_weight",
                    1.0,
                ),
                representative_view_diverse=getattr(
                    self.cfg,
                    "surface_representatives_view_diverse",
                    False,
                ),
                representative_feature_aggregation_mode=getattr(
                    self.cfg,
                    "representative_feature_aggregation_mode",
                    "point",
                ),
                representative_omega_channels=(
                    4 * self.cfg.direct_feature_channels_per_scale
                    if getattr(
                        self.cfg,
                        "representative_feature_aggregation_mode",
                        "point",
                    )
                    == "local_pool"
                    else None
                ),
                append_surface_auxiliary_to_features=getattr(
                    self.cfg,
                    "surface_representatives_append_to_sparse_features",
                    False,
                ),
                return_representative_validity=True,
                return_voxel_evidence=self.collect_voxel_evidence,
                covisibility_subdivision_factor=getattr(
                    self.cfg,
                    "covisibility_subdivision_factor",
                    1,
                ),
                voxel_levels=getattr(self.cfg, "voxel_levels", 1),
                voxel_level_consensus=getattr(
                    self.cfg,
                    "voxel_level_consensus",
                    "off",
                ),
                voxel_level_footprint_multiplier=(
                    self.cfg.voxel_pixel_footprint_multiplier
                ),
                voxel_level_refine_min_support=getattr(
                    self.cfg,
                    "voxel_level_refine_min_support",
                    0,
                ),
                covisibility_min_support=getattr(
                    self.cfg,
                    "covisibility_min_support",
                    2,
                ),
                minkowski_memory_efficient=bool(
                    getattr(self.cfg, "sparse_minkowski_memory_efficient", False)
                ),
                radial_contraction=bool(getattr(self.cfg, 'radial_contraction', False)),
                radial_contraction_quantile=float(getattr(self.cfg, 'radial_contraction_quantile', 0.25)),
                voxel_level_content_mode=str(getattr(self.cfg, 'voxel_level_content_mode', 'off')),
                context_images=context["image"],
                **representative_conditioning_kwargs,
                )
        representative_regression_inputs = None
        representative_local_geometry = None
        # Consumed in the order `project_features_to_me` appends them.  This
        # used to be three fixed-length branches, which stopped covering the
        # cases once arm S5-a-I made local geometry reachable without a
        # regression head (report section 20.80.2): conditioning tensors and
        # local geometry can now arrive together, in the same tuple.
        (
            sparse_input,
            aggregated_points,
            counts,
            projection_stats,
            voxel_colors,
            representative_validity,
            *representative_extras,
        ) = projection_result
        if hasattr(self, "surface_slot_conditioner"):
            representative_primary_features = representative_extras.pop(0)
            representative_local_xyz = representative_extras.pop(0)
        if representative_conditioning_kwargs.get(
            "return_representative_local_geometry",
            False,
        ):
            representative_local_geometry = representative_extras.pop(0)
        if representative_regression_head:
            representative_regression_inputs = representative_extras.pop(0)
        # Last, because `project_features_to_me` appends it last -- the tuple
        # stays a pure function of the flags and this pop is the only consumer.
        voxel_evidence = (
            representative_extras.pop(0) if self.collect_voxel_evidence else None
        )
        if representative_extras:
            raise RuntimeError(
                "project_features_to_me returned representative tensors that no "
                "consumer claimed"
            )
        # CV-b.  Popped before the dict reaches the logger, which reduces every
        # value it holds with `.mean()`: this one is per voxel, not per sample,
        # and its mean is already published under its own key.
        selected_voxel_resolution = projection_stats.pop(
            "covisibility_selected_voxel_resolution",
            None,
        )
        # 20.309.  Arm HGL carries the same per-voxel quantity under its own key,
        # because the two arms are mutually exclusive and a shared name would let
        # the CV guard below pass on an arm that is not CV.
        hierarchy_voxel_resolution = projection_stats.pop(
            "hierarchy_selected_voxel_resolution",
            None,
        )
        if hierarchy_voxel_resolution is not None:
            selected_voxel_resolution = hierarchy_voxel_resolution
        radial_voxel_resolution = projection_stats.pop('radial_selected_voxel_resolution', None)
        if radial_voxel_resolution is not None:
            selected_voxel_resolution = radial_voxel_resolution
        encoder_stats.update(projection_stats)
        encoder_stats.update(
            _surface_merge_health_stats(
                projection_stats,
                strict=self.cfg.surface_merge_strict_health,
            )
        )
        # Quantization can adapt each sample independently. Gaussian offsets must
        # use the same final world-space voxel size as the sparse coordinates.
        voxel_resolution = projection_stats["surface_voxel_resolution"]
        if (
            getattr(self.cfg, "covisibility_subdivision_factor", 1) > 1
            and selected_voxel_resolution is None
        ):
            raise RuntimeError(
                "Arm CV is configured but the projection returned no per-voxel "
                "edge; the Gaussian offsets and scales would be bounded by the "
                "coarse edge on cells that were subdivided"
            )
        if (
            getattr(self.cfg, "voxel_levels", 1) == 0
            or getattr(self.cfg, "voxel_levels", 1) > 1
            or getattr(self.cfg, "voxel_level_refine_min_support", 0) > 0
        ) and hierarchy_voxel_resolution is None:
            raise RuntimeError(
                "Arm HGL is configured but the projection returned no per-voxel "
                "edge; the Gaussian offsets and scales would be bounded by the "
                "lattice unit on every voxel the hierarchy resized"
            )
        encoder_stats["voxel_keep_ratio"] = depth.new_tensor(
            aggregated_points.shape[0] / (b * v * depth.shape[-2] * depth.shape[-1])
        )
        encoder_stats["num_sparse_anchors"] = depth.new_tensor(
            aggregated_points.shape[0]
        )
        encoder_stats["num_gaussian_slots"] = depth.new_tensor(
            aggregated_points.shape[0] * self.cfg.num_surfaces
        )
        if depth.is_cuda:
            encoder_stats.update(
                {
                    "gpu_allocated_after_projection_gib": depth.new_tensor(
                        torch.cuda.memory_allocated(depth.device) / 2**30
                    ),
                    "gpu_peak_after_projection_gib": depth.new_tensor(
                        torch.cuda.max_memory_allocated(depth.device) / 2**30
                    ),
                }
            )
        input_coordinates = sparse_input.C

        sparse_out = self._run_sparse_trunk(sparse_input)   # 3D Sparse UNet
      
        if torch.equal(sparse_out.C, sparse_input.C) and sparse_out.F.shape[1] == sparse_input.F.shape[1]:
            # Create new feature tensor
            new_features = sparse_out.F + sparse_input.F

            sparse_out_with_residual = ME.SparseTensor(
                features=new_features,
                coordinate_map_key=sparse_out.coordinate_map_key,
                coordinate_manager=sparse_out.coordinate_manager
            )
        else:
            # Handle coordinate mismatch
            print("Warning: Input and output coordinates inconsistent, skipping residual connection")
            sparse_out_with_residual = sparse_out

        if representative_full_head:
            if not torch.equal(sparse_out_with_residual.C, input_coordinates):
                raise RuntimeError(
                    "SparseUNet changed voxel coordinates before representative "
                    "Gaussian regression"
                )
            if representative_regression_inputs is None:
                raise RuntimeError("Representative regression inputs are missing")
            if representative_regression_inputs.rgb is None:
                raise RuntimeError(
                    "Representative Gaussian regression requires observed RGB"
                )
            omega_channels = 4 * self.cfg.direct_feature_channels_per_scale
            representative_parameters = _per_voxel_chunked(
                self.gaussian_head,
                self.cfg.voxel_head_checkpoint_chunk,
                (
                    sparse_out_with_residual.F,
                    representative_regression_inputs.omega_features[
                        ..., :omega_channels
                    ],
                    representative_regression_inputs.rgb,
                    representative_regression_inputs.local_xyz,
                    representative_regression_inputs.confidence,
                    representative_regression_inputs.source_view_directions,
                    representative_regression_inputs.support,
                    representative_regression_inputs.validity,
                ),
            )
            gaussians = ME.SparseTensor(
                features=representative_parameters.flatten(1),
                coordinate_map_key=sparse_out_with_residual.coordinate_map_key,
                coordinate_manager=sparse_out_with_residual.coordinate_manager,
            )
        else:
            gaussians = self._run_sparse_head(sparse_out_with_residual)
        if hasattr(self, "representative_geometry_residual_head"):
            if not torch.equal(gaussians.C, input_coordinates):
                raise RuntimeError(
                    "Sparse Gaussian head changed voxel coordinates before "
                    "representative geometry refinement"
                )
            if representative_regression_inputs is None:
                raise RuntimeError("Representative regression inputs are missing")
            if representative_regression_inputs.rgb is None:
                raise RuntimeError(
                    "Representative geometry refinement requires observed RGB"
                )
            omega_channels = 4 * self.cfg.direct_feature_channels_per_scale
            slot_parameters = rearrange(
                gaussians.F,
                "n (srf c) -> n srf c",
                srf=self.cfg.num_surfaces,
            )
            refined_parameters = self.representative_geometry_residual_head(
                slot_parameters,
                sparse_out_with_residual.F,
                representative_regression_inputs.omega_features[..., :omega_channels],
                representative_regression_inputs.rgb,
                representative_regression_inputs.local_xyz,
                representative_regression_inputs.confidence,
                representative_regression_inputs.validity,
                local_geometry_statistics=(
                    representative_regression_inputs.local_geometry_statistics
                    if getattr(
                        self.cfg,
                        "representative_local_geometry_conditioning",
                        False,
                    )
                    else None
                ),
            )
            gaussians = ME.SparseTensor(
                features=refined_parameters.flatten(1),
                coordinate_map_key=gaussians.coordinate_map_key,
                coordinate_manager=gaussians.coordinate_manager,
            )
        if hasattr(self, "representative_sh_residual_head"):
            if not torch.equal(gaussians.C, input_coordinates):
                raise RuntimeError(
                    "Sparse Gaussian head changed voxel coordinates before "
                    "representative SH refinement"
                )
            if representative_regression_inputs is None:
                raise RuntimeError("Representative regression inputs are missing")
            if representative_regression_inputs.rgb is None:
                raise RuntimeError(
                    "Representative SH refinement requires observed RGB"
                )
            omega_channels = 4 * self.cfg.direct_feature_channels_per_scale
            slot_parameters = rearrange(
                gaussians.F,
                "n (srf c) -> n srf c",
                srf=self.cfg.num_surfaces,
            )
            refined_parameters = self.representative_sh_residual_head(
                slot_parameters,
                sparse_out_with_residual.F,
                representative_regression_inputs.omega_features[..., :omega_channels],
                representative_regression_inputs.rgb,
                representative_regression_inputs.local_xyz,
                representative_regression_inputs.confidence,
                representative_regression_inputs.source_view_directions,
                representative_regression_inputs.support,
                representative_regression_inputs.validity,
            )
            gaussians = ME.SparseTensor(
                features=refined_parameters.flatten(1),
                coordinate_map_key=gaussians.coordinate_map_key,
                coordinate_manager=gaussians.coordinate_manager,
            )
        if hasattr(self, "surface_slot_conditioner"):
            if not torch.equal(gaussians.C, input_coordinates):
                raise RuntimeError(
                    "Sparse Gaussian head changed voxel coordinates before slot "
                    "conditioning"
                )
            omega_channels = 4 * self.cfg.direct_feature_channels_per_scale
            slot_parameters = rearrange(
                gaussians.F,
                "n (srf c) -> n srf c",
                srf=self.cfg.num_surfaces,
            )
            _cond_include_rgb = bool(getattr(self.surface_slot_conditioner, "include_rgb", False))
            _cond_args = (
                slot_parameters,
                sparse_out_with_residual.F,
                sparse_input.F[:, :omega_channels],
                representative_primary_features[..., :omega_channels],
                representative_local_xyz,
                representative_validity,
                representative_local_geometry,
                sparse_input.F[:, omega_channels : omega_channels + 3] if _cond_include_rgb else None,
                representative_primary_features[..., omega_channels : omega_channels + 3] if _cond_include_rgb else None,
            )
            conditioned_parameters = _per_voxel_chunked(
                self.surface_slot_conditioner,
                self.cfg.voxel_head_checkpoint_chunk,
                _cond_args,
            )
            gaussians = ME.SparseTensor(
                features=conditioned_parameters.flatten(1),
                coordinate_map_key=gaussians.coordinate_map_key,
                coordinate_manager=gaussians.coordinate_manager,
            )
        if depth.is_cuda:
            encoder_stats.update(
                {
                    "gpu_allocated_after_sparse_head_gib": depth.new_tensor(
                        torch.cuda.memory_allocated(depth.device) / 2**30
                    ),
                    "gpu_peak_after_sparse_head_gib": depth.new_tensor(
                        torch.cuda.max_memory_allocated(depth.device) / 2**30
                    ),
                }
            )

        if not torch.equal(gaussians.C, input_coordinates):
            raise RuntimeError(
                "SparseUNet changed voxel coordinates; Gaussian features can no "
                "longer be paired safely with their projected 3D points"
            )

        multi_representative = (
            getattr(
                self.cfg,
                "surface_representation_mode",
                "aggregate",
            )
            == "multi_representative"
        )
        batched_voxel_colors = None
        if voxel_colors is not None:
            batched_voxel_colors = self._sparse_to_batched(
                voxel_colors,
                gaussians.C,
                b,
            )
            if multi_representative:
                batched_voxel_colors = rearrange(
                    batched_voxel_colors,
                    "b v r (srf xyz) -> b v r srf xyz",
                    srf=self.cfg.num_surfaces,
                    xyz=3,
                )

        batched_representative_validity = self._sparse_to_batched(
            representative_validity,
            gaussians.C,
            b,
        ).bool()
        if multi_representative:
            if batched_representative_validity.shape[-1] != self.cfg.num_surfaces:
                raise RuntimeError(
                    "Representative validity does not match configured surfaces"
                )
        else:
            if batched_representative_validity.shape[-1] != 1:
                raise RuntimeError(
                    "Aggregate surface mode must return one representative validity slot"
                )
            batched_representative_validity = batched_representative_validity.expand(
                -1,
                -1,
                -1,
                self.cfg.num_surfaces,
            )

        del sparse_out_with_residual, sparse_out, sparse_input

        gaussian_params, valid_mask = self._sparse_to_batched(gaussians.F, gaussians.C, b, return_mask=True)  # [b, 1, N_max, 38], [b, 1, N_max]
        batched_points = self._sparse_to_batched(
            aggregated_points,
            gaussians.C,
            b,
        )
        if multi_representative:
            batched_points = rearrange(
                batched_points,
                "b v r (srf xyz) -> b v r srf xyz",
                srf=self.cfg.num_surfaces,
                xyz=3,
            )

        if voxel_evidence is not None:
            # Batched through the same call, with the same coordinates, as the
            # Gaussians themselves: row i of the evidence is the voxel row i of
            # `gaussian_params` came from, by construction rather than by
            # argument.  `valid_mask` is kept beside it because the padded rows
            # of a batched sparse tensor are not voxels and must not enter a
            # percentile.
            self._voxel_evidence = self._sparse_to_batched(
                voxel_evidence,
                gaussians.C,
                b,
            )
            self._voxel_evidence_mask = valid_mask
            # Z-1's single-point-voxel fraction.  Kept as its own attribute
            # rather than a third evidence column because it is the projection's
            # `selected_counts` unchanged -- the same tensor this forward
            # already computed, batched, not a new derivation of it.
            self._voxel_evidence_point_count = self._sparse_to_batched(
                counts.reshape(-1, 1).to(voxel_evidence.dtype),
                gaussians.C,
                b,
            )
        else:
            self._voxel_evidence = None
            self._voxel_evidence_mask = None
            self._voxel_evidence_point_count = None

        # CV-b: batch the per-voxel edge through the same call, with the same
        # coordinates, as the Gaussians themselves -- row i of this tensor is the
        # voxel row i of `gaussian_params` came from, by construction.  The
        # padded rows are not voxels and hold zero, which the adapter would
        # rightly reject as a non-positive edge; they are filled with the
        # sample's coarse edge, and `surface_valid_mask` keeps them out of every
        # statistic downstream.
        batched_voxel_resolution = None
        if selected_voxel_resolution is not None:
            batched_voxel_resolution = self._sparse_to_batched(
                selected_voxel_resolution.reshape(-1, 1).to(gaussians.F.dtype),
                gaussians.C,
                b,
            )
            batched_voxel_resolution = torch.where(
                valid_mask.unsqueeze(-1),
                batched_voxel_resolution,
                voxel_resolution.to(batched_voxel_resolution.dtype).reshape(
                    b, 1, 1, 1
                ),
            )
        gaussian_params = rearrange(
            gaussian_params,
            "b v r (srf c) -> b v r srf c",
            srf=self.cfg.num_surfaces,
        )
        surface_valid_mask = (
            valid_mask.unsqueeze(-1) & batched_representative_validity
        )
        opacity_valid_mask = surface_valid_mask.unsqueeze(-1)
        opacity_raw = gaussian_params[..., :1]
        opacity_raw = torch.where(
            opacity_valid_mask,
            opacity_raw,
            torch.full_like(opacity_raw, -20.0),
        )
        _raw_sig = opacity_raw.sigmoid()
        _rect_eps = float(getattr(self.cfg, 'opacity_rectify_eps', 0.0))
        if _rect_eps > 0.0:
            # Rectified sigmoid opacity: reaches exact hard zero while sigmoid gradient is still alive
            _raw_sig = ((_raw_sig - _rect_eps) / (1.0 - _rect_eps)).clamp(min=0.0, max=1.0)
        opacities = torch.where(
            opacity_valid_mask,
            _raw_sig,
            torch.zeros_like(opacity_raw),
        )
        cull_thr = float(getattr(self.cfg, 'opacity_cull_threshold', 0.0))
        if cull_thr > 0.0:
            if self.training:
                # Exact unbiased STE visibility gate matching 3DGS inference culling (alpha > 1/255)
                keep_op = (opacities > cull_thr).to(dtype=opacities.dtype)
                opacities = (opacities * keep_op - opacities).detach() + opacities
            else:
                # Physically drop invisible Gaussians at inference (zero quality loss, big #GS & FPS win!)
                vis_mask = opacities.squeeze(-1) > cull_thr
                # Safety: keep at least 1 Gaussian per batch item
                any_vis = vis_mask.flatten(1).any(dim=1)
                if not bool(any_vis.all()):
                    vis_mask = vis_mask | (surface_valid_mask & (~any_vis[:, None, None, None]))
                surface_valid_mask = surface_valid_mask & vis_mask
        raw_gaussians = gaussian_params[..., 1:].unsqueeze(-2)
        # Rank 6 to match `offset_xyz` inside the adapter, which validates the
        # rank rather than broadcasting blindly.  Axis 3 stays 1 so every surface
        # slot of a voxel inherits that voxel's edge; axis 5 stays 1 so all three
        # spatial components do.
        adapter_voxel_resolution = (
            voxel_resolution
            if batched_voxel_resolution is None
            else batched_voxel_resolution.reshape(
                *batched_voxel_resolution.shape[:3], 1, 1, 1
            )
        )

        try:
            # Convert raw_gaussians to gaussian parameters
            # The cameras handed to the adapter must be the ones the anchors
            # were built with -- `projection_extrinsics`/`projection_intrinsics`,
            # which `forward` resolves at line 2506 and which equal
            # `context[...]` only when the model did not predict its own poses.
            # The adapter's `forward` ignores both arguments today, so this is
            # numerically inert for every sealed arm; it is written correctly
            # because the moment a camera is read in there (the joint-pass pose
            # work is the live candidate) the wrong one would be silent.
            gaussians = self.gaussian_adapter.forward(
                extrinsics = projection_extrinsics,
                intrinsics = projection_intrinsics,
                opacities = opacities,
                raw_gaussians = raw_gaussians,
                voxel_colors = batched_voxel_colors,
                points = batched_points,
                voxel_resolution = adapter_voxel_resolution,
            )
        except Exception as e:
            import traceback; traceback.print_exc()
            raise

        stat_scales = gaussians.scales.detach()
        stat_opacities = gaussians.opacities.detach()
        stat_means = gaussians.means.detach()
        stat_harmonics = gaussians.harmonics.detach()
        stat_raw_gaussians = raw_gaussians.detach()
        valid_gaussian_mask = surface_valid_mask.unsqueeze(-1).expand_as(stat_opacities)
        if not bool(valid_gaussian_mask.any()):
            raise RuntimeError("Gaussian adapter received no valid sparse anchors")

        # The ratio has to be taken against the edge each Gaussian was actually
        # built with.  Dividing a subdivided cell's scale by its parent's edge
        # would report Arm CV as `factor` times less saturated than it is, and
        # section 20.31.5's kill line reads exactly this number.
        scale_resolution = (
            voxel_resolution.reshape(b, 1, 1, 1, 1, 1)
            if batched_voxel_resolution is None
            else batched_voxel_resolution.reshape(
                *batched_voxel_resolution.shape[:3], 1, 1, 1
            )
        ).to(device=stat_scales.device, dtype=stat_scales.dtype)
        scale_ratio = stat_scales / scale_resolution
        scale_mask = valid_gaussian_mask.unsqueeze(-1).expand_as(scale_ratio)
        finite_scale_mask = scale_mask & torch.isfinite(scale_ratio)
        safe_scale_ratio = torch.where(
            finite_scale_mask,
            scale_ratio,
            torch.zeros_like(scale_ratio),
        )
        scale_count = scale_mask.sum().clamp_min(1)
        encoder_stats["gaussian_scale_to_voxel_mean"] = (
            safe_scale_ratio.sum() / scale_count
        )
        encoder_stats["gaussian_scale_to_voxel_max"] = safe_scale_ratio.amax()
        adapter_cfg = self.cfg.gaussian_adapter
        scale_minimum = getattr(adapter_cfg, "gaussian_scale_min", None)
        scale_maximum = getattr(adapter_cfg, "gaussian_scale_max", None)
        if scale_minimum is not None and scale_maximum is not None:
            scale_upper_threshold = scale_maximum - 0.01 * (
                scale_maximum - scale_minimum
            )
            # Both voxel maps read their bounds in voxel edges, so both compare
            # against the ratio; only the world map compares against metres.
            # Testing for "voxel_relative" alone would have silently measured
            # W7 in the wrong unit and reported near-zero saturation for it.
            scale_parameter_for_saturation = (
                safe_scale_ratio
                if getattr(
                    adapter_cfg,
                    "gaussian_scale_parameterization",
                    "world",
                )
                in VOXEL_SCALE_PARAMETERIZATIONS
                else torch.where(
                    scale_mask & torch.isfinite(stat_scales),
                    stat_scales,
                    torch.zeros_like(stat_scales),
                )
            )
            scale_upper_saturated = (
                finite_scale_mask
                & (scale_parameter_for_saturation >= scale_upper_threshold)
            ).any(dim=-1)
            valid_scale_gaussians = finite_scale_mask.any(dim=-1)
            encoder_stats["gaussian_scale_upper_saturation_fraction"] = (
                scale_upper_saturated.sum().float()
                / valid_scale_gaussians.sum().clamp_min(1)
            )

        finite_scales = torch.where(
            torch.isfinite(stat_scales),
            stat_scales,
            torch.zeros_like(stat_scales),
        )
        aspect_ratio = finite_scales.amax(dim=-1) / finite_scales.amin(
            dim=-1
        ).clamp_min(1e-12)
        finite_aspect_mask = valid_gaussian_mask & torch.isfinite(aspect_ratio)
        safe_aspect_ratio = torch.where(
            finite_aspect_mask,
            aspect_ratio,
            torch.zeros_like(aspect_ratio),
        )
        gaussian_count = valid_gaussian_mask.sum().clamp_min(1)
        encoder_stats["gaussian_aspect_ratio_mean"] = (
            safe_aspect_ratio.sum() / gaussian_count
        )
        encoder_stats["gaussian_aspect_ratio_max"] = safe_aspect_ratio.amax()

        finite_opacity_mask = valid_gaussian_mask & torch.isfinite(stat_opacities)
        safe_opacities = torch.where(
            finite_opacity_mask,
            stat_opacities,
            torch.zeros_like(stat_opacities),
        )
        encoder_stats["gaussian_opacity_mean"] = safe_opacities.sum() / gaussian_count
        encoder_stats["gaussian_opacity_max"] = safe_opacities.amax()
        encoder_stats["gaussian_opacity_upper_saturation_fraction"] = (
            (finite_opacity_mask & (safe_opacities >= 0.99)).sum().float()
            / finite_opacity_mask.sum().clamp_min(1)
        )

        raw_rotations = stat_raw_gaussians[..., 6:10]
        if self.cfg.gaussian_adapter.gaussian_rotation_identity_residual:
            raw_rotations = torch.cat(
                (
                    raw_rotations[..., :3],
                    1.0 + F.softplus(raw_rotations[..., 3:4]),
                ),
                dim=-1,
            )
        raw_rotation_norm = raw_rotations.norm(dim=-1)
        finite_rotation_mask = valid_gaussian_mask & torch.isfinite(raw_rotation_norm)
        safe_rotation_norm = torch.where(
            finite_rotation_mask,
            raw_rotation_norm,
            torch.zeros_like(raw_rotation_norm),
        )
        encoder_stats["gaussian_raw_rotation_norm_mean"] = (
            safe_rotation_norm.sum() / gaussian_count
        )
        encoder_stats["gaussian_raw_rotation_norm_min"] = torch.where(
            finite_rotation_mask,
            raw_rotation_norm,
            torch.full_like(raw_rotation_norm, float("inf")),
        ).amin()

        point_centers = (
            batched_points.unsqueeze(3).unsqueeze(4)
            if batched_points.ndim == 4
            else batched_points.unsqueeze(4)
        )
        offset_ratio = (
            (stat_means - point_centers).abs().amax(dim=-1)
            / scale_resolution.squeeze(-1)
        )
        finite_offset_mask = valid_gaussian_mask & torch.isfinite(offset_ratio)
        encoder_stats["gaussian_offset_to_voxel_max"] = torch.where(
            finite_offset_mask,
            offset_ratio,
            torch.zeros_like(offset_ratio),
        ).amax()
        if getattr(self, "collect_offset_distribution_stats", False):
            distribution_values = select_offset_values(
                offset_ratio.detach(),
                finite_offset_mask,
            )
            # The pooled quantile of section 20.77.3 is a quantile of the pooled
            # values, not an average of per-record quantiles, so the raw values
            # have to leave the encoder.  They leave on the module rather than
            # in `encoder_stats`, which stays scalar-only because
            # `model_wrapper` logs every entry of it.
            self._offset_distribution_values = distribution_values.to("cpu")
            encoder_stats.update(offset_distribution_stats(distribution_values))
        maximum_offset_ratio = getattr(
            adapter_cfg,
            "gaussian_offset_max_voxel_ratio",
            None,
        )
        if maximum_offset_ratio is not None:
            encoder_stats["gaussian_offset_upper_saturation_fraction"] = (
                (
                    finite_offset_mask
                    & (offset_ratio >= 0.98 * maximum_offset_ratio)
                ).sum().float()
                / finite_offset_mask.sum().clamp_min(1)
            )

        harmonic_mask = valid_gaussian_mask.unsqueeze(-1).unsqueeze(-1).expand_as(
            stat_harmonics
        )
        harmonic_nonfinite_count = (
            harmonic_mask & ~torch.isfinite(stat_harmonics)
        ).sum()
        harmonic_count = harmonic_mask.sum().clamp_min(1)
        encoder_stats["gaussian_harmonic_nonfinite_fraction"] = (
            harmonic_nonfinite_count.float() / harmonic_count
        )
        nonfinite_count = (
            (scale_mask & ~torch.isfinite(scale_ratio)).sum()
            + (valid_gaussian_mask & ~torch.isfinite(stat_opacities)).sum()
            + (valid_gaussian_mask & ~torch.isfinite(raw_rotation_norm)).sum()
            + (valid_gaussian_mask & ~torch.isfinite(offset_ratio)).sum()
            + harmonic_nonfinite_count
        )
        checked_parameter_count = scale_count + gaussian_count * 3 + harmonic_count
        encoder_stats["gaussian_nonfinite_fraction"] = (
            nonfinite_count.float() / checked_parameter_count
        )

        gaussians = Gaussians(
            rearrange(
                gaussians.means,   #[2, 1, 256000, 1, 1, 3]
                "b v r srf spp xyz -> b (v r srf spp) xyz",   #[2, 256000, 3]
            ),
            rearrange(
                gaussians.covariances,  #[2, 1, 256000, 1, 1, 3, 3]
                "b v r srf spp i j -> b (v r srf spp) i j",  #[2, 256000, 3, 3]
            ),
            rearrange(
                gaussians.scales,  #[2, 1, 256000, 1, 1, 3]
                "b v r srf spp c -> b (v r srf spp) c",  #[2, 256000, 3]
            ),
            rearrange(
                gaussians.rotations,  #[2, 1, 256000, 1, 1, 4]
                "b v r srf spp c -> b (v r srf spp) c",  #[2, 256000, 4]
            ),
            rearrange(
                gaussians.harmonics, #[2, 1, 256000, 1, 1, 3, 9]
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",  #[2, 256000, 3, 9]
            ),
            rearrange(
                gaussians.opacities,  #[2, 1, 256000, 1, 1]
                "b v r srf spp -> b (v r srf spp)",  #[2, 256000]
            ),
        )
        gaussian_valid_mask = rearrange(
            surface_valid_mask.unsqueeze(-1).expand(
                *surface_valid_mask.shape,
                stat_opacities.shape[-1],
            ),
            "b v r srf spp -> b (v r srf spp)",
        )
        if voxel_evidence is not None:
            # Which voxel each *packed* Gaussian row came from.  The screen has
            # to switch off every slot of a voxel the rule hits, and the packing
            # both drops the invalidated slots and renumbers what survives, so
            # after it the row index alone no longer says anything about the
            # voxel.  The flattening above is `b (v r srf spp)` with v == 1
            # here, so the source index divided by srf*spp is the voxel row --
            # and `order` is the packer's own permutation rather than a second
            # argsort that could disagree with it.
            slots_per_voxel = self.cfg.num_surfaces * stat_opacities.shape[-1]
            pack_order, pack_valid, _ = _valid_gaussian_pack_order(
                gaussian_valid_mask
            )
            self._voxel_evidence_gaussian_index = torch.where(
                pack_valid,
                torch.div(pack_order, slots_per_voxel, rounding_mode="floor"),
                torch.full_like(pack_order, -1),
            )
        else:
            self._voxel_evidence_gaussian_index = None
        gaussians, valid_gaussian_counts = _pack_valid_gaussians(
            gaussians,
            gaussian_valid_mask,
        )
        encoder_stats["num_gaussians"] = valid_gaussian_counts.to(depth.dtype)

        packed_voxel_res = None
        if self.training:
            # Broadcast per-voxel resolution to match packed Gaussians for LossScale
            if batched_voxel_resolution is not None:
                vr_exp = batched_voxel_resolution.unsqueeze(-1).expand(
                    b, 1, batched_voxel_resolution.shape[2], self.cfg.num_surfaces, stat_opacities.shape[-1]
                )
                vr_flat = rearrange(vr_exp, "b v r srf spp -> b (v r srf spp)")
                if b == 1:
                    packed_voxel_res = vr_flat[:, gaussian_valid_mask[0]]
                else:
                    _vr_order, _vr_valid, _ = _valid_gaussian_pack_order(gaussian_valid_mask)
                    packed_voxel_res = vr_flat.gather(1, _vr_order)
                    packed_voxel_res = torch.where(
                        _vr_valid,
                        packed_voxel_res,
                        torch.ones_like(packed_voxel_res),
                    )
            else:
                packed_voxel_res = voxel_resolution[:, None].expand(b, gaussians.means.shape[1])
        if self.cfg.return_depth:
            return {
                "gaussians": gaussians,
                "depths": depth,
                "base_depths": base_depth,
                "pose_free_batch": bool(getattr(self, "_last_pose_free_batch", False)),
                "geometry_mode": getattr(self, "_last_geometry_mode", None),
                "projection_features": (
                    out if (return_projection_features and not self.training) else None
                ),
                "voxel_resolutions": packed_voxel_res,
                "stats": encoder_stats,
                "projection_extrinsics": projection_extrinsics,
                "projection_intrinsics": projection_intrinsics,
            }

        return gaussians

    def _forward_pixel_aligned(
        self,
        *,
        context: dict,
        dense_features: torch.Tensor,
        depth: torch.Tensor,
        projection_intrinsics: torch.Tensor,
        projection_extrinsics: torch.Tensor,
        image_flat: torch.Tensor,
        encoder_stats: dict,
        b: int,
        v: int,
        return_projection_features: bool = False,
    ):
        """Decode one Gaussian per context pixel, with no surface-voxel merge.

        This is the control arm for the voxel representation. It reuses the
        frozen Omega depth, the same dense projection features, and the same
        ``GaussianAdapter_depth`` decode as the voxel path; the only difference
        is that anchors are the unprojected pixels themselves rather than merged
        voxel representatives.
        """

        if dense_features.shape[1] != self.dense_feature_channels:
            raise RuntimeError(
                "pixel-aligned head was built for "
                f"{self.dense_feature_channels} feature channels but received "
                f"{dense_features.shape[1]}"
            )
        height, width = dense_features.shape[-2:]
        if depth.shape[-2:] != (height, width):
            raise RuntimeError(
                "pixel-aligned Gaussians require depth at the projection-feature "
                f"resolution; got {tuple(depth.shape[-2:])} and {(height, width)}"
            )

        if getattr(self.cfg, "moge3_shell", False):
            # Lift onto the per-view shell and refine there, then decode with
            # the unchanged control head.  Zero-initialized outputs mean this is
            # the identity at step 0, so the control is this arm's step-0 state
            # and the whole delta is attributable to the shell.
            dense_features, depth, shell_stats = self.moge3_voxel_shell(
                dense_features, depth, b=b, v=v
            )
            encoder_stats.update(shell_stats)

        surfaces = self.cfg.num_surfaces
        parameters = self.pixel_aligned_gaussian_head(dense_features)
        parameters = rearrange(
            parameters,
            "(b v) (srf c) h w -> b v (h w) srf c",
            b=b,
            v=v,
            srf=surfaces,
        )

        # Anchors: unproject each pixel centre along the Omega depth ray, using
        # the same cameras the voxel path projects with.
        xy_grid, _ = sample_image_grid((height, width), device=depth.device)
        xy_grid = rearrange(xy_grid, "h w xy -> (h w) xy")
        origins, directions = get_world_rays(
            xy_grid[None, None],
            projection_extrinsics[:, :, None],
            projection_intrinsics[:, :, None],
        )
        flat_depth = rearrange(depth, "b v h w -> b v (h w) ()")
        points = origins + directions * flat_depth
        points = points.unsqueeze(-2).expand(b, v, height * width, surfaces, 3)

        # Footprint: the world-space width this pixel subtends at its own depth,
        # i.e. ``_resolve_surface_voxel_resolution``'s ``depth / focal_pixels``
        # kept per pixel instead of median-pooled over the batch.
        #
        # The voxel arm's clamp ([voxel_resolution_min, voxel_resolution_max]) is
        # deliberately NOT reused: it exists to keep the Minkowski voxelization
        # from exploding when the depth median is small, and this arm never
        # voxelizes. Omega already clamps depth to [near, far] (see the depth
        # clamp fractions in encoder_stats), which bounds this quantity. The
        # multiplier is kept as a knob so the config can put the decoded Gaussian
        # sizes on the same physical scale as the voxel arm's edge length.
        focal_x_pixels = projection_intrinsics[..., 0, 0].abs() * width
        focal_y_pixels = projection_intrinsics[..., 1, 1].abs() * height
        focal_pixels = torch.sqrt(focal_x_pixels * focal_y_pixels)
        if not bool(
            torch.isfinite(focal_pixels).all() and bool((focal_pixels > 0).all())
        ):
            raise RuntimeError(
                "pixel-aligned Gaussians need finite positive focal lengths; got "
                f"{focal_pixels.detach().flatten().tolist()}"
            )
        finite_depth = torch.isfinite(flat_depth) & (flat_depth > 0)
        safe_depth = torch.where(finite_depth, flat_depth, torch.ones_like(flat_depth))
        footprint = (
            safe_depth
            / focal_pixels[..., None, None]
            * self.cfg.pixel_aligned_footprint_multiplier
        ).clamp_min(torch.finfo(flat_depth.dtype).tiny)
        footprint = footprint.reshape(b, v, height * width, 1, 1, 1)

        finite_anchor = torch.isfinite(points).all(dim=-1) & finite_depth
        opacity_raw = parameters[..., :1]
        opacity_raw = torch.where(
            finite_anchor.unsqueeze(-1),
            opacity_raw,
            torch.full_like(opacity_raw, -20.0),
        )
        opacities = torch.where(
            finite_anchor.unsqueeze(-1),
            opacity_raw.sigmoid(),
            torch.zeros_like(opacity_raw),
        )
        raw_gaussians = parameters[..., 1:].unsqueeze(-2)
        points = torch.where(
            finite_anchor.unsqueeze(-1),
            points,
            torch.zeros_like(points),
        )

        voxel_colors = None
        if self.cfg.init_sh_input_img:
            voxel_colors = rearrange(
                image_flat,
                "(b v) c h w -> b v (h w) () c",
                b=b,
                v=v,
            ).expand(b, v, height * width, surfaces, 3)

        # Same rule as the voxel path: the adapter gets the cameras the anchors
        # were unprojected with a few lines above, not `context[...]`.
        gaussians = self.gaussian_adapter.forward(
            extrinsics=projection_extrinsics,
            intrinsics=projection_intrinsics,
            opacities=opacities,
            raw_gaussians=raw_gaussians,
            voxel_colors=voxel_colors,
            points=points,
            voxel_resolution=footprint,
            # [b, v, hw, 3] -> [b, v, hw, 1, 1, 3], broadcasting against the
            # offset's surface and sample axes. Section 17.8.22 lever A.
            ray_directions=directions.unsqueeze(-2).unsqueeze(-2),
            depth_extent_multiplier=self.cfg.pixel_aligned_depth_extent_multiplier,
        )

        encoder_stats["gaussian_scale_mean"] = gaussians.scales.detach().mean()
        encoder_stats["gaussian_scale_max"] = gaussians.scales.detach().amax()
        encoder_stats["gaussian_opacity_mean"] = gaussians.opacities.detach().mean()
        encoder_stats["pixel_aligned_footprint_mean"] = footprint.detach().mean()

        packed = Gaussians(
            rearrange(gaussians.means, "b v r srf spp xyz -> b (v r srf spp) xyz"),
            rearrange(
                gaussians.covariances,
                "b v r srf spp i j -> b (v r srf spp) i j",
            ),
            rearrange(gaussians.scales, "b v r srf spp c -> b (v r srf spp) c"),
            rearrange(gaussians.rotations, "b v r srf spp c -> b (v r srf spp) c"),
            rearrange(
                gaussians.harmonics,
                "b v r srf spp c d_sh -> b (v r srf spp) c d_sh",
            ),
            rearrange(gaussians.opacities, "b v r srf spp -> b (v r srf spp)"),
        )
        valid_mask = rearrange(
            finite_anchor.unsqueeze(-1).expand(
                *finite_anchor.shape,
                gaussians.opacities.shape[-1],
            ),
            "b v r srf spp -> b (v r srf spp)",
        )
        packed, valid_counts = _pack_valid_gaussians(packed, valid_mask)
        encoder_stats["num_gaussians"] = valid_counts.to(depth.dtype)
        # The matched-v1 adapter requires these two counts from every arm. This
        # arm has no voxel grid, so they report what actually plays the voxel's
        # role: every context pixel is a candidate primitive, and nothing is
        # selected away before decoding -- the drop from raw to `num_gaussians`
        # is the non-finite-depth mask alone. Reporting zero would read as "the
        # voxelization produced nothing", which is a different claim than "there
        # is no voxelization". This matches how the official pixel-aligned arm
        # is tabulated, where raw voxels equal the input pixel count.
        candidate_primitives = depth.new_full(
            (b,), float(v * height * width * surfaces), dtype=depth.dtype
        )
        encoder_stats["raw_num_voxels"] = candidate_primitives
        encoder_stats["selected_num_voxels"] = candidate_primitives.clone()

        if self.cfg.return_depth:
            return {
                "gaussians": packed,
                "depths": depth,
                "pose_free_batch": bool(getattr(self, "_last_pose_free_batch", False)),
                "geometry_mode": getattr(self, "_last_geometry_mode", None),
                "projection_features": (
                    dense_features
                    if (return_projection_features and not self.training)
                    else None
                ),
                "stats": encoder_stats,
                "projection_extrinsics": projection_extrinsics,
                "projection_intrinsics": projection_intrinsics,
            }
        return packed

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size
                * self.cfg.downscale_factor,
            )

            return batch

        return data_shim

    @property
    def sampler(self):
        return None




    
    
    
    
