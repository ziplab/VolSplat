from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol, runtime_checkable

import moviepy.editor as mpy
import torch

from einops import pack, rearrange, repeat, einsum
from jaxtyping import Float
from pytorch_lightning import LightningModule
from pytorch_lightning.utilities import rank_zero_only
from torch import Tensor, nn, optim
import numpy as np
import gc
import json
import os
import time
from tqdm import tqdm
import torch.nn.functional as F
import math

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..dataset import DatasetCfg
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..geometry.gaussian_depth import nearest_gaussian_depth, subsample_teacher
from ..global_cfg import get_cfg
from ..loss import Loss
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.step_tracker import StepTracker
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from ..visualization.validation_in_3d import render_cameras, render_projections
from ..visualization.vis_features import concat_feature_visualizations
from .decoder.decoder import Decoder, DepthRenderingMode, DecoderOutput
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from src.visualization.vis_depth import viz_depth_tensor
from PIL import Image
from ..misc.stablize_camera import render_stabilization_path
from .ply_export import save_gaussian_ply


def colour_map_depth(
    depth: Float[Tensor, "*batch height width"],
) -> Float[Tensor, "*batch 3 height width"]:
    """Turbo-map depth on a log scale between its 1st and 99th percentile.

    Shared by the still comparison and by the validation videos, so the two can
    be read against each other.  Pixels no Gaussian covers come back from the
    rasteriser as zero; they are kept out of the range and land at its near end
    rather than collapsing the scale for everything else.
    """
    usable = depth[torch.isfinite(depth) & (depth > 0)]
    if usable.numel() == 0:
        return depth.new_zeros((*depth.shape[:-2], 3, *depth.shape[-2:]))
    # `quantile` refuses tensors beyond 2**24 elements, hence the slice; it is
    # the bound the video path has always used.
    sample = usable.flatten()[:16_000_000]
    near = sample.quantile(0.01).log()
    far = sample.quantile(0.99).log()
    scaled = 1 - (depth.clamp(min=1e-8).log() - near) / (far - near).clamp(min=1e-6)
    return apply_color_map_to_image(
        torch.nan_to_num(scaled, nan=0.0).clip(min=0, max=1), "turbo"
    )


_ENCODER_DDP_EXTREMA = (
    ("ddp_max_initial_raw_num_voxels", "initial_raw_num_voxels", "max"),
    ("ddp_max_raw_num_voxels", "raw_num_voxels", "max"),
    ("ddp_max_selected_num_voxels", "selected_num_voxels", "max"),
    (
        "ddp_max_natural_voxel_to_pixel_ratio",
        "natural_voxel_to_pixel_ratio",
        "max",
    ),
    (
        "ddp_min_natural_voxel_to_pixel_ratio",
        "natural_voxel_to_pixel_ratio",
        "min",
    ),
    ("ddp_min_sparse_voxel_keep_ratio", "sparse_voxel_keep_ratio", "min"),
    (
        "ddp_min_surface_representative_unique_ratio",
        "surface_representative_unique_ratio",
        "min",
    ),
    (
        "ddp_max_surface_representative_duplicate_ratio",
        "surface_representative_duplicate_ratio",
        "max",
    ),
    ("ddp_max_emergency_cap_hit", "emergency_cap_hit", "max"),
    (
        "ddp_max_surface_voxel_resolution",
        "surface_voxel_resolution",
        "max",
    ),
    (
        "ddp_max_surface_requantization_ceiling",
        "surface_requantization_ceiling",
        "max",
    ),
    (
        "ddp_max_surface_requantization_steps",
        "surface_requantization_steps",
        "max",
    ),
    (
        "ddp_min_surface_requantization_target_satisfied",
        "surface_requantization_target_satisfied",
        "min",
    ),
    (
        "ddp_max_surface_requantization_saturated",
        "surface_requantization_saturated",
        "max",
    ),
    (
        "ddp_max_surface_refinement_steps",
        "surface_refinement_steps",
        "max",
    ),
    (
        "ddp_min_surface_refinement_target_satisfied",
        "surface_refinement_target_satisfied",
        "min",
    ),
    (
        "ddp_max_surface_refinement_saturated",
        "surface_refinement_saturated",
        "max",
    ),
    (
        "ddp_max_surface_merge_unhealthy",
        "surface_merge_unhealthy",
        "max",
    ),
    (
        "ddp_min_surface_merge_loss_valid",
        "surface_merge_loss_valid",
        "min",
    ),
    ("ddp_max_metric_scale", "metric_scale_max", "max"),
    ("ddp_max_baseline_degenerate", "baseline_degenerate", "max"),
    ("ddp_max_sim3_center_rmse", "sim3_center_rmse", "max"),
    (
        "ddp_max_sim3_rotation_error_degrees",
        "sim3_rotation_error_degrees",
        "max",
    ),
    (
        "ddp_max_depth_near_clamp_fraction",
        "depth_near_clamp_fraction",
        "max",
    ),
    (
        "ddp_max_depth_far_clamp_fraction",
        "depth_far_clamp_fraction",
        "max",
    ),
    # `depth_nonfinite_fraction` has existed since the arm started and was
    # never reduced, so it reported rank 0 and only rank 0.  It read 0.0 on
    # every one of the LP960 run's 104,708 rows while rank 4 died twice of a
    # non-finite world point.  A rank-0 denominator on an eight-rank fleet is
    # not a measurement of the fleet; these three make it one.
    (
        "ddp_max_depth_nonfinite_fraction",
        "depth_nonfinite_fraction",
        "max",
    ),
    (
        "ddp_max_surface_nonfinite_point_fraction",
        "surface_nonfinite_point_fraction",
        "max",
    ),
    (
        "ddp_max_surface_nonfinite_point_count",
        "surface_nonfinite_point_count",
        "max",
    ),
    ("ddp_min_vggt_geometry_valid", "vggt_geometry_valid", "min"),
    (
        "ddp_max_training_cursor_fallback_attempt",
        "training_cursor_fallback_attempt",
        "max",
    ),
    (
        "ddp_max_gaussian_scale_to_voxel_max",
        "gaussian_scale_to_voxel_max",
        "max",
    ),
    (
        "ddp_max_gaussian_scale_upper_saturation_fraction",
        "gaussian_scale_upper_saturation_fraction",
        "max",
    ),
    (
        "ddp_max_gaussian_aspect_ratio_max",
        "gaussian_aspect_ratio_max",
        "max",
    ),
    ("ddp_max_gaussian_opacity_max", "gaussian_opacity_max", "max"),
    (
        "ddp_max_gaussian_opacity_upper_saturation_fraction",
        "gaussian_opacity_upper_saturation_fraction",
        "max",
    ),
    (
        "ddp_min_gaussian_raw_rotation_norm_min",
        "gaussian_raw_rotation_norm_min",
        "min",
    ),
    (
        "ddp_max_gaussian_offset_to_voxel_max",
        "gaussian_offset_to_voxel_max",
        "max",
    ),
    (
        "ddp_max_gaussian_offset_upper_saturation_fraction",
        "gaussian_offset_upper_saturation_fraction",
        "max",
    ),
    (
        "ddp_max_gaussian_nonfinite_fraction",
        "gaussian_nonfinite_fraction",
        "max",
    ),
)


def reduce_stats_across_ranks(
    stats: dict[str, Tensor],
    reductions: tuple[tuple[str, str, str], ...],
) -> dict[str, Tensor]:
    """Return detached rank extrema without changing the source statistics."""
    reduced_stats: dict[str, Tensor] = {}
    grouped: dict[str, list[tuple[str, Tensor]]] = {"max": [], "min": []}
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    for output_name, source_name, reduction in reductions:
        if reduction not in grouped:
            raise ValueError(f"Unsupported distributed reduction: {reduction}")
        if source_name not in stats:
            continue
        value = stats[source_name]
        if not isinstance(value, Tensor):
            raise TypeError(f"Statistic {source_name} must be a torch.Tensor")
        value = value.detach().float()
        if value.numel() == 0:
            raise ValueError(f"Statistic {source_name} must not be empty")
        local_extreme = value.amax() if reduction == "max" else value.amin()
        if distributed:
            # Make a non-finite value dominate the reduction so an error on any
            # rank cannot be hidden by a finite value on rank zero.
            sentinel = float("inf") if reduction == "max" else float("-inf")
            local_extreme = torch.where(
                torch.isfinite(local_extreme),
                local_extreme,
                local_extreme.new_tensor(sentinel),
            )
        grouped[reduction].append((output_name, local_extreme))

    for reduction, named_values in grouped.items():
        if not named_values:
            continue
        devices = {value.device for _, value in named_values}
        if len(devices) != 1:
            raise ValueError(
                "Statistics in one distributed reduction must share a device"
            )
        values = torch.stack([value for _, value in named_values])
        if distributed:
            operation = (
                torch.distributed.ReduceOp.MAX
                if reduction == "max"
                else torch.distributed.ReduceOp.MIN
            )
            torch.distributed.all_reduce(values, op=operation)
        for index, (output_name, _) in enumerate(named_values):
            reduced_stats[output_name] = values[index]
    return reduced_stats


def reduce_encoder_stats_across_ranks(
    encoder_stats: dict[str, Tensor],
) -> dict[str, Tensor]:
    return reduce_stats_across_ranks(encoder_stats, _ENCODER_DDP_EXTREMA)


# Every entry point through which this process could start a collective.  The
# guard below swaps all of them out at once, so a new one added to torch would
# be missed -- which is why the guard is a second line of defence and the first
# is that `_training_step` calls no reduction at all.
_COLLECTIVE_ENTRY_POINTS = (
    "all_gather",
    "all_gather_into_tensor",
    "all_gather_object",
    "all_reduce",
    "all_to_all",
    "all_to_all_single",
    "barrier",
    "broadcast",
    "broadcast_object_list",
    "gather",
    "gather_object",
    "monitored_barrier",
    "reduce",
    "reduce_scatter",
    "reduce_scatter_tensor",
    "scatter",
    "scatter_object_list",
)


@contextmanager
def refuse_collectives(region: str) -> Iterator[None]:
    """Refuse, loudly, any collective started inside an interruptible region.

    A rank that runs out of memory abandons its step wherever the allocator
    refused it.  Every rank must therefore have started the SAME number of
    collectives by the time they vote on whether to skip, because NCCL matches
    calls by their order on the communicator and by nothing else.  One
    reduction inside the interruptible region breaks that: the failing rank
    skips it, its vote pairs against the healthy ranks' reduction instead, and
    from there every collective in the job is off by one.

    That is not a theory.  The fourth attempt at the 150k delivery arm skipped
    step 227 exactly as designed, printed the skip, and then all eight cards sat
    at 100 per cent for fifteen minutes with the log frozen, because
    `_training_step` held two reductions -- the valid-rank count and the encoder
    statistics -- that the failing rank never reached.  A deadlock leaves no
    traceback and no exit code, so it is worth a lot to turn it into a sentence.
    """

    if not (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    ):
        yield
        return

    def _refusal(name: str):
        def _refuse(*_args: Any, **_kwargs: Any):
            raise RuntimeError(
                f"{region} started torch.distributed.{name}. Nothing inside "
                "that region may talk to the other ranks: it can be abandoned "
                "part-way by a rank that runs out of memory, and the ranks that "
                "were not abandoned would then be one collective ahead forever. "
                "Move the reduction to after the ranks have voted on the step."
            )

        return _refuse

    saved: dict[str, Any] = {}
    for name in _COLLECTIVE_ENTRY_POINTS:
        original = getattr(torch.distributed, name, None)
        if original is None:
            continue
        saved[name] = original
        setattr(torch.distributed, name, _refusal(name))
    try:
        yield
    finally:
        for name, original in saved.items():
            setattr(torch.distributed, name, original)


@dataclass
class LocalTrainingStepResult:
    """One rank's step, computed but not yet reduced with the other ranks.

    Splitting the step here is what makes the out-of-memory skip safe: nothing
    on this side of the split talks to another rank, so a rank that dies in the
    middle of it has started exactly as many collectives as a rank that
    finished, namely none.  See `refuse_collectives`.
    """

    total_loss: Tensor
    encoder_stats: dict[str, Tensor] = field(default_factory=dict)
    near: float = 0.0
    far: float = 0.0
    scene: list[str] = field(default_factory=list)
    context_index: list = field(default_factory=list)


def _read_binary_loss_validity(
    encoder_stats: dict[str, Tensor],
    stat_name: str,
    *,
    required: bool,
) -> Tensor | None:
    if stat_name not in encoder_stats:
        if required:
            raise KeyError(
                "mask_invalid_vggt_geometry requires encoder statistic "
                f"{stat_name!r}"
            )
        return None

    validity = encoder_stats[stat_name]
    if not isinstance(validity, Tensor):
        raise TypeError(f"Statistic {stat_name} must be a torch.Tensor")
    detached_validity = validity.detach().float()
    if detached_validity.numel() == 0:
        raise ValueError(f"Statistic {stat_name} must not be empty")
    if not bool(torch.isfinite(detached_validity).all()):
        raise ValueError(f"Statistic {stat_name} must be finite")
    if not bool(((detached_validity == 0) | (detached_validity == 1)).all()):
        raise ValueError(f"Statistic {stat_name} must contain only 0 or 1")
    return detached_validity.amin()


def _mask_loss_for_local_validity(total_loss: Tensor, local_valid: Tensor) -> Tensor:
    return torch.where(
        local_valid.bool(),
        total_loss,
        torch.zeros_like(total_loss),
    )


def mask_loss_for_invalid_vggt_geometry(
    total_loss: Tensor,
    encoder_stats: dict[str, Tensor],
    *,
    enabled: bool,
) -> tuple[Tensor, Tensor | None]:
    """Zero invalid local losses while retaining their autograd/DDP graph."""
    if not enabled:
        return total_loss, None

    stat_name = "vggt_geometry_valid"
    local_valid = _read_binary_loss_validity(
        encoder_stats,
        stat_name,
        required=True,
    )
    assert local_valid is not None
    return _mask_loss_for_local_validity(total_loss, local_valid), local_valid


def mask_loss_for_invalid_surface_merge(
    total_loss: Tensor,
    encoder_stats: dict[str, Tensor],
) -> tuple[Tensor, Tensor | None]:
    """Apply the encoder's strict surface-health decision without DDP graph loss.

    Encoders that do not report surface health retain their previous behavior.
    VolSplat reports an all-one validity tensor in observational/non-strict mode.
    """
    stat_name = "surface_merge_loss_valid"
    local_valid = _read_binary_loss_validity(
        encoder_stats,
        stat_name,
        required=False,
    )
    if local_valid is None:
        return total_loss, None
    return _mask_loss_for_local_validity(total_loss, local_valid), local_valid


@dataclass(frozen=True)
class LossRankValidity:
    local_vggt_geometry_valid: Tensor | None
    local_surface_merge_valid: Tensor | None
    local_valid: Tensor
    valid_rank_count: Tensor
    invalid_rank_count: Tensor
    scale: Tensor


def mask_and_normalize_loss_for_valid_ranks(
    total_loss: Tensor,
    encoder_stats: dict[str, Tensor],
    *,
    mask_invalid_vggt_geometry: bool,
) -> tuple[Tensor, LossRankValidity | None]:
    """Mask invalid local loss and undo DDP dilution from invalid ranks.

    DDP averages gradients over every rank. Scaling valid local losses by
    ``world_size / valid_rank_count`` makes that average equal the mean over
    only valid ranks. Geometry and surface validity are combined before the
    single count reduction so a rank can contribute at most once.
    """
    local_geometry_valid = None
    if mask_invalid_vggt_geometry:
        local_geometry_valid = _read_binary_loss_validity(
            encoder_stats,
            "vggt_geometry_valid",
            required=True,
        )
    local_surface_merge_valid = _read_binary_loss_validity(
        encoder_stats,
        "surface_merge_loss_valid",
        required=False,
    )

    local_validities = [
        validity
        for validity in (
            local_geometry_valid,
            local_surface_merge_valid,
        )
        if validity is not None
    ]
    if not local_validities:
        return total_loss, None
    devices = {validity.device for validity in local_validities}
    if len(devices) != 1:
        raise ValueError("Loss validity statistics must share a device")

    local_valid = torch.stack(local_validities).amin()
    masked_loss = _mask_loss_for_local_validity(total_loss, local_valid)
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    valid_rank_count = local_valid.clone()
    if distributed:
        world_size = torch.distributed.get_world_size()
        torch.distributed.all_reduce(
            valid_rank_count,
            op=torch.distributed.ReduceOp.SUM,
        )
    else:
        world_size = 1
    if world_size <= 0:
        raise RuntimeError(f"Distributed world size must be positive, got {world_size}")

    world_size_tensor = local_valid.new_tensor(float(world_size))
    invalid_rank_count = world_size_tensor - valid_rank_count
    scale = torch.where(
        valid_rank_count > 0,
        world_size_tensor / valid_rank_count.clamp_min(1),
        torch.zeros_like(valid_rank_count),
    )
    normalized_loss = masked_loss * scale
    return normalized_loss, LossRankValidity(
        local_vggt_geometry_valid=local_geometry_valid,
        local_surface_merge_valid=local_surface_merge_valid,
        local_valid=local_valid,
        valid_rank_count=valid_rank_count,
        invalid_rank_count=invalid_rank_count,
        scale=scale,
    )


def fixed_eval_metric_name(
    protocol_tag: str | None,
    score_tag: str,
    method_tag: str,
) -> str:
    """Keep legacy metric keys while making sweep metrics unambiguous."""
    if protocol_tag is None:
        return f"test/{score_tag}"
    return f"test/{protocol_tag}/{score_tag}_{method_tag}"


def fixed_eval_validation_ordinal(
    *,
    global_step: int,
    val_check_interval: int | float | None,
    check_val_every_n_epoch: int | None,
    fallback_ordinal: int,
) -> int:
    """Return a restart-stable ordinal for step-based validation schedules."""
    uses_integer_step_interval = (
        isinstance(val_check_interval, int)
        and not isinstance(val_check_interval, bool)
        and val_check_interval > 0
        and check_val_every_n_epoch is None
    )
    if (
        uses_integer_step_interval
        and global_step > 0
        and global_step % val_check_interval == 0
    ):
        return global_step // val_check_interval
    return fallback_ordinal


def should_run_fixed_evaluation(
    *,
    global_step: int,
    every_n_val: int,
    val_check_interval: int | float | None,
    check_val_every_n_epoch: int | None,
    fallback_ordinal: int,
) -> bool:
    if every_n_val <= 0:
        return False
    validation_ordinal = fixed_eval_validation_ordinal(
        global_step=global_step,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=check_val_every_n_epoch,
        fallback_ordinal=fallback_ordinal,
    )
    return validation_ordinal > 0 and validation_ordinal % every_n_val == 0


@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    lr_vggt: float
    weight_decay: float
    foreach: Optional[bool]
    total_steps: Optional[int] = None
    # AdamW's moment decays.  DA3's GS training sets (0.9, 0.95); torch's own
    # default second moment is 0.999, which is what every arm sealed before
    # 2026-08-22 trained under.  A list rather than a tuple because dacite is
    # not configured to cast one into the other.
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    # Where the cosine tail lands, as a fraction of the peak learning rate.
    # None keeps OneCycleLR's own floor, max_lr / 2.5e5, which is close enough
    # to zero that the last stretch of a 150k run barely moves.  DA3 floors its
    # cosine at 0.1 * lr instead.
    final_lr_ratio: Optional[float] = None
    lr_stem: Optional[float] = None


@dataclass
class TestCfg:
    output_path: Path
    compute_scores: bool
    save_image: bool
    save_video: bool
    eval_time_skip_steps: int
    save_gt_image: bool
    save_input_images: bool
    save_depth: bool
    save_depth_concat_img: bool
    save_depth_npy: bool
    save_gaussian: bool
    render_chunk_size: int | None
    stablize_camera: bool
    stab_camera_kernel: int
    lpips_metric_max_dim: int


@dataclass
class FixedEvalProtocolCfg:
    tag: str
    index_path: Path
    image_shape: list[int]
    num_context_views: int
    num_target_views: int
    enforce_strict_protocol: bool = True


@dataclass
class TrainCfg:
    depth_mode: DepthRenderingMode | None
    extended_visualization: bool
    print_log_every_n_steps: int
    eval_model_every_n_val: int
    eval_data_length: int
    fixed_eval_index_path: Path | None
    fixed_eval_strict_protocol: bool
    eval_deterministic: bool
    eval_time_skip_steps: int
    eval_save_model: bool
    l1_loss: bool
    intermediate_loss_weight: float
    no_viz_video: bool
    viz_depth: bool
    forward_depth_only: bool
    train_ignore_large_loss: float
    no_log_projections: bool
    mask_invalid_vggt_geometry: bool
    validation_lpips_metric_max_dim: int
    fixed_eval_image_shape: list[int] | None = None
    fixed_eval_num_target_views: int | None = None
    fixed_eval_protocols: list[FixedEvalProtocolCfg] | None = None
    # How many validation scenes per pass leave images and videos on disk.
    # Before the logger stopped overwriting itself this number was effectively
    # one, whatever the loader served last; unbounded is not the fix, because a
    # ctx32 comparison image is a 512x960 tile per view and a wobble video is
    # 60 rendered frames.  Metrics are untouched by this: it gates only what is
    # drawn, never what is measured.  0 means no cap.
    viz_max_scenes: int = 4
    # Off by default so every recipe sealed before this key existed still fails
    # exactly where it used to (17.8.8).  See `training_step` for what turning
    # it on costs and for why the consecutive limit is not optional.
    skip_out_of_memory_steps: bool = False
    max_consecutive_out_of_memory_skips: int = 20
    # DA3's `training.gc_interval`.  0 leaves Python's cyclic collector alone,
    # which is what every arm sealed before 2026-08-22 ran under.  A positive
    # number disables it and collects on that step interval instead; see
    # `PeriodicGarbageCollection` in `src/main.py`.
    gc_interval: int = 0
    # Whether that same cadence also hands the caching allocator's free blocks
    # back to the driver, and does the same at both validation boundaries, which
    # is where DA3 puts it (`da3/utils/memory.py`, `run_da3_gs.py:598-618`).
    # Nothing sealed before 2026-08-22 is affected by the default being on:
    # `gc_interval` is 0 everywhere else, so the callback that reads this key is
    # not even constructed.  Turn it off to time the collector by itself, since
    # `empty_cache` synchronises the device and the two costs are otherwise
    # measured together.
    gc_trim_cuda_cache: bool = True
    # A forward peak above this many GiB makes the step skip itself before the
    # backward runs.  0.0 disables the gate, so every recipe sealed before this
    # key existed keeps its exact behaviour.
    #
    # "THE BACKWARD LIGHTNING CANNOT CATCH" is what this comment used to say,
    # and it was true of an unmodified DDP backward for the reason in
    # `backward` below.  It is no longer true: `skip_out_of_memory_backward` is
    # the wrap, and these gates now buy margin rather than being the only line.
    #
    # THIS GATE DID NOT HOLD and the delivery arm sets it to 0.0.  It was
    # calibrated on the claim that the backward adds at most 3.74 GiB to the
    # forward peak, which is true of every step that survived its backward and
    # says nothing about the steps that did not.  With this gate at 68.0 the arm
    # died in the backward at step 7164 without the gate firing once; that
    # step's own delta was at least 10.91 GiB.  Report 20.326.2 has the
    # arithmetic.  Prefer `out_of_memory_backward_headroom_gib` below, which
    # measures the quantity the card actually refuses on.
    out_of_memory_forward_peak_ceiling_gib: float = 0.0
    # The gate that replaces it.  After a forward that fit, ask how much memory
    # is still reachable on this card -- driver-free plus the caching
    # allocator's own reserved-but-unallocated slack, which is memory PyTorch
    # can hand out without going back to the driver -- and skip the step if it
    # is under this many GiB.  0.0 disables it.
    #
    # WHY THIS QUANTITY AND NOT THE PEAK.  A ceiling on the forward peak is a
    # statement about how big this step is; headroom is a statement about how
    # much room the backward has left, which is what `cudaMalloc` refuses on.
    # The two differ most exactly where it matters: at the fatal step rank 3
    # held 74.48 GiB allocated with 953 MiB of slack, so the peak-based gate saw
    # a step below its ceiling while the headroom-based gate would have seen a
    # card with nothing left.  It is also insensitive to the foreign process and
    # to the CUDA context, neither of which appears in `max_memory_allocated`.
    #
    # IT IS STILL A HEURISTIC.  Nothing here predicts the backward's true
    # demand; the gate buys margin, and the margin has to be set from measured
    # headroom (`stats/ddp_min_usable_headroom_after_forward_gib`) rather than
    # guessed, because too large a value skips good steps and too small a value
    # is the gate that already failed.
    out_of_memory_backward_headroom_gib: float = 0.0
    # Catch the backward's own out-of-memory instead of only trying to predict
    # it.  Off by default so every recipe sealed before this key existed keeps
    # its exact behaviour, including the gradient all-reduce being DDP's.
    #
    # THIS IS THE ONE THAT WAS ACTUALLY KILLING THE ARM.  Both deaths -- steps
    # 7195 and 7164 -- were `torch.OutOfMemoryError` raised inside
    # `Variable._execution_engine.run_backward`, where `training_step`'s
    # `try` structurally cannot reach.  Step 7136 is often listed beside them
    # and does not belong there: the forward guard caught it, the arm ran 28
    # more steps and then died at 7164.  Both gates above are predictions made
    # before the backward runs, and a prediction that is wrong once in six
    # thousand steps still ends an eleven-day arm.  See `backward`.
    skip_out_of_memory_backward: bool = False


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass


class ModelWrapper(LightningModule):
    encoder: nn.Module
    encoder_visualizer: Optional[EncoderVisualizer]
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None
    eval_data_cfg: Optional[DatasetCfg | None]
    eval_data_cfgs: list[tuple[str | None, DatasetCfg]]

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        encoder_visualizer: Optional[EncoderVisualizer],
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
        eval_data_cfg: Optional[DatasetCfg | None] = None,
        eval_data_cfgs: Optional[list[tuple[str, DatasetCfg]]] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        # Counted rather than inferred: the running total goes into the log so
        # that "this arm skipped nothing" and "this arm was never asked" cannot
        # look the same afterwards.  See `training_step`.
        self._out_of_memory_skips = 0
        self._consecutive_out_of_memory_skips = 0
        self._out_of_memory_refusals = 0
        self._nonfinite_loss_skips = 0
        self._backward_out_of_memory_skips = 0
        # The scatter depth student's covered-pixel fraction, or None when this
        # step produced no student or produced it by rendering.  Set in
        # `_context_depth_pair` and logged beside `stats/loss_depth_skipped`.
        self._context_depth_coverage = None
        # Read by `on_after_backward`, which runs on skipped steps too and
        # asserts that every trainable module received a gradient.  See there.
        self._this_step_was_skipped = False
        # This step's reading of `_usable_headroom_gib`, carried from
        # `training_step` to `_log_peak_memory_after_backward` so the two do not
        # have to read the card twice.  `None` before the first step, and
        # infinite off the GPU, so the memory series simply does not appear
        # rather than appearing full of a sentinel.
        self._headroom_after_forward_gib: float | None = None
        self.eval_data_cfg = eval_data_cfg
        if eval_data_cfgs is not None and eval_data_cfg is not None:
            raise ValueError(
                "Specify either eval_data_cfg or eval_data_cfgs, not both"
            )
        if eval_data_cfgs is None:
            self.eval_data_cfgs = (
                [] if eval_data_cfg is None else [(None, eval_data_cfg)]
            )
        else:
            tags = [tag for tag, _ in eval_data_cfgs]
            if len(tags) != len(set(tags)):
                raise ValueError(f"Fixed evaluation tags must be unique: {tags}")
            self.eval_data_cfgs = list(eval_data_cfgs)

        # Set up the model.
        self.encoder = encoder
        self.encoder_visualizer = encoder_visualizer
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        # This is used for testing.
        self.benchmarker = Benchmarker()
        self.eval_cnt = 0

        if self.test_cfg.compute_scores:
            self.test_step_outputs = {}
            self.time_skip_steps_dict = {"encoder": 0, "decoder": 0}

            # Add statistics tracking for memory, inference time, and Gaussian points
            self.inference_stats = {
                'memory_allocated': [],
                'memory_reserved': [],
                'inference_times': [],
                'gaussian_counts': [],
                'step_count': 0
            }

    def _depth_distillation_loss(self):
        """The depth loss, if this run configured one."""

        for loss_fn in self.losses:
            if loss_fn.name == "depth":
                return loss_fn
        return None

    def _context_depth_pair(self, gaussians, batch, encoder_output, frontend_depth):
        """Student and teacher context depth for the distillation loss.

        The teacher is the frozen frontend's own depth for the context images,
        which it has already produced by the time this is called -- so the
        teacher side is free.  The student is not, and `loss.depth.student`
        chooses which way it is paid for: `render` rasterises the Gaussians into
        each context camera and `max_supervised_views` caps how many; `scatter`
        projects the centres and takes a min over z, cheaply enough that the cap
        goes back to 0 and every context view is supervised, as DA3's does.

        The cameras are the ones the Gaussians were unprojected with, not the
        dataset's.  Under `predicted_camera_sim3` those are different objects
        (report 20.87), and rendering into the dataset cameras would put the
        student in a frame the geometry is not in while the teacher stayed in
        the frame it is -- the loss would then be measuring the pose error.

        Returns `(None, None)` whenever nothing is owed, so a run without the
        loss, or one still inside its warm-up, pays for no render at all.
        """

        loss_fn = self._depth_distillation_loss()
        self._context_depth_coverage = None
        if loss_fn is None or not loss_fn.is_active(self.global_step):
            return None, None
        if frontend_depth is None:
            raise RuntimeError(
                "loss.depth needs the frontend's context depth as its teacher, "
                "but the encoder returned none.  Set the encoder's "
                "`return_depth: true`, or remove the depth loss."
            )

        teacher = frontend_depth.detach()
        b, v = teacher.shape[:2]
        image_shape = tuple(int(size) for size in teacher.shape[-2:])

        if gaussians.means.size(0) != b:
            raise RuntimeError(
                "loss.depth renders the context views from the batch's own "
                f"Gaussians, but got {gaussians.means.size(0)} Gaussian scenes "
                f"for {b} context scenes.  Intermediate-depth supervision "
                "stacks several sets of Gaussians on that axis and this loss "
                "does not know which one to render."
            )

        extrinsics = encoder_output.get("projection_extrinsics") if isinstance(
            encoder_output, dict
        ) else None
        intrinsics = encoder_output.get("projection_intrinsics") if isinstance(
            encoder_output, dict
        ) else None
        if extrinsics is None:
            extrinsics = batch["context"]["extrinsics"]
        if intrinsics is None:
            intrinsics = batch["context"]["intrinsics"]

        views = loss_fn.select_views(v)
        if len(views) < v:
            picked = torch.tensor(views, device=teacher.device, dtype=torch.long)
            teacher = teacher.index_select(1, picked)
            extrinsics = extrinsics.index_select(1, picked.to(extrinsics.device))
            intrinsics = intrinsics.index_select(1, picked.to(intrinsics.device))

        near = batch["context"]["near"]
        far = batch["context"]["far"]
        if len(views) < v:
            picked = torch.tensor(views, device=near.device, dtype=torch.long)
            near = near.index_select(1, picked)
            far = far.index_select(1, picked)

        activation_checkpoint = self.training and bool(
            getattr(self.decoder.cfg, "render_activation_checkpoint", False)
        )

        if getattr(loss_fn.cfg, "student", "render") == "scatter":
            downsample = int(getattr(loss_fn.cfg, "student_downsample", 1))
            student, coverage = nearest_gaussian_depth(
                gaussians.means,
                extrinsics,
                intrinsics,
                image_shape,
                opacities=gaussians.opacities,
                opacity_floor=float(
                    getattr(loss_fn.cfg, "student_opacity_floor", 0.0)
                ),
                downsample=downsample,
                activation_checkpoint=activation_checkpoint,
            )
            # The teacher moves onto the student's grid, not the other way
            # round: upsampling the student would invent depths for pixels no
            # centre reached, which is the one thing the valid mask exists to
            # keep out of the loss.
            teacher = subsample_teacher(teacher, downsample)
            self._context_depth_coverage = float(coverage.detach())
            return student, teacher

        student = self.decoder.render_depth(
            gaussians,
            extrinsics,
            intrinsics,
            near,
            far,
            image_shape,
            mode="depth",
            activation_checkpoint=activation_checkpoint,
        )
        return student, teacher

    def _render_target_cameras(self, batch, encoder_output):
        """Which cameras the render uses, and where they came from (20.87).

        Sealed behaviour, and the default: the dataset's target cameras.  With
        JP on, the target cameras are the frozen frontend's own, produced by a
        joint pass over context and target and shifted into the frame the
        Gaussians were unprojected in -- so both ends of the render come from
        one estimator instead of one coming from the dataset.  The returned
        statistics are diagnostics only; nothing downstream branches on them.
        """

        if not getattr(self.encoder, "joint_pose_target_alignment_enabled", False):
            return batch["target"]["extrinsics"], batch["target"]["intrinsics"], {}
        if not isinstance(encoder_output, dict) or (
            encoder_output.get("projection_extrinsics") is None
        ):
            raise RuntimeError(
                "joint_pose_target_alignment needs the encoder's projection "
                "cameras; this encoder returned none.  Aligning to the dataset "
                "cameras instead would silently render in the wrong frame."
            )
        return self.encoder.align_target_cameras(
            batch["context"],
            batch["target"],
            encoder_output["projection_extrinsics"],
        )

    def on_train_batch_start(self, batch, batch_idx) -> None:
        """Take DDP's reducer out of the backward, BEFORE the forward runs.

        THIS IS THE ORDERING THE WHOLE BACKWARD SKIP DEPENDS ON, and getting it
        wrong is not visible in a diff.  `DistributedDataParallel` decides
        whether the backward will all-reduce at the moment the module's forward
        RETURNS: `_post_forward` reads `require_backward_grad_sync` and, if it
        is still true, calls `reducer.prepare_for_backward(...)`, which arms the
        autograd hooks.  `no_sync()` is that flag, cleared for the duration of a
        context and put back afterwards.  Entering it around `loss.backward()`
        alone -- which is what `backward` below did, and what its comment
        claimed was enough -- therefore changes nothing whatever: the hooks were
        armed when `training_step` returned, and every bucket all-reduces during
        the backward exactly as before.

        The three-loss 150k arm hung at step 10 on 2026-08-22 because of it.
        Rank 7 ran out of memory in its backward, caught it, freed its memory
        and called the vote; the other seven had already issued bucket
        all-reduces that rank 7 would now never join, so their streams could not
        drain, and each of them blocked in `cudaStreamSynchronize` on the
        four-byte host-to-device copy that builds the vote's own flag tensor.
        Eight cards at 100 per cent, no log line, no traceback, no timeout.
        `tests/test_ddp_backward_no_sync.py` runs the three orderings on two
        real gloo ranks and shows which one DDP actually reads.

        SO THE FLAG IS CLEARED HERE, before the forward, and left cleared.
        `_all_reduce_gradients` then averages every trainable gradient by hand
        after the vote, so the arithmetic is unchanged -- averaging an already
        averaged gradient returns it -- and the communication has moved out of
        the graph, which is the property the skip needs.

        WHAT IT ALSO TURNS OFF, stated rather than discovered later: with the
        flag down DDP stops broadcasting module buffers from rank 0 each
        forward, so the sparse trunk's batch-norm running statistics are now
        each rank's own instead of rank 0's copied everywhere.  The saved
        checkpoint keeps rank 0's, which is an estimate over a random eighth of
        the batches rather than all of them, and that is the same estimate a
        single-card run of this recipe would produce.  Gradients, which are what
        the weights move on, are still averaged over all eight.

        Gated on the same key as the backward skip, so an arm that does not use
        the skip keeps ordinary DDP and nothing sealed before 2026-08-22 moves.
        """

        if not self.train_cfg.skip_out_of_memory_backward:
            return
        self._keep_gradients_local_from_now_on()

    def _keep_gradients_local_from_now_on(self) -> bool:
        """Clear `require_backward_grad_sync`, and say whether there was one.

        `self._trainer` and not `self.trainer` for the reason spelled out in
        `_gradients_kept_local`: the public property raises rather than
        returning `None`, and `getattr`'s default does not catch that.
        """

        module = getattr(getattr(self, "_trainer", None), "strategy", None)
        module = getattr(module, "model", None)
        if not hasattr(module, "require_backward_grad_sync"):
            return False
        module.require_backward_grad_sync = False
        return True

    def training_step(self, batch, batch_idx):
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 42 * (1024 ** 3):
            torch.cuda.empty_cache()
        """Run one step, and optionally survive a scene that will not fit.

        The 150k delivery arm died on 2026-08-21 at step 188, inside the
        Gaussian head's first MinkowskiEngine convolution, on a raw
        `cudaMalloc` that PyTorch's caching allocator neither owns nor can
        release into (report 20.320.4).  One scene in roughly fifteen hundred
        sample-steps fails that way, which is often enough that a run
        checkpointing every 1000 steps never reaches its first checkpoint.
        Restarting around the failure does not work; the step has to survive it.

        Surviving means every rank skips the same batch.  A rank that raised
        inside its forward never armed DDP's reducer, while a rank that
        finished did, so the two are in different states and only a collective
        can put them back together.  `scripts/probe_ddp_skip_after_forward.py`
        measures that torch tolerates this: after the skip, the next ordinary
        step runs and its gradients are still identical across ranks.

        WHAT A SKIPPED STEP RETURNS, AND WHY IT IS NOT `None`.  Returning `None`
        is Lightning's documented way to skip a step and it is exactly what the
        first attempt at this fix did.  Under DDP Lightning refuses it --
        "Skipping the `training_step` by returning None in distributed training
        is not supported" (`loops/optimization/automatic.py`) -- and the run
        died at step 227 on the first skip, three lines after printing that the
        skip had worked.  So a skipped step returns a zero scalar that requires
        grad and is attached to nothing.  Lightning backwards it, that backward
        reaches no parameter, so no DDP gradient hook fires and the reducer sees
        exactly what it saw in the probe: a forward with no backward.  Lightning
        zeroes the gradients just before that backward and `set_to_none` is the
        torch 2 default, so every `p.grad` is `None` when AdamW runs, and AdamW
        skips parameters whose grad is `None`.  Nothing moves: no weight, no
        momentum, no Adam step counter, no weight decay.

        WHAT IT COSTS, since it is not free.  A skipped batch is a sample the
        model never sees, and the samples that fail are the largest scenes at
        the widest context counts, so the skipping is biased rather than
        random.  Every skip is therefore counted and printed rather than
        swallowed, and `stats/out_of_memory_skipped_steps` carries the running
        total into the run's own log.

        WHY THE CONSECUTIVE LIMIT IS NOT OPTIONAL.  A recipe that does not fit
        at all would skip every step, hold eight cards for days, log a falling
        nothing and produce a checkpoint whose weights never moved.  That is
        strictly worse than the crash this replaces.  Past
        `max_consecutive_out_of_memory_skips` in a row the step stops
        pretending and raises.

        WHAT ELSE HAS TO KNOW.  `on_after_backward` runs after the fake backward
        as it does after a real one, and it raises when a trainable module
        received no gradient -- which on a skipped step is true by construction.
        That is what killed the third attempt at step 227, three lines after the
        skip printed.  So the skip is recorded on `_this_step_was_skipped` and
        that hook reads it; see there.

        WHERE THE STEP IS CUT IN TWO, AND WHY IT HAS TO BE.  The fourth attempt
        skipped step 227 exactly as designed and then hung: eight cards at 100
        per cent, no log line, no traceback, for as long as it was left alone.
        `_training_step` held two reductions, the valid-rank count and the
        encoder statistics, and the rank that ran out of memory reached neither
        of them.  NCCL pairs collectives by their order on the communicator, so
        that rank's vote below paired against the healthy ranks' first
        reduction, and every collective after it was off by one.  The step is
        now cut in two at exactly the place the ranks vote: `_training_step`
        computes this rank's loss and talks to nobody, `refuse_collectives`
        makes that a rule rather than a habit, and every reduction lives in
        `_reduce_and_log_training_step` on the far side of the vote.

        WHY THE FORWARD PEAK IS GATED, AND WHY THE BACKWARD IS NOT WRAPPED.  The
        arm above died again on 2026-08-22 at step 7196, eleven and a half hours
        and thirty-three successful skips in, and this `try` never saw it: the
        traceback runs `optimizer_step` -> closure -> `backward_fn` ->
        `_engine_run_backward`, which is Lightning calling backward long after
        `training_step` returned.  Everything above only ever guarded the
        forward, and the forward is the cheaper half -- backward is where the
        peak is.

        Wrapping the backward instead does not work, and not for a shallow
        reason.  The vote that makes a skip symmetric has already happened by
        then, so a rank failing inside backward cannot call another one: DDP
        fires a gradient all-reduce per bucket as backward walks the graph, so a
        rank that dies partway has already run some of those collectives and not
        the rest, and the communicator is off by an amount no rank can agree on.
        That is the step-227 hang of the fourth attempt, except unrecoverable.

        So the step refuses before it commits.  A rank that refuses votes exactly
        as a rank that really ran out of memory does, and every mechanism below
        is reused unchanged.  What it refuses ON is the part that took two
        attempts.

        THE FIRST ANSWER WAS A CEILING ON THE FORWARD PEAK, AND IT DID NOT HOLD.
        At the vote the forward peak is known -- the encoder resets the peak
        counter at the top of every forward -- and over 7162 healthy steps of the
        arm above the backward added at most 3.74 GiB to it, which put the
        ceiling at 68.  That premise is true and the inference from it is not:
        every step in the sample is a step that survived its backward, so the
        steps that would have shown a bigger delta are precisely the ones that
        died and left no measurement behind.  The threshold was fitted to the
        survivors of the event it was meant to prevent.  Run with it on, the arm
        died in the backward at step 7164 with the refusal counter still at zero
        and that step's own delta at 10.91 GiB or more (report 20.326.2).

        THE SECOND ANSWER ASKS THE CARD, NOT THE STEP.  How much memory is still
        reachable -- driver-free plus the caching allocator's reserved-but-
        unallocated slack, which PyTorch can hand out without asking the driver
        -- is the quantity `cudaMalloc` actually refuses on, and it does not
        depend on estimating the backward at all.  At the fatal step rank 3 held
        74.48 GiB allocated with 953 MiB of slack: the peak gate saw a step under
        its limit, while this one would have seen a card with a gigabyte left.
        It also counts the foreign process and the CUDA context, neither of which
        appears in `max_memory_allocated`.  It is still a heuristic and the
        margin is still a guess until it is measured, which is why the number is
        read unconditionally on every step, including the ones that go on to
        fail: a threshold sampled only where it did not fire is how the last one
        was set.
        """

        self._this_step_was_skipped = False
        if not self.train_cfg.skip_out_of_memory_steps:
            return self._reduce_and_log_training_step(
                self._training_step(batch, batch_idx)
            )

        scene = list(batch["scene"])
        context_count = int(batch["context"]["index"].shape[-1])
        try:
            with refuse_collectives("the forward half of training_step"):
                local_result = self._training_step(batch, batch_idx)
            local_failure = 0
            reason = ""
        # MinkowskiEngine's C++ side raises a plain MemoryError through
        # pybind11 ("std::bad_alloc: cudaErrorMemoryAllocation"); gsplat and
        # torch raise OutOfMemoryError, which is a RuntimeError.  Both are the
        # same event and neither is a subclass of the other.
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            local_result = None
            local_failure = 1
            reason = f"{type(error).__name__}: {error}".split("\n")[0][:200]

        # The forward fit.  Ask whether the backward will, while there is still
        # a vote to join; see the docstring.  Dropping `local_result` here is
        # what frees the graph -- there is no live traceback holding it, unlike
        # the `except` path below.
        local_refusal = 0
        local_nonfinite = 0
        if local_failure == 0:
            # DA3 raises on a non-finite loss and stops the run outright
            # (`run_da3_gs.py`, "loss is nan/inf").  An eleven-day unattended arm
            # cannot afford that, and the vote below is already collective, so a
            # rank whose loss came back NaN joins it exactly as a rank that ran
            # out of memory does and all eight drop the step together.  Doing
            # this before backward is the whole point: a NaN that reaches
            # `loss.backward()` is in the weights by the time anyone sees it.
            if not bool(torch.isfinite(local_result.total_loss)):
                local_result = None
                local_failure = 1
                local_nonfinite = 1
                reason = "loss was not finite before backward"

        if local_failure == 0:
            forward_peak = self._forward_peak_gib()
            ceiling = self.train_cfg.out_of_memory_forward_peak_ceiling_gib
            if ceiling > 0.0 and forward_peak > ceiling:
                local_result = None
                local_failure = 1
                local_refusal = 1
                reason = (
                    f"refused before backward: forward peaked at "
                    f"{forward_peak:.2f} GiB, over the {ceiling:.2f} GiB ceiling"
                )

        # The gate that replaces the one above; see `TrainCfg`.  The read is
        # unconditional and only the refusal is conditional: the distribution of
        # this number is what sets the threshold, and sampling it only on steps
        # that got this far is the mistake the ceiling made.  It is a local read
        # with no collective in it, and it happens before the `empty_cache`
        # below so a failing rank reports the card as the allocator found it.
        headroom = self._usable_headroom_gib()
        self._headroom_after_forward_gib = headroom
        if local_failure == 0:
            floor = self.train_cfg.out_of_memory_backward_headroom_gib
            if floor > 0.0 and headroom < floor:
                local_result = None
                local_failure = 1
                local_refusal = 1
                reason = (
                    f"refused before backward: {headroom:.2f} GiB reachable on "
                    f"this card, under the {floor:.2f} GiB the backward is "
                    f"given"
                )

        if not self._any_rank_ran_out_of_memory(local_failure):
            self._consecutive_out_of_memory_skips = 0
            return self._reduce_and_log_training_step(local_result)

        # These three lines sit outside the `except` block on purpose.  While
        # that block is running, the exception's traceback still holds every
        # frame between here and the failing convolution, and every tensor
        # those frames name; freeing the cache before those references are gone
        # frees almost nothing.
        del local_result
        gc.collect()
        torch.cuda.empty_cache()

        self._out_of_memory_skips += 1
        self._consecutive_out_of_memory_skips += 1
        # Every rank reaches this line together -- that is what the all-reduce
        # above buys -- and every rank's counter holds the same number, so this
        # needs no rank guard and no sync.
        self.log(
            "stats/out_of_memory_skipped_steps", float(self._out_of_memory_skips)
        )
        # Separate counters, because they answer different questions.  A rising
        # refusal count means a gate is doing its job; a rising raw-failure count
        # beside a flat refusal count means the gate is set too loose and the
        # step is still dying on its own -- which is exactly the reading the
        # sixth launch produced, and why the forward-peak ceiling was replaced.
        #
        # THE KEY WAS `stats/out_of_memory_forward_peak_refusals` until
        # 2026-08-22.  It is renamed because there are now two gates that can
        # refuse and only one of them looks at the forward peak; the sentence
        # printed below names which one fired.  Nothing reads the old key except
        # report 20.326, which describes a run that is over.
        self._out_of_memory_refusals += int(local_refusal)
        self.log(
            "stats/out_of_memory_refusals",
            float(self._out_of_memory_refusals),
        )
        # A third counter, because a skip caused by NaN is a different illness
        # from a skip caused by a card that is too small, and the cure differs.
        self._nonfinite_loss_skips += int(local_nonfinite)
        self.log(
            "stats/nonfinite_loss_skipped_steps",
            float(self._nonfinite_loss_skips),
        )
        print(
            f"step {self.global_step} SKIPPED, "
            + ("loss was not finite on " if local_nonfinite
               else "refused before backward on " if local_refusal
               else "out of memory on ")
            + f"{'this' if local_failure else 'another'} rank "
            f"(rank {self.global_rank}, scene {scene}, {context_count} context "
            f"views); {self._out_of_memory_skips} skipped so far, "
            f"{self._consecutive_out_of_memory_skips} in a row"
            + (f"; {reason}" if local_failure else ""),
            flush=True,
        )
        if (
            self._consecutive_out_of_memory_skips
            > self.train_cfg.max_consecutive_out_of_memory_skips
        ):
            raise RuntimeError(
                f"{self._consecutive_out_of_memory_skips} consecutive steps ran "
                "out of memory. This recipe does not fit on this card, and "
                "continuing would burn the run's remaining time producing a "
                "checkpoint whose weights never moved. Lower the context "
                "ceiling, coarsen the voxels, or add a memory key."
            )
        self._this_step_was_skipped = True
        return self._skipped_step_loss()

    def _forward_peak_gib(self) -> float:
        """This step's forward peak, in GiB, or 0.0 off the GPU.

        Per-step and not run-lifetime: the encoder calls
        `reset_peak_memory_stats` at the top of every forward
        (`encoder_volsplat_vggt.py`), so by the time `training_step` reads this
        the counter holds this step's high-water mark and nothing earlier.  That
        reset is load-bearing for the ceiling -- against a run-lifetime peak the
        gate would latch on after the first heavy scene and skip everything.
        """

        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / 2**30

    def _usable_headroom_gib(self) -> float:
        """Memory this rank can still reach on its card, in GiB.

        Two pools, and the backward can draw on both.  `mem_get_info` reports
        what the driver has left, which excludes everything the caching
        allocator has already taken; `memory_reserved - memory_allocated` is
        what the allocator holds and has not handed out, which it will reuse
        before it asks the driver for more.  Their sum is the honest answer to
        "how much room does the backward have", and it is the quantity a
        `cudaMalloc` failure is a statement about.

        Reporting either half alone is wrong in a way this run has already
        paid for.  Driver-free alone reads 1.5 GiB on a card with 35 GiB of
        idle cache and would skip almost every step; reserved-minus-allocated
        alone ignores the foreign process and the CUDA context and reads a card
        as emptier than it is.

        Off the GPU there is no such thing, and returning infinity keeps the
        CPU tests on the no-refusal path without the caller special-casing it.
        """

        if self.device.type != "cuda":
            return float("inf")
        driver_free, _ = torch.cuda.mem_get_info(self.device)
        cached_slack = torch.cuda.memory_reserved(
            self.device
        ) - torch.cuda.memory_allocated(self.device)
        return (driver_free + cached_slack) / 2**30

    def _skipped_step_loss(self) -> Tensor:
        """What a skipped step hands back to Lightning; see `training_step`.

        A leaf, so backward through it costs one kernel and reaches nothing.
        It must not be built from the model's parameters: that would fire DDP's
        gradient hooks on a step whose reducer was never prepared, and it would
        hand AdamW a full set of zero gradients, which is not a no-op -- Adam
        would still coast on its momentum and weight decay would still pull.
        """

        return torch.zeros((), device=self.device, requires_grad=True)

    def _any_rank_ran_out_of_memory(self, local_failure: int) -> bool:
        """A single collective, so no rank decides this on its own.

        Called on every step, not only failing ones: a rank that finished its
        forward has no way to know another rank died, and if it went on to
        backward while that rank did not, the gradient all-reduce would hang
        until NCCL timed the job out.
        """

        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return bool(local_failure)
        flag = torch.tensor(
            [local_failure], device=self.device, dtype=torch.int32
        )
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item())

    def backward(self, loss: Tensor, *args, **kwargs) -> None:
        """The backward, wrapped, so its out-of-memory drops one step not the run.

        WHY THIS COULD NOT SIMPLY BE A `try`.  DDP all-reduces gradients from
        inside the backward: autograd hooks fire as buckets fill, and the
        reducer waits on every one of them before the backward returns.  A rank
        that raises part way through has launched some of those all-reduces and
        not the rest, so the seven ranks that did not raise block in NCCL
        waiting for buckets that will never come.  Catching the exception there
        converts a crash into a thirty minute hang and then a crash.  That is
        the reason the comment on `out_of_memory_forward_peak_ceiling_gib` used
        to give for predicting the backward instead of wrapping it, and the
        prediction was wrong twice: steps 7195 and 7164.  Not 7136 -- the
        forward guard caught that one and the arm went on for 28 more steps.
        Counting a catch as a death would make the case for this method by
        assuming the gates do not work, and they do; the hole is here.

        WHAT MAKES THE WRAP SAFE IS NOT IN THIS METHOD, and for one day this
        docstring said it was.  It claimed that `no_sync` around the backward
        takes the communication out of the backward, and it does not: DDP reads
        `require_backward_grad_sync` when the FORWARD returns, and if it was
        true then, `prepare_for_backward` has already armed the hooks and every
        bucket all-reduces during the backward no matter what context the
        backward is entered in.  So the reducer ran, a rank that ran out of
        memory did strand it, and the arm hung at step 10 on 2026-08-22 with
        seven ranks blocked in `cudaStreamSynchronize` inside the four-byte
        copy that builds the vote's own flag tensor.  What actually disarms the
        reducer is `on_train_batch_start` above, which clears the flag before
        the forward; `tests/test_ddp_backward_no_sync.py` shows the difference
        on two real gloo ranks.  The wrap below is kept as belt and braces, not
        as the mechanism.

        With the reducer disarmed a rank that runs out of memory has left no
        collective half-issued, so every rank arrives at the vote below on its
        own schedule.  The vote is the same single all-reduce the forward half
        uses.  Only if nobody failed are the gradients reduced, by hand, after
        the fact.

        WHAT IT COSTS.  The gradient all-reduce no longer overlaps the backward
        compute, so it is serial where DDP had it hidden.  At the delivery arm's
        step time this is under a percent, and it buys the property that the
        arm survives a step it cannot afford.

        A SKIPPED STEP MUST LEAVE NO GRADIENTS, not zero ones.  AdamW with a
        full set of zeros is not a no-op: decoupled weight decay still pulls and
        the moments still coast.  `set_to_none` is what makes the optimizer step
        past every parameter, and it is applied on the ranks that succeeded too,
        because their gradients were never reduced and are therefore one rank's
        opinion rather than the batch's.
        """

        if not self.train_cfg.skip_out_of_memory_backward:
            return super().backward(loss, *args, **kwargs)

        # A STEP THE FORWARD ALREADY VOTED AWAY MUST NOT BE REDUCED, and this
        # early return is the difference between a skipped step doing nothing
        # and a skipped step decaying every weight in the model.  What arrives
        # here then is `_skipped_step_loss`, a leaf attached to nothing, so the
        # backward reaches no parameter and every gradient is `None` -- and
        # `_gradients_to_reduce` would fill each one in with an explicit zero so
        # that the by-hand collectives stay matched.  AdamW with a full set of
        # zeros is not a no-op: decoupled weight decay still pulls and the
        # moments still coast, so the arm would shrink on every skipped step,
        # and roughly a fifth of this recipe's steps are skipped.  Skipping the
        # vote with it is safe because the forward's vote was itself collective:
        # either every rank is here with this flag up or no rank is.
        if self._this_step_was_skipped:
            super().backward(loss, *args, **kwargs)
            self.zero_grad(set_to_none=True)
            return

        try:
            with self._gradients_kept_local():
                super().backward(loss, *args, **kwargs)
            local_failure = 0
            reason = ""
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            local_failure = 1
            reason = f"{type(error).__name__}: {error}".split("\n")[0][:200]

        # Outside the `except`, so the traceback that names every frame between
        # here and the failing kernel -- and every tensor those frames hold --
        # is already gone.  Freeing the cache while it is alive frees almost
        # nothing; the forward half learned this the same way.
        if local_failure:
            self.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

        if not self._any_rank_ran_out_of_memory(local_failure):
            self._all_reduce_gradients()
            self._consecutive_out_of_memory_skips = 0
            return

        self.zero_grad(set_to_none=True)
        self._out_of_memory_skips += 1
        self._backward_out_of_memory_skips += 1
        self._consecutive_out_of_memory_skips += 1
        self.log(
            "stats/out_of_memory_skipped_steps", float(self._out_of_memory_skips)
        )
        # Its own counter, beside the forward's.  A run whose skips are all
        # backward skips is a run whose two gates are set too loose; a run whose
        # skips are all refusals is one whose gates are doing the work.  The
        # numbers have to be told apart to say which.
        self.log(
            "stats/out_of_memory_backward_skipped_steps",
            float(self._backward_out_of_memory_skips),
        )
        print(
            f"step {self.global_step} SKIPPED IN BACKWARD, out of memory on "
            f"{'this' if local_failure else 'another'} rank (rank "
            f"{self.global_rank}); {self._out_of_memory_skips} skipped so far, "
            f"{self._consecutive_out_of_memory_skips} in a row"
            + (f"; {reason}" if local_failure else ""),
            flush=True,
        )
        if (
            self._consecutive_out_of_memory_skips
            > self.train_cfg.max_consecutive_out_of_memory_skips
        ):
            raise RuntimeError(
                f"{self._consecutive_out_of_memory_skips} consecutive steps ran "
                "out of memory. This recipe does not fit on this card, and "
                "continuing would burn the run's remaining time producing a "
                "checkpoint whose weights never moved. Lower the context "
                "ceiling, coarsen the voxels, or add a memory key."
            )
        self._this_step_was_skipped = True

    def _gradients_kept_local(self):
        """`no_sync` when there is a DDP wrapper, nothing when there is not.

        THIS IS NOT WHAT DISARMS THE REDUCER, and reading it as if it were is
        the mistake that cost a run.  By the time this context opens the
        forward has returned and DDP has already decided, from the value
        `require_backward_grad_sync` had at that moment, whether the backward
        all-reduces.  Entering `no_sync()` here cannot un-arm hooks that are
        already armed.  `on_train_batch_start` is what clears the flag, before
        the forward, and `no_sync`'s own `finally` restores what it found --
        which is that same cleared value -- so this wrap is harmless, cheap,
        and covers the one case the hook cannot: a caller that reaches
        `backward` without going through Lightning's batch loop.

        Single process runs and the CPU tests have no wrapper and need none:
        with one rank there is no collective inside the backward to strand.

        `self._trainer` and not `self.trainer`: the public property does not
        return `None` when nothing is attached, it raises `RuntimeError`, which
        `getattr`'s default does not catch -- that default only swallows
        `AttributeError`.  Reaching through the property here would turn "no
        trainer" into a crash on the first backward of every non-Lightning
        caller.
        """

        module = getattr(getattr(self, "_trainer", None), "strategy", None)
        module = getattr(module, "model", None)
        no_sync = getattr(module, "no_sync", None)
        if no_sync is None:
            return nullcontext()
        return no_sync()

    def _all_reduce_gradients(self) -> None:
        """What the cleared flag stopped DDP from doing, done here instead.

        ONE PARAMETER AT A TIME, and not flattened into a buffer first.  The
        flattened form is the faster one and it is what DDP does, but it needs a
        second copy of every gradient at the moment the card is at its fullest,
        which is the exact condition this whole path exists to survive.

        THE ITERATION ORDER IS THE SAME ON EVERY RANK, which is the property
        that keeps the collectives matched: `parameters()` yields registration
        order, `requires_grad` is a property of the recipe rather than of the
        step, and a parameter that this rank happened to give no gradient still
        takes its turn with an explicit zero.  Selecting on `grad is not None`
        instead would let one rank skip a collective the others made.
        """

        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return
        for gradient in self._gradients_to_reduce():
            torch.distributed.all_reduce(gradient)
            gradient /= world_size

    def _gradients_to_reduce(self) -> list[Tensor]:
        """The gradients `_all_reduce_gradients` walks, in their fixed order.

        Split out from the loop so the property that matters can be tested
        without a process group: the list is a function of the recipe, never of
        what this particular step happened to touch.

        THE EXPLICIT ZERO BELOW IS ONLY SAFE BECAUSE A SKIPPED STEP NEVER GETS
        HERE.  Filling in `None` keeps the collectives matched across ranks,
        but it also hands AdamW a gradient where there was none, and a full set
        of zeros is not a no-op for AdamW -- weight decay pulls and the moments
        coast.  On a step the forward voted away that would be every parameter,
        on roughly a fifth of this recipe's steps; `backward` returns before
        reaching this function on exactly those steps.
        """

        gradients = []
        for parameter in self.parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            gradients.append(parameter.grad)
        return gradients

    def _training_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        _, _, _, h, w = batch["target"]["image"].shape
        supervise_intermediate_depth = False
        encoder_stats = {}

        # Run the model.
        gaussians = self.encoder(
            batch["context"], self.global_step, False, scene_names=batch["scene"]
        )
        encoder_output = gaussians

        # An encoder that returns bare Gaussians never enters the branch below,
        # and the depth loss reads this further down whatever the encoder did.
        pred_depths = None
        base_depths = None
        pose_free_batch = False

        if isinstance(gaussians, dict):
            pred_depths = gaussians.get("depths", None)
            base_depths = gaussians.get("base_depths", None)
            pose_free_batch = bool(gaussians.get("pose_free_batch", False))
            encoder_stats = gaussians.get("stats", {})
            # 检查是否有 intermediate_gaussians（不再用长度判断）
            if "intermediate_gaussians" in gaussians:
                supervise_intermediate_depth = True
                intermediate_gaussians = gaussians["intermediate_gaussians"]
            else:
                supervise_intermediate_depth = False
            gaussians = gaussians["gaussians"]

        fallback_attempt = batch.get("training_cursor_fallback_attempt")
        if fallback_attempt is not None:
            encoder_stats["training_cursor_fallback_attempt"] = (
                fallback_attempt.detach().float()
            )

        if gaussians is None:
            raise RuntimeError(
                "Rendering training requires Gaussian output; train_depth_only is "
                "not supported by ModelWrapper.training_step"
            )

        render_extrinsics, render_intrinsics, joint_pose_stats = (
            self._render_target_cameras(batch, encoder_output)
        )
        encoder_stats.update(joint_pose_stats)

        if gaussians.means.size(0) != batch["target"]["extrinsics"].size(0):
            supervise_intermediate_depth = True
            assert gaussians.means.size(0) % batch["target"]["extrinsics"].size(0) == 0
            num_depths = gaussians.means.size(0) // batch["target"]["extrinsics"].size(
                0
            )
            # add loss to intermediate depth predictions
            target_extrinsics = torch.cat([render_extrinsics] * num_depths, dim=0)
            target_intrinsics = torch.cat([render_intrinsics] * num_depths, dim=0)
            target_near = torch.cat([batch["target"]["near"]] * num_depths, dim=0)
            target_far = torch.cat([batch["target"]["far"]] * num_depths, dim=0)
            #[2B, V, 3, 256, 448]
            output_all = self.decoder.forward(
                gaussians,
                target_extrinsics,
                target_intrinsics,
                target_near,
                target_far,
                (h, w),
                depth_mode=self.train_cfg.depth_mode,
            )
        
            
            # split
            batch_size = batch["target"]["extrinsics"].size(0)
            # order: intermediate depth, final depth
            output_intermediate = DecoderOutput(
                color=output_all.color[:-batch_size],   #[B, V, 3, H, W]
                depth=(
                    output_all.depth[:-batch_size]
                    if output_all.depth is not None
                    else None
                ),
            )
            output = DecoderOutput(
                color=output_all.color[-batch_size:],   #[B, V, 3, H, W]
                depth=(
                    output_all.depth[-batch_size:]
                    if output_all.depth is not None
                    else None
                ),
            )

        else:
            output = self.decoder.forward(
                gaussians,
                render_extrinsics,
                render_intrinsics,
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                depth_mode=self.train_cfg.depth_mode,
            )
            if supervise_intermediate_depth:
                output_intermediate = self.decoder.forward(
                    intermediate_gaussians,
                    render_extrinsics,
                    render_intrinsics,
                    batch["target"]["near"],
                    batch["target"]["far"],
                    (h, w),
                    depth_mode=self.train_cfg.depth_mode,
                )

        if gaussians.means.is_cuda:
            encoder_stats["gpu_peak_after_decoder_gib"] = gaussians.means.new_tensor(
                torch.cuda.max_memory_allocated(gaussians.means.device) / 2**30
            )

        target_gt = batch["target"]["image"]

        # Compute metrics.
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        
        self.log("train/psnr", psnr_probabilistic.mean())

        # Compute and log loss.
        total_loss = 0

        valid_depth_mask = None

        depth_teacher_src = base_depths if base_depths is not None else pred_depths
        student_context_depth, teacher_context_depth = self._context_depth_pair(
            gaussians, batch, encoder_output, depth_teacher_src
        )
        self._last_loss_components = {}
        self._last_psnr = float(psnr_probabilistic.mean().detach())
        self._last_pose_free = pose_free_batch
        self.log("stats/pose_free_batch", float(pose_free_batch))

        for loss_fn in self.losses:
            if loss_fn.name == "mse":
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    l1_loss=self.train_cfg.l1_loss,
                    clamp_large_error=self.train_cfg.train_ignore_large_loss,
                    valid_depth_mask=valid_depth_mask,
                )
            elif loss_fn.name == "depth":
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    valid_depth_mask=valid_depth_mask,
                    student_depth=student_context_depth,
                    teacher_depth=teacher_context_depth,
                )
                # Zero because the term is satisfied and zero because nothing
                # was rendered read the same in `loss/depth`.  This separates
                # them, as DA3's `loss_depth_skipped` does.  Logged per step,
                # so the aggregate is the fraction of steps that skipped.
                self.log(
                    "stats/loss_depth_skipped",
                    float(getattr(loss_fn, "skipped_last_call", 0.0)),
                )
                # The scatter student puts one centre in one pixel, so how much
                # of a view it actually supervises depends on how many
                # Gaussians the scene got -- the one quantity this whole
                # project makes vary.  Logging it means the sparsity is read
                # off the run rather than assumed from it.  Absent under
                # `student: render`, where the render covers what it covers.
                coverage = getattr(self, "_context_depth_coverage", None)
                if coverage is not None:
                    self.log("stats/loss_depth_student_coverage", float(coverage))
            elif loss_fn.name == "scale":
                vr_packed = encoder_output.get("voxel_resolutions", None) if isinstance(encoder_output, dict) else None
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    valid_depth_mask=valid_depth_mask,
                    voxel_resolutions=vr_packed,
                )
            else:
                loss = loss_fn.forward(
                    output,
                    batch,
                    gaussians,
                    self.global_step,
                    valid_depth_mask=valid_depth_mask,
                )
            self.log(f"loss/{loss_fn.name}", loss)
            self._last_loss_components[loss_fn.name] = float(loss.detach())
            total_loss = total_loss + loss

        geo_anchor_weight = float(getattr(self.encoder.cfg, "vggt_geo_anchor_weight", 0.0))
        if geo_anchor_weight > 0.0 and pred_depths is not None and base_depths is not None:
            from ..loss.loss_depth import LossDepth
            d_live = rearrange(pred_depths.float(), "b v h w -> b v (h w)")
            d_base = rearrange(base_depths.detach().float(), "b v h w -> b v (h w)")
            valid_geo = torch.isfinite(d_live) & torch.isfinite(d_base) & (d_live > 0) & (d_base > 0)
            if bool(valid_geo.any()):
                disp_live = LossDepth._to_normalised_disparity(d_live, valid_geo, 1e-2)
                disp_base = LossDepth._to_normalised_disparity(d_base, valid_geo, 1e-2)
                geo_err = F.smooth_l1_loss(disp_live, disp_base, reduction="none")
                geo_w = valid_geo.to(dtype=geo_err.dtype)
                geo_raw = (geo_err * geo_w).sum() / geo_w.sum().clamp_min(1.0)
                if torch.isfinite(geo_raw):
                    geo_loss = (geo_anchor_weight * geo_raw).to(dtype=output.color.dtype)
                else:
                    geo_loss = output.color.new_zeros(())
            else:
                geo_loss = output.color.new_zeros(())
            self.log("loss/geo_anchor", geo_loss)
            self._last_loss_components["geo_anchor"] = float(geo_loss.detach())
            total_loss = total_loss + geo_loss

        cam_loss = getattr(self.encoder.depth_predictor, "_last_cam_loss", None)
        if cam_loss is not None:
            self.encoder.depth_predictor._last_cam_loss = None
            if torch.isfinite(cam_loss):
                cam_loss_t = cam_loss.to(dtype=output.color.dtype)
                self.log("loss/cam", cam_loss_t)
                self._last_loss_components["cam"] = float(cam_loss_t.detach())
                total_loss = total_loss + cam_loss_t

        # color loss on intermediate output
        if supervise_intermediate_depth:
            for loss_fn in self.losses:
                batch_size = batch["target"]["extrinsics"].size(0)
                if output_intermediate.color.size(0) != batch_size:
                    assert output_intermediate.color.size(0) % batch_size == 0
                    num_intermediate = output_intermediate.color.size(0) // batch_size
                    intermediate_loss = 0
                    for i in range(num_intermediate):
                        curr_output = DecoderOutput(
                            color=output_intermediate.color[
                                (batch_size * i) : (batch_size * (i + 1))
                            ],
                            depth=(
                                output_intermediate.depth[
                                    (batch_size * i) : (batch_size * (i + 1))
                                ]
                                if output_intermediate.depth is not None
                                else None
                            ),
                        )
                        curr_loss_weight = self.train_cfg.intermediate_loss_weight ** (
                            num_intermediate - i
                        )

                        if loss_fn.name == "mse":
                            loss = loss_fn.forward(
                                curr_output,
                                batch,
                                gaussians,
                                self.global_step,
                                l1_loss=self.train_cfg.l1_loss,
                                clamp_large_error=self.train_cfg.train_ignore_large_loss,
                                valid_depth_mask=valid_depth_mask,
                            )
                        else:
                            loss = loss_fn.forward(
                                curr_output,
                                batch,
                                gaussians,
                                self.global_step,
                                valid_depth_mask=valid_depth_mask,
                            )

                        intermediate_loss = intermediate_loss + curr_loss_weight * loss

                    self.log(f"loss/{loss_fn.name}_intermediate", intermediate_loss)
                    total_loss = total_loss + intermediate_loss
                else:
                    if loss_fn.name == "mse":
                        loss = loss_fn.forward(
                            output_intermediate,
                            batch,
                            gaussians,
                            self.global_step,
                            l1_loss=self.train_cfg.l1_loss,
                            clamp_large_error=self.train_cfg.train_ignore_large_loss,
                            valid_depth_mask=valid_depth_mask,
                        )
                    else:
                        loss = loss_fn.forward(
                            output_intermediate,
                            batch,
                            gaussians,
                            self.global_step,
                            valid_depth_mask=valid_depth_mask,
                        )
                    self.log(f"loss/{loss_fn.name}_intermediate", loss)
                    total_loss = (
                        total_loss + self.train_cfg.intermediate_loss_weight * loss
                    )

        return LocalTrainingStepResult(
            total_loss=total_loss,
            encoder_stats=encoder_stats,
            near=float(batch["context"]["near"].detach().cpu().numpy().mean()),
            far=float(batch["context"]["far"].detach().cpu().numpy().mean()),
            scene=[x[:20] for x in batch["scene"]],
            context_index=batch["context"]["index"].tolist(),
        )

    def _reduce_and_log_training_step(
        self, result: LocalTrainingStepResult
    ) -> Tensor:
        """The half of the step that talks to the other ranks.

        Everything here is a collective or depends on one, which is exactly why
        it is not in `_training_step`: it may only run once every rank has
        agreed that this step is going ahead.  `training_step` explains what
        happens when that ordering is broken.
        """

        total_loss = result.total_loss
        encoder_stats = result.encoder_stats

        unmasked_total_loss = total_loss
        total_loss, loss_rank_validity = mask_and_normalize_loss_for_valid_ranks(
            total_loss,
            encoder_stats,
            mask_invalid_vggt_geometry=(
                self.train_cfg.mask_invalid_vggt_geometry
            ),
        )
        if loss_rank_validity is not None:
            self.log("loss/unmasked_total", unmasked_total_loss)
            if loss_rank_validity.local_vggt_geometry_valid is not None:
                self.log(
                    "stats/local_vggt_geometry_valid",
                    loss_rank_validity.local_vggt_geometry_valid,
                )
            if loss_rank_validity.local_surface_merge_valid is not None:
                self.log(
                    "stats/local_surface_merge_loss_valid",
                    loss_rank_validity.local_surface_merge_valid,
                )
            self.log("stats/local_loss_valid", loss_rank_validity.local_valid)
            self.log(
                "stats/ddp_valid_loss_rank_count",
                loss_rank_validity.valid_rank_count,
            )
            self.log(
                "stats/ddp_invalid_loss_rank_count",
                loss_rank_validity.invalid_rank_count,
            )
            self.log("stats/ddp_valid_loss_scale", loss_rank_validity.scale)
        self.log("loss/total", total_loss)
        for name, value in encoder_stats.items():
            self.log(f"stats/{name}", value.detach().mean())
        for name, value in reduce_encoder_stats_across_ranks(
            encoder_stats
        ).items():
            self.log(f"stats/{name}", value)

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            now_t = time.perf_counter()
            last_t = getattr(self, "_last_step_wall_time", None)
            last_s = getattr(self, "_last_step_wall_step", None)
            if last_t is not None and last_s is not None and self.global_step > last_s:
                sec_per_step = (now_t - last_t) / float(self.global_step - last_s)
            else:
                sec_per_step = 0.0
            self._last_step_wall_time = now_t
            self._last_step_wall_step = self.global_step
            comps = getattr(self, "_last_loss_components", {})
            comp_str = " ".join(f"{k}={v:.5f}" for k, v in comps.items())
            peak_gib = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
            psnr_val = getattr(self, "_last_psnr", 0.0)
            pf_flag = 1 if getattr(self, "_last_pose_free", False) else 0
            n_ctx = len(result.context_index[0]) if result.context_index and isinstance(result.context_index[0], (list, tuple)) else len(result.context_index)
            print(
                f"train step {self.global_step} | ctx={n_ctx} | pf={pf_flag} | psnr={psnr_val:.2f} | "
                f"loss={float(total_loss.detach()):.6f} | {comp_str} | "
                f"vram={peak_gib:.2f}GiB | dt={sec_per_step:.2f}s/step",
                flush=True,
            )
        self.log("info/near", result.near)
        self.log("info/far", result.far)
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss

    def on_after_backward(self) -> None:
        if self.global_step % self.train_cfg.print_log_every_n_steps != 0:
            return

        # A skipped step backwards a leaf that reaches no parameter, so every
        # trainable module below is gradient-free by construction and the
        # "no gradient reached" guard would fire on the way past.  It did: the
        # third attempt at the 150k arm died here at step 227, three lines after
        # the skip printed, with this arm's `print_log_every_n_steps: 1` putting
        # the guard on every single step.  Returning early is safe for the
        # collective in `_log_peak_memory_after_backward` because every rank
        # skips the same step together -- that is what the all-reduce in
        # `_any_rank_ran_out_of_memory` buys -- so either all eight take this
        # branch or none do.
        if self._this_step_was_skipped:
            self._log_peak_memory_after_backward(skipped=True)
            return

        # Ask the frontend which of its submodules to watch instead of naming
        # Omega's.  `pretrained.aggregator` does not exist on DA3, and the
        # AttributeError only fires on the first logged backward -- long after
        # eight ranks are up and a CPU forward smoke has passed.  A frontend
        # that does not answer is a bug in that frontend, not a reason to log
        # nothing: silence here is indistinguishable from a frozen frontend.
        depth_predictor = self.encoder.depth_predictor
        telemetry_modules = getattr(
            depth_predictor, "frontend_telemetry_modules", None
        )
        if telemetry_modules is None:
            raise AttributeError(
                f"{type(depth_predictor).__name__} declares no "
                "frontend_telemetry_modules(); gradient telemetry cannot tell "
                "a frozen frontend from an unwatched one"
            )
        modules = dict(telemetry_modules())
        # The pixel-aligned control has no surface merge, so it carries neither
        # the sparse regressor nor the voxel Gaussian head; it logs its own head
        # instead. Every other arm has both.
        for name, attribute in (
            ("sparse_unet", "spare_unet"),
            ("gaussian_head", "gaussian_head"),
            ("pixel_aligned_gaussian_head", "pixel_aligned_gaussian_head"),
        ):
            if hasattr(self.encoder, attribute):
                modules[name] = getattr(self.encoder, attribute)
        if hasattr(self.encoder, "direct_feature_projs"):
            modules["direct_feature_projections"] = (
                self.encoder.direct_feature_projs
            )
            if getattr(self.encoder, "appearance_cnn_stem", None) is not None:
                modules["stem"] = self.encoder.appearance_cnn_stem
            if hasattr(self.encoder, "surface_slot_conditioner"):
                modules["surface_slot_conditioner"] = (
                    self.encoder.surface_slot_conditioner
                )
            if hasattr(self.encoder, "representative_geometry_residual_head"):
                geometry_residual_head = (
                    self.encoder.representative_geometry_residual_head
                )
                modules["representative_geometry_residual_head"] = (
                    geometry_residual_head
                )
                if hasattr(
                    geometry_residual_head,
                    "local_geometry_projection",
                ):
                    modules["representative_local_geometry_projection"] = (
                        geometry_residual_head.local_geometry_projection
                    )
            if hasattr(self.encoder, "representative_sh_residual_head"):
                modules["representative_sh_residual_head"] = (
                    self.encoder.representative_sh_residual_head
                )
        else:
            modules.update(
                {
                    "feature_projections": self.encoder.vggt_feature_projs,
                    "feature_upsampler": self.encoder.feature_upsampler,
                    "gaussian_regressor": self.encoder.gaussian_regressor,
                }
            )
        for name, module in modules.items():
            trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
            if not trainable:
                continue
            gradients = [
                parameter.grad.detach().float()
                for parameter in trainable
                if parameter.grad is not None
            ]
            if not gradients:
                raise RuntimeError(f"No gradient reached trainable module {name}")
            gradient_norm = torch.linalg.vector_norm(
                torch.stack([gradient.norm(2) for gradient in gradients]),
                ord=2,
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Non-finite gradient in module {name}")
            self.log(f"grad_norm/{name}", gradient_norm)
            if not hasattr(self, "_last_grad_norms"):
                self._last_grad_norms = {}
            self._last_grad_norms[name] = float(gradient_norm.detach())
        if self.global_rank == 0 and getattr(self, "_last_grad_norms", None):
            g = self._last_grad_norms
            g_str = " ".join(f"{k}={v:.4f}" for k, v in g.items() if k in ("lora", "stem", "sparse_unet", "gaussian_head", "direct_feature_projections"))
            peak_bwd = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
            print(f"  [bwd step {self.global_step}] grad_norm: {g_str} | peak_bwd={peak_bwd:.2f}GiB", flush=True)
        self._log_peak_memory_after_backward(skipped=False)

    def _log_peak_memory_after_backward(self, skipped: bool) -> None:
        """The reading report 20.324.2 reads the memory seam off.

        The encoder resets the peak counter at the top of every forward, so this
        is one step's peak, not the run's.

        A SKIPPED STEP GETS ITS OWN KEY.  Its peak is real -- it is the height
        the failing rank reached at the instant the allocator refused it -- but
        it is the peak of a step that never finished, so writing it into the
        same series as the completed steps would make the series' maximum read
        as "a step that completed peaked this high", which is false and is
        exactly the number the arm's headroom is judged on.

        `reduce_stats_across_ranks` is a collective, so both call sites have to
        be reached by every rank on the same step; the caller explains why they
        are.

        RESERVED IS LOGGED BESIDE ALLOCATED, AND IT IS THE ONE THE CARD REFUSES
        ON.  Allocated is what this process is holding; reserved is what the
        caching allocator has taken from the driver and will not give back
        without an `empty_cache`, and the difference between them is the
        fragmentation the next allocation has to fit around.  Four arms were
        judged on allocated alone, which is why the readings looked comfortable
        -- attempt 5's completed steps topped out at 69.2 GiB allocated on a
        79.15 GiB card -- right up until a step asked for 1.93 GiB and was told
        1.64 GiB was free.  Both are reduced in the same call, so this costs no
        extra collective: `reduce_stats_across_ranks` stacks every max into one
        all-reduce.
        """

        if self.device.type != "cuda":
            return
        suffix = "at_out_of_memory_skip" if skipped else "after_backward"
        local = {
            f"gpu_peak_{suffix}_gib": torch.tensor(
                torch.cuda.max_memory_allocated(self.device) / 2**30,
                device=self.device,
            ),
            f"gpu_reserved_{suffix}_gib": torch.tensor(
                torch.cuda.max_memory_reserved(self.device) / 2**30,
                device=self.device,
            ),
        }
        reductions = tuple(
            (f"ddp_max_{name}", name, "max") for name in local
        )
        # Reduced with MIN, not max, and that is the whole point of it: the
        # step's fate is decided on the emptiest card, so the run-wide reading
        # that sets `out_of_memory_backward_headroom_gib` has to be the worst
        # rank's headroom and not the luckiest one's.  It rides the same
        # all-reduce as the two above, so it is free.
        #
        # AND IT DOES NOT TAKE THE SUFFIX, unlike the two peaks above.  Those
        # are separated because a skipped step's peak is the peak of a step that
        # never finished and would misreport the completed steps' maximum.  This
        # one is the opposite case: it is read at the same place on every step,
        # before the backward and before any skip is decided, and the reading
        # that sets the floor is worthless unless it includes the steps that went
        # on to fail.  Splitting it by outcome would rebuild the survivor-only
        # sample that made the forward-peak ceiling wrong (20.326.2).  The two
        # can still be told apart by `stats/out_of_memory_skipped_steps`, which
        # only moves on a skip.
        headroom = getattr(self, "_headroom_after_forward_gib", None)
        if headroom is not None and math.isfinite(headroom):
            name = "usable_headroom_after_forward_gib"
            local[name] = torch.tensor(float(headroom), device=self.device)
            reductions = reductions + ((f"ddp_min_{name}", name, "min"),)
        for name, value in local.items():
            self.log(f"stats/{name}", value)
        reduced = reduce_stats_across_ranks(local, reductions)
        for reduced_name, value in reduced.items():
            self.log(f"stats/{reduced_name}", value)

    def test_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        print("target_views:", v)
        _, v_c, _, _, _= batch["context"]["image"].shape
        print("context_views:", v_c)
        assert b == 1

        # Record start time for inference timing
        if self.test_cfg.compute_scores:
            inference_start_time = time.time()
            encoder_start_time = None
            decoder_start_time = None
        

        pred_depths = None

        # save input views for visualization
        if self.test_cfg.save_input_images:
            (scene,) = batch["scene"]
            self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "metrics")
            path = Path(get_cfg()["output_dir"])

            input_images = batch["context"]["image"][0]  # [V, 3, H, W]
            index = batch["context"]["index"][0]
            for idx, color in zip(index, input_images):
                save_image(color, path / "images" / scene / f"color/input_{idx:0>6}.png")

        # save depth vis
        if self.test_cfg.save_depth or self.test_cfg.save_gaussian:
            visualization_dump = {}
        else:
            visualization_dump = None

        # Render Gaussians.
        with self.benchmarker.time("encoder"):
            # Record memory before encoder
            if self.test_cfg.compute_scores and torch.cuda.is_available():
                mem_before_encoder = torch.cuda.memory_allocated()
                encoder_start_time = time.time()

            gaussians = self.encoder(
                batch["context"],
                self.global_step,
                deterministic=False,
                visualization_dump=visualization_dump,
            )

            encoder_output = gaussians
            if isinstance(gaussians, dict):
                pred_depths = gaussians["depths"]
                if "depth" in batch["context"]:
                    depth_gt = batch["context"]["depth"]
                gaussians = gaussians["gaussians"]

            # Record memory after encoder and calculate PGS statistics
            if self.test_cfg.compute_scores:
                encoder_time = time.time() - encoder_start_time if encoder_start_time is not None else 0

                if torch.cuda.is_available():
                    mem_after_encoder = torch.cuda.memory_allocated()
                    mem_reserved = torch.cuda.memory_reserved()
                    self.inference_stats['memory_allocated'].append(mem_after_encoder / 1024**2)  # MB
                    self.inference_stats['memory_reserved'].append(mem_reserved / 1024**2)  # MB

                # Count Gaussian points
                if hasattr(gaussians, 'means'):
                    gaussian_count = gaussians.means.shape[1] if len(gaussians.means.shape) > 1 else gaussians.means.shape[0]
                    self.inference_stats['gaussian_counts'].append(gaussian_count)
                elif hasattr(gaussians, 'shape'):
                    gaussian_count = gaussians.shape[1] if len(gaussians.shape) > 1 else gaussians.shape[0]
                    self.inference_stats['gaussian_counts'].append(gaussian_count)
                else:
                    self.inference_stats['gaussian_counts'].append(0)

                # Store encoder time
                if 'encoder_times' not in self.inference_stats:
                    self.inference_stats['encoder_times'] = []
                self.inference_stats['encoder_times'].append(encoder_time)

        # save gaussians
        if self.test_cfg.save_gaussian:
            scene = batch["scene"][0]
            save_path = Path(get_cfg()['output_dir']) / 'gaussians' / (scene + '.ply')
            save_gaussian_ply(gaussians, visualization_dump, batch, save_path)

        if not self.train_cfg.forward_depth_only:
            with self.benchmarker.time("decoder", num_calls=v):
                if self.test_cfg.compute_scores:
                    decoder_start_time = time.time()

                camera_poses, render_intrinsics_all, _ = (
                    self._render_target_cameras(batch, encoder_output)
                )

                if self.test_cfg.stablize_camera:
                    stable_poses = render_stabilization_path(
                        camera_poses[0].detach().cpu().numpy(),
                        k_size=self.test_cfg.stab_camera_kernel,
                    )

                    stable_poses = list(
                        map(
                            lambda x: np.concatenate(
                                (x, np.array([[0.0, 0.0, 0.0, 1.0]])), axis=0
                            ),
                            stable_poses,
                        )
                    )
                    stable_poses = torch.from_numpy(np.stack(stable_poses, axis=0)).to(
                        camera_poses
                    )
                    camera_poses = stable_poses.unsqueeze(0)

                if self.test_cfg.render_chunk_size is not None:
                    chunk_size = self.test_cfg.render_chunk_size
                    num_chunks = math.ceil(camera_poses.shape[1] / chunk_size)

                    output = None
                    for i in range(num_chunks):
                        start = chunk_size * i
                        end = chunk_size * (i + 1)

                        render_intrinsics = render_intrinsics_all
                        render_near = batch["target"]["near"]
                        render_far = batch["target"]["far"]

                        curr_output = self.decoder.forward(
                            gaussians,
                            camera_poses[:, start:end],
                            render_intrinsics[:, start:end],
                            render_near[:, start:end],
                            render_far[:, start:end],
                            (h, w),
                            depth_mode=None,
                        )

                        if i == 0:
                            output = curr_output
                        else:
                            # ignore depth
                            output.color = torch.cat(
                                (output.color, curr_output.color), dim=1
                            )

                else:
                    output = self.decoder.forward(
                        gaussians,
                        camera_poses,
                        render_intrinsics_all,
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                        depth_mode=None,
                    )

                # Record decoder time
                if self.test_cfg.compute_scores and decoder_start_time is not None:
                    decoder_time = time.time() - decoder_start_time
                    if 'decoder_times' not in self.inference_stats:
                        self.inference_stats['decoder_times'] = []
                    self.inference_stats['decoder_times'].append(decoder_time)

        (scene,) = batch["scene"]
        self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "metrics")
        path = Path(get_cfg()["output_dir"])

        # save depth
        if self.test_cfg.save_depth:
            if self.train_cfg.forward_depth_only:
                depth = pred_depths[0].cpu().detach()  # [V, H, W]
            else:
                depth = (
                    visualization_dump["depth"][0, :, :, :, 0, 0].cpu().detach()
                )  # [V, H, W]

            index = batch["context"]["index"][0]

            if self.test_cfg.save_depth_concat_img:
                # concat (img0, img1, depth0, depth1)
                image = batch['context']['image'][0]  # [V, 3, H, W] in [0,1]
                image = rearrange(image, "b c h w -> h (b w) c")  # [H, VW, 3]
                image_concat = (image.detach().cpu().numpy() * 255).astype(np.uint8)  # [H, VW, 3]

                depth_concat = []

            for idx, depth_i in zip(index, depth):
                depth_viz = viz_depth_tensor(
                    1.0 / depth_i, return_numpy=True
                )  # [H, W, 3]

                if self.test_cfg.save_depth_concat_img:
                    depth_concat.append(depth_viz)

                save_path = path / "images" / scene / "depth" / f"{idx:0>6}.png"
                save_dir = os.path.dirname(save_path)
                os.makedirs(save_dir, exist_ok=True)
                Image.fromarray(depth_viz).save(save_path)

                # save depth as npy
                if self.test_cfg.save_depth_npy:
                    depth_npy = depth_i.detach().cpu().numpy()
                    save_path = path / "images" / scene / "depth" / f"{idx:0>6}.npy"
                    save_dir = os.path.dirname(save_path)
                    os.makedirs(save_dir, exist_ok=True)
                    np.save(save_path, depth_npy)

            if self.test_cfg.save_depth_concat_img:
                depth_concat = np.concatenate(depth_concat, axis=1)  # [H, VW, 3]
                concat = np.concatenate((image_concat, depth_concat), axis=0)  # [2H, VW, 3]

                save_path = path / "images" / scene / "depth" /  f"img_depth_{scene}.png"
                save_dir = os.path.dirname(save_path)
                os.makedirs(save_dir, exist_ok=True)
                Image.fromarray(concat).save(save_path)

            if self.train_cfg.forward_depth_only:
                return

        images_prob = output.color[0]
        rgb_gt = batch["target"]["image"][0]

        # Save images.
        if self.test_cfg.save_image:
            if self.test_cfg.save_gt_image:
                for index, color, gt in zip(
                    batch["target"]["index"][0], images_prob, rgb_gt
                ):
                    save_image(color, path / "images" / scene / f"color/{index:0>6}.png")
                    save_image(gt, path / "images" / scene / f"color/{index:0>6}_gt.png")
            else:
                for index, color in zip(batch["target"]["index"][0], images_prob):
                    save_image(color, path / "images" / scene / f"color/{index:0>6}.png")

        # save video
        if self.test_cfg.save_video:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            # Save rendered images video
            save_video(
                [a for a in images_prob],
                path / "videos" / f"{scene}_frame_{frame_str}.mp4",
            )
            # Save GT images video
            # save_video(
            #     [a for a in rgb_gt],
            #     path / "videos" / f"{scene}_frame_{frame_str}_gt.mp4",
            # )

        # compute scores
        if self.test_cfg.compute_scores:
            if batch_idx < self.test_cfg.eval_time_skip_steps:
                self.time_skip_steps_dict["encoder"] += 1
                self.time_skip_steps_dict["decoder"] += v

            if not self.train_cfg.forward_depth_only:
                rgb = images_prob

                if f"psnr" not in self.test_step_outputs:
                    self.test_step_outputs[f"psnr"] = []
                if f"ssim" not in self.test_step_outputs:
                    self.test_step_outputs[f"ssim"] = []
                if f"lpips" not in self.test_step_outputs:
                    self.test_step_outputs[f"lpips"] = []

                self.test_step_outputs[f"psnr"].append(
                    compute_psnr(rgb_gt, rgb).mean().item()
                )
                a = compute_psnr(rgb_gt, rgb).mean().item()
                print(f"scene:{scene},psnr:{a}")

                self.test_step_outputs[f"ssim"].append(
                    compute_ssim(rgb_gt, rgb).mean().item()
                )
                b = compute_ssim(rgb_gt, rgb).mean().item()
                print(f"scene:{scene},ssim:{b}")


                lpips = compute_lpips(
                    rgb_gt,
                    rgb,
                    self.test_cfg.lpips_metric_max_dim,
                ).mean().item()
                self.test_step_outputs[f"lpips"].append(lpips)
                c = lpips
                print(f"scene:{scene},lpips:{c}")


                # 将scene和lpips写入txt文件
                with open(path / "scene_lpips.txt", "a") as f:
                    f.write(f"{batch['scene'][0]}: {lpips}\n")

        # Record inference time and update statistics
        if self.test_cfg.compute_scores:
            inference_time = time.time() - inference_start_time
            self.inference_stats['inference_times'].append(inference_time)
            self.inference_stats['step_count'] += 1

            # Print per-step timing information
            encoder_t = self.inference_stats['encoder_times'][-1] if 'encoder_times' in self.inference_stats and self.inference_stats['encoder_times'] else 0
            decoder_t = self.inference_stats['decoder_times'][-1] if 'decoder_times' in self.inference_stats and self.inference_stats['decoder_times'] else 0
            gaussian_count = self.inference_stats['gaussian_counts'][-1] if self.inference_stats['gaussian_counts'] else 0

            print(f"[Step {self.inference_stats['step_count']}] Scene: {scene} | "
                  f"Total: {inference_time:.3f}s | Encoder: {encoder_t:.3f}s | Decoder: {decoder_t:.3f}s | "
                  f"Gaussians: {gaussian_count:.0f}")

            # Print statistics at step 100 (first 100 steps)
            if self.inference_stats['step_count'] == 100:
                avg_memory_allocated = np.mean(self.inference_stats['memory_allocated'][:100]) if self.inference_stats['memory_allocated'] else 0
                avg_memory_reserved = np.mean(self.inference_stats['memory_reserved'][:100]) if self.inference_stats['memory_reserved'] else 0
                avg_inference_time = np.mean(self.inference_stats['inference_times'][:100]) if self.inference_stats['inference_times'] else 0
                avg_encoder_time = np.mean(self.inference_stats['encoder_times'][:100]) if 'encoder_times' in self.inference_stats and self.inference_stats['encoder_times'] else 0
                avg_decoder_time = np.mean(self.inference_stats['decoder_times'][:100]) if 'decoder_times' in self.inference_stats and self.inference_stats['decoder_times'] else 0
                avg_gaussian_count = np.mean(self.inference_stats['gaussian_counts'][:100]) if self.inference_stats['gaussian_counts'] else 0

                # Calculate average metrics for first 100 steps
                avg_psnr = np.mean(self.test_step_outputs.get('psnr', [0])[:100]) if self.test_step_outputs.get('psnr') else 0
                avg_ssim = np.mean(self.test_step_outputs.get('ssim', [0])[:100]) if self.test_step_outputs.get('ssim') else 0
                avg_lpips = np.mean(self.test_step_outputs.get('lpips', [0])[:100]) if self.test_step_outputs.get('lpips') else 0

                print(f"\n{'='*70}")
                print(f"STATISTICS SUMMARY (First 100 steps)")
                print(f"{'='*70}")
                print(f"\n--- Timing Statistics ---")
                print(f"  Total Inference Time:  {avg_inference_time:.4f} seconds/step")
                print(f"  Encoder Time:          {avg_encoder_time:.4f} seconds/step ({avg_encoder_time/avg_inference_time*100:.1f}%)" if avg_inference_time > 0 else "  Encoder Time: N/A")
                print(f"  Decoder Time:          {avg_decoder_time:.4f} seconds/step ({avg_decoder_time/avg_inference_time*100:.1f}%)" if avg_inference_time > 0 else "  Decoder Time: N/A")
                print(f"  FPS (approx):          {1.0/avg_inference_time:.2f}" if avg_inference_time > 0 else "  FPS: N/A")

                print(f"\n--- Memory Statistics ---")
                print(f"  GPU Memory Allocated:  {avg_memory_allocated:.1f} MB")
                print(f"  GPU Memory Reserved:   {avg_memory_reserved:.1f} MB")

                print(f"\n--- Model Statistics ---")
                print(f"  Average Gaussian Pts:  {avg_gaussian_count:.0f}")

                print(f"\n--- Quality Metrics ---")
                print(f"  PSNR:   {avg_psnr:.4f}")
                print(f"  SSIM:   {avg_ssim:.4f}")
                print(f"  LPIPS:  {avg_lpips:.4f}")
                print(f"{'='*70}\n")


    def on_test_end(self) -> None:
        out_dir = Path(self.test_cfg.output_path)
        saved_scores = {}
        if self.test_cfg.compute_scores:
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.dump(out_dir / "benchmark.json")

            # Print final statistics summary
            if hasattr(self, 'inference_stats') and self.inference_stats['step_count'] > 0:
                print("\n" + "=" * 80)
                print(" " * 25 + "FINAL TEST STATISTICS SUMMARY")
                print("=" * 80)

                # Timing Statistics
                print("\n--- TIMING STATISTICS ---")
                if self.inference_stats['inference_times']:
                    avg_inference_time = np.mean(self.inference_stats['inference_times'])
                    median_inference_time = np.median(self.inference_stats['inference_times'])
                    min_inference_time = np.min(self.inference_stats['inference_times'])
                    max_inference_time = np.max(self.inference_stats['inference_times'])
                    total_inference_time = np.sum(self.inference_stats['inference_times'])
                    std_inference_time = np.std(self.inference_stats['inference_times'])

                    print(f"  Total Inference Time:      {total_inference_time:.2f} seconds ({total_inference_time/60:.2f} minutes)")
                    print(f"  Average Inference Time:    {avg_inference_time:.4f} seconds/step")
                    print(f"  Median Inference Time:     {median_inference_time:.4f} seconds/step")
                    print(f"  Std Dev:                   {std_inference_time:.4f} seconds")
                    print(f"  Min/Max:                   {min_inference_time:.4f}s / {max_inference_time:.4f}s")
                    print(f"  Average FPS:               {1.0/avg_inference_time:.2f}")

                if 'encoder_times' in self.inference_stats and self.inference_stats['encoder_times']:
                    avg_encoder_time = np.mean(self.inference_stats['encoder_times'])
                    median_encoder_time = np.median(self.inference_stats['encoder_times'])
                    total_encoder_time = np.sum(self.inference_stats['encoder_times'])

                    print(f"\n  Encoder Time (Total):      {total_encoder_time:.2f} seconds")
                    print(f"  Encoder Time (Average):    {avg_encoder_time:.4f} seconds/step")
                    print(f"  Encoder Time (Median):     {median_encoder_time:.4f} seconds/step")

                    if self.inference_stats['inference_times']:
                        encoder_pct = (avg_encoder_time / avg_inference_time * 100) if avg_inference_time > 0 else 0
                        print(f"  Encoder Percentage:        {encoder_pct:.1f}% of total")

                if 'decoder_times' in self.inference_stats and self.inference_stats['decoder_times']:
                    avg_decoder_time = np.mean(self.inference_stats['decoder_times'])
                    median_decoder_time = np.median(self.inference_stats['decoder_times'])
                    total_decoder_time = np.sum(self.inference_stats['decoder_times'])

                    print(f"\n  Decoder Time (Total):      {total_decoder_time:.2f} seconds")
                    print(f"  Decoder Time (Average):    {avg_decoder_time:.4f} seconds/step")
                    print(f"  Decoder Time (Median):     {median_decoder_time:.4f} seconds/step")

                    if self.inference_stats['inference_times']:
                        decoder_pct = (avg_decoder_time / avg_inference_time * 100) if avg_inference_time > 0 else 0
                        print(f"  Decoder Percentage:        {decoder_pct:.1f}% of total")

                # Memory Statistics
                print("\n--- MEMORY STATISTICS ---")
                if self.inference_stats['memory_allocated']:
                    avg_memory_allocated = np.mean(self.inference_stats['memory_allocated'])
                    max_memory_allocated = np.max(self.inference_stats['memory_allocated'])
                    min_memory_allocated = np.min(self.inference_stats['memory_allocated'])
                    print(f"  GPU Memory Allocated:")
                    print(f"    Average: {avg_memory_allocated:.1f} MB")
                    print(f"    Peak:    {max_memory_allocated:.1f} MB")
                    print(f"    Min:     {min_memory_allocated:.1f} MB")

                if self.inference_stats['memory_reserved']:
                    avg_memory_reserved = np.mean(self.inference_stats['memory_reserved'])
                    max_memory_reserved = np.max(self.inference_stats['memory_reserved'])
                    min_memory_reserved = np.min(self.inference_stats['memory_reserved'])
                    print(f"\n  GPU Memory Reserved:")
                    print(f"    Average: {avg_memory_reserved:.1f} MB")
                    print(f"    Peak:    {max_memory_reserved:.1f} MB")
                    print(f"    Min:     {min_memory_reserved:.1f} MB")

                # Gaussian Statistics
                print("\n--- MODEL STATISTICS ---")
                if self.inference_stats['gaussian_counts']:
                    avg_gaussian_count = np.mean(self.inference_stats['gaussian_counts'])
                    median_gaussian_count = np.median(self.inference_stats['gaussian_counts'])
                    min_gaussian_count = np.min(self.inference_stats['gaussian_counts'])
                    max_gaussian_count = np.max(self.inference_stats['gaussian_counts'])
                    std_gaussian_count = np.std(self.inference_stats['gaussian_counts'])
                    print(f"  Gaussian Points:")
                    print(f"    Average: {avg_gaussian_count:.0f}")
                    print(f"    Median:  {median_gaussian_count:.0f}")
                    print(f"    Std Dev: {std_gaussian_count:.0f}")
                    print(f"    Min/Max: {min_gaussian_count:.0f} / {max_gaussian_count:.0f}")

                # Quality Metrics Summary
                if self.test_step_outputs:
                    print("\n--- QUALITY METRICS ---")
                    if 'psnr' in self.test_step_outputs and self.test_step_outputs['psnr']:
                        psnr_values = self.test_step_outputs['psnr']
                        print(f"  PSNR:   {np.mean(psnr_values):.4f} (± {np.std(psnr_values):.4f})")
                    if 'ssim' in self.test_step_outputs and self.test_step_outputs['ssim']:
                        ssim_values = self.test_step_outputs['ssim']
                        print(f"  SSIM:   {np.mean(ssim_values):.4f} (± {np.std(ssim_values):.4f})")
                    if 'lpips' in self.test_step_outputs and self.test_step_outputs['lpips']:
                        lpips_values = self.test_step_outputs['lpips']
                        print(f"  LPIPS:  {np.mean(lpips_values):.4f} (± {np.std(lpips_values):.4f})")

                print(f"\nTotal Test Steps: {self.inference_stats['step_count']}")
                print("=" * 80)

                # Save detailed statistics to file
                stats_summary = {
                    'total_steps': self.inference_stats['step_count'],
                    'memory_stats': {
                        'avg_allocated_mb': float(np.mean(self.inference_stats['memory_allocated'])) if self.inference_stats['memory_allocated'] else 0,
                        'peak_allocated_mb': float(np.max(self.inference_stats['memory_allocated'])) if self.inference_stats['memory_allocated'] else 0,
                        'min_allocated_mb': float(np.min(self.inference_stats['memory_allocated'])) if self.inference_stats['memory_allocated'] else 0,
                        'avg_reserved_mb': float(np.mean(self.inference_stats['memory_reserved'])) if self.inference_stats['memory_reserved'] else 0,
                        'peak_reserved_mb': float(np.max(self.inference_stats['memory_reserved'])) if self.inference_stats['memory_reserved'] else 0,
                        'min_reserved_mb': float(np.min(self.inference_stats['memory_reserved'])) if self.inference_stats['memory_reserved'] else 0,
                    },
                    'inference_time_stats': {
                        'total_time_seconds': float(np.sum(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'avg_time_per_step': float(np.mean(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'median_time_per_step': float(np.median(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'std_dev': float(np.std(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'min_time': float(np.min(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'max_time': float(np.max(self.inference_stats['inference_times'])) if self.inference_stats['inference_times'] else 0,
                        'fps': float(1.0 / np.mean(self.inference_stats['inference_times'])) if (self.inference_stats['inference_times'] and np.mean(self.inference_stats['inference_times']) > 0) else 0,
                    },
                    'encoder_time_stats': {
                        'total_time_seconds': float(np.sum(self.inference_stats['encoder_times'])) if ('encoder_times' in self.inference_stats and self.inference_stats['encoder_times']) else 0,
                        'avg_time_per_step': float(np.mean(self.inference_stats['encoder_times'])) if ('encoder_times' in self.inference_stats and self.inference_stats['encoder_times']) else 0,
                        'median_time_per_step': float(np.median(self.inference_stats['encoder_times'])) if ('encoder_times' in self.inference_stats and self.inference_stats['encoder_times']) else 0,
                        'percentage_of_total': float((np.mean(self.inference_stats['encoder_times']) / np.mean(self.inference_stats['inference_times']) * 100)) if ('encoder_times' in self.inference_stats and self.inference_stats['encoder_times'] and self.inference_stats['inference_times'] and np.mean(self.inference_stats['inference_times']) > 0) else 0,
                    },
                    'decoder_time_stats': {
                        'total_time_seconds': float(np.sum(self.inference_stats['decoder_times'])) if ('decoder_times' in self.inference_stats and self.inference_stats['decoder_times']) else 0,
                        'avg_time_per_step': float(np.mean(self.inference_stats['decoder_times'])) if ('decoder_times' in self.inference_stats and self.inference_stats['decoder_times']) else 0,
                        'median_time_per_step': float(np.median(self.inference_stats['decoder_times'])) if ('decoder_times' in self.inference_stats and self.inference_stats['decoder_times']) else 0,
                        'percentage_of_total': float((np.mean(self.inference_stats['decoder_times']) / np.mean(self.inference_stats['inference_times']) * 100)) if ('decoder_times' in self.inference_stats and self.inference_stats['decoder_times'] and self.inference_stats['inference_times'] and np.mean(self.inference_stats['inference_times']) > 0) else 0,
                    },
                    'gaussian_stats': {
                        'avg_count': float(np.mean(self.inference_stats['gaussian_counts'])) if self.inference_stats['gaussian_counts'] else 0,
                        'median_count': float(np.median(self.inference_stats['gaussian_counts'])) if self.inference_stats['gaussian_counts'] else 0,
                        'std_dev': float(np.std(self.inference_stats['gaussian_counts'])) if self.inference_stats['gaussian_counts'] else 0,
                        'min_count': float(np.min(self.inference_stats['gaussian_counts'])) if self.inference_stats['gaussian_counts'] else 0,
                        'max_count': float(np.max(self.inference_stats['gaussian_counts'])) if self.inference_stats['gaussian_counts'] else 0,
                    },
                    'quality_metrics': {
                        'psnr': {
                            'mean': float(np.mean(self.test_step_outputs.get('psnr', [0]))) if self.test_step_outputs.get('psnr') else 0,
                            'std': float(np.std(self.test_step_outputs.get('psnr', [0]))) if self.test_step_outputs.get('psnr') else 0,
                        },
                        'ssim': {
                            'mean': float(np.mean(self.test_step_outputs.get('ssim', [0]))) if self.test_step_outputs.get('ssim') else 0,
                            'std': float(np.std(self.test_step_outputs.get('ssim', [0]))) if self.test_step_outputs.get('ssim') else 0,
                        },
                        'lpips': {
                            'mean': float(np.mean(self.test_step_outputs.get('lpips', [0]))) if self.test_step_outputs.get('lpips') else 0,
                            'std': float(np.std(self.test_step_outputs.get('lpips', [0]))) if self.test_step_outputs.get('lpips') else 0,
                        }
                    }
                }

                with (out_dir / "inference_stats_summary.json").open("w") as f:
                    json.dump(stats_summary, f, indent=2)

            for metric_name, metric_scores in self.test_step_outputs.items():
                avg_scores = sum(metric_scores) / len(metric_scores)
                saved_scores[metric_name] = avg_scores
                print(metric_name, avg_scores)
                with (out_dir / f"scores_{metric_name}_all.json").open("w") as f:
                    json.dump(metric_scores, f)
                metric_scores.clear()

            for tag, times in self.benchmarker.execution_times.items():
                times = times[int(self.time_skip_steps_dict[tag]) :]
                saved_scores[tag] = [len(times), np.mean(times)]
                print(
                    f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call"
                )
                self.time_skip_steps_dict[tag] = 0

            with (out_dir / f"scores_all_avg.json").open("w") as f:
                json.dump(saved_scores, f)
            self.benchmarker.clear_history()
        else:
            self.benchmarker.dump(out_dir / "benchmark.json")
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.summarize()

    @rank_zero_only
    def validation_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)

        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {[a[:20] for a in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}"
            )

        # Render Gaussians.
        b, _, _, h, w = batch["target"]["image"].shape
        assert b == 1
        gaussians_softmax = self.encoder(
            batch["context"],
            self.global_step,
            deterministic=False,
            return_projection_features=not self.train_cfg.no_log_projections,
        )

        pred_depths = None
        projection_features = None

        encoder_output = gaussians_softmax
        if isinstance(gaussians_softmax, dict):
            pred_depths = gaussians_softmax["depths"]
            projection_features = gaussians_softmax.get("projection_features", None)
            if "depth" in batch["context"]:
                depth_gt = batch["context"]["depth"]  # [B, V, H, W]
            gaussians_softmax = gaussians_softmax["gaussians"]

        if not self.train_cfg.forward_depth_only:
            render_extrinsics, render_intrinsics, _ = self._render_target_cameras(
                batch, encoder_output
            )
            output_softmax = self.decoder.forward(
                gaussians_softmax,
                render_extrinsics,
                render_intrinsics,
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
            )
            rgb_softmax = output_softmax.color[0]

            # Compute validation metrics.
            rgb_gt = batch["target"]["image"][0]
            for tag, rgb in zip(("val",), (rgb_softmax,)):
                psnr = compute_psnr(rgb_gt, rgb).mean()
                self.log(f"val/psnr_{tag}", psnr)
                lpips = compute_lpips(
                    rgb_gt,
                    rgb,
                    self.train_cfg.validation_lpips_metric_max_dim,
                ).mean()
                self.log(f"val/lpips_{tag}", lpips)
                ssim = compute_ssim(rgb_gt, rgb).mean()
                self.log(f"val/ssim_{tag}", ssim)

        # Everything below is drawn, not measured.  The metrics above run on
        # every validation batch; the pictures run on the first few, because a
        # validation pass has fifty of them and each one is a full-resolution
        # tile per view plus, when videos are on, ninety rendered frames.
        cap = int(self.train_cfg.viz_max_scenes)
        visualize = cap <= 0 or batch_idx < cap

        # viz depth
        if visualize and pred_depths is not None:
            # only visualize predicted depth
            pred_depths = pred_depths[0]  # [V, H, W]

            # gaussian downsample
            if pred_depths.shape[1:] != batch["context"]["image"].shape[-2:]:
                pred_depths = F.interpolate(
                    pred_depths.unsqueeze(1),
                    size=batch["context"]["image"].shape[-2:],
                    mode="bilinear",
                    align_corners=True,
                ).squeeze(1)

            inverse_depth_pred = 1.0 / pred_depths

            concat = []
            for i in range(inverse_depth_pred.size(0)):
                concat.append(inverse_depth_pred[i])

            concat = torch.cat(concat, dim=1)  # [H, W*N]

            depth_viz = viz_depth_tensor(concat.cpu().detach())  # [3, H, W*N]

            # also concat images
            input_images = batch["context"]["image"][0]  # [N, 3, H, W]
            concat_img = [img for img in input_images]
            concat_img = torch.cat(concat_img, dim=-1) * 255  # [3, H, W*N]

            concat = torch.cat(
                (concat_img.cpu().detach(), depth_viz), dim=1
            )  # [3, H*2, W*N]

            self.logger.log_image(
                "depth",
                [concat],
                step=self.global_step,
                caption=batch["scene"],
            )

        if visualize and not self.train_cfg.forward_depth_only:
            # THE INPUTS GET THEIR OWN PANEL.  They used to be the first column
            # of the comparison strip, and that column was indexed by CONTEXT
            # view while the other three were indexed by TARGET view.  The two
            # counts differ -- thirty-two against sixteen is the common case --
            # so `hcat` padded the short columns and a row of the strip was not
            # one viewpoint.  Anyone reading it across was comparing an input
            # to somebody else's prediction.  Split apart, the comparison strip
            # is exactly the target views, one per row, and this panel is
            # exactly the inputs, also one per row.
            self.logger.log_image(
                "context",
                [
                    prep_image(
                        add_border(
                            add_label(
                                vcat(*batch["context"]["image"][0]),
                                "Context (Input)",
                            )
                        )
                    )
                ],
                step=self.global_step,
                caption=batch["scene"],
            )

            # Construct comparison image.
            columns = [
                add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                add_label(vcat(*rgb_softmax), "Target (Prediction)"),
            ]
            # The `depth` panel logged above is the frozen frontend's per-pixel
            # prediction for the context views -- the geometry the model was
            # handed.  This column is what the Gaussians themselves rasterise
            # into the target views, which is the geometry the model produced.
            rendered_depth = self.decoder.render_depth(
                gaussians_softmax,
                render_extrinsics,
                render_intrinsics,
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                "depth",
            )
            columns.append(
                add_label(
                    vcat(*colour_map_depth(rendered_depth[0])),
                    "Target (Rendered Depth)",
                )
            )
            comparison = hcat(*columns)
            self.logger.log_image(
                "comparison",
                [prep_image(add_border(comparison))],
                step=self.global_step,
                caption=batch["scene"],
            )

            if not self.train_cfg.no_log_projections:
                # Render projections and construct projection image.
                projections = hcat(
                    *render_projections(
                        gaussians_softmax,
                        256,
                        extra_label="(Prediction)",
                    )[0]
                )
                self.logger.log_image(
                    "projection",
                    [prep_image(add_border(projections))],
                    step=self.global_step,
                )

                # Draw cameras.
                cameras = hcat(*render_cameras(batch, 256))
                self.logger.log_image(
                    "cameras", [prep_image(add_border(cameras))], step=self.global_step
                )

            if self.encoder_visualizer is not None:
                for k, image in self.encoder_visualizer.visualize(
                    batch["context"], self.global_step
                ).items():
                    self.logger.log_image(k, [prep_image(image)], step=self.global_step)

            # Log projection features visualization (DINO-style)
            if (
                not self.train_cfg.no_log_projections
                and projection_features is not None
            ):
                try:
                    num_views = batch["context"]["image"].shape[1]
                    feature_viz = concat_feature_visualizations(
                        projection_features,
                        batch["context"]["image"],
                        num_views=num_views,
                    )
                    self.logger.log_image(
                        "projection_features",
                        [feature_viz],
                        step=self.global_step,
                        caption=["Row1:Input|Row2:Attention|Row3:CosSim|Row4:PCA"]
                    )
                except Exception as e:
                    import traceback
                    print(f"Warning: Failed to create feature visualization: {e}")
                    traceback.print_exc()

            # Run video validation step.
            if not self.train_cfg.no_viz_video:
                self.render_video_interpolation(batch, gaussians=gaussians_softmax)
                self.render_video_wobble(batch, gaussians=gaussians_softmax)
                if self.train_cfg.extended_visualization:
                    self.render_video_interpolation_exaggerated(
                        batch, gaussians=gaussians_softmax
                    )

    def on_validation_epoch_end(self) -> None:
        """hack to run the full validation"""
        if self.trainer.sanity_checking and self.global_rank == 0:
            print(self.encoder)  # log the model to wandb log files

        if (not self.trainer.sanity_checking) and self.eval_data_cfgs:
            self.eval_cnt = self.eval_cnt + 1
            if should_run_fixed_evaluation(
                global_step=int(self.global_step),
                every_n_val=self.train_cfg.eval_model_every_n_val,
                val_check_interval=getattr(
                    self.trainer,
                    "val_check_interval",
                    None,
                ),
                check_val_every_n_epoch=getattr(
                    self.trainer,
                    "check_val_every_n_epoch",
                    None,
                ),
                fallback_ordinal=self.eval_cnt,
            ):
                # backup current ckpt before running full test sets eval
                if self.train_cfg.eval_save_model:
                    ckpt_saved_path = (
                        self.trainer.checkpoint_callback.format_checkpoint_name(
                            dict(
                                epoch=self.trainer.current_epoch,
                                step=self.trainer.global_step,
                            )
                        )
                    )
                    backup_dir = str(
                        Path(ckpt_saved_path).parent.parent / "checkpoints_backups"
                    )
                    if self.global_rank == 0:
                        os.makedirs(backup_dir, exist_ok=True)
                    ckpt_saved_path = os.path.join(
                        backup_dir, os.path.basename(ckpt_saved_path)
                    )
                    # call save_checkpoint on ALL process as suggested by pytorch_lightning
                    self.trainer.save_checkpoint(
                        ckpt_saved_path,
                        weights_only=True,
                    )
                    if self.global_rank == 0:
                        print(f"backup model to {ckpt_saved_path}.")

                # run full test sets eval on rank=0 device
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()
                self.run_full_test_sets_eval()
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()

    @rank_zero_only
    def run_full_test_sets_eval(self) -> None:
        for protocol_tag, dataset_cfg in self.eval_data_cfgs:
            self._run_fixed_eval_protocol(protocol_tag, dataset_cfg)

    def _run_fixed_eval_protocol(
        self,
        protocol_tag: str | None,
        dataset_cfg: DatasetCfg,
    ) -> None:
        start_t = time.time()

        pred_depths = None
        depth_gt = None

        full_testsets = self.trainer.datamodule.test_dataloader(
            dataset_cfg=dataset_cfg,
            shard=False,
        )
        display_tag = protocol_tag or "legacy"
        print(
            f"Running fixed evaluation protocol {display_tag!r} on "
            f"{min(len(full_testsets), self.train_cfg.eval_data_length)} samples"
        )
        scores_dict = {}

        if not self.train_cfg.forward_depth_only:
            for score_tag in ("psnr", "ssim", "lpips"):
                scores_dict[score_tag] = {}
                for method_tag in ("deterministic", "probabilistic"):
                    scores_dict[score_tag][method_tag] = []

        # evaluate depth
        if self.train_cfg.viz_depth:
            for score_tag in ("abs_rel", "rmse", "a1"):
                scores_dict[score_tag] = {}
                for method_tag in ("deterministic", "probabilistic"):
                    scores_dict[score_tag][method_tag] = []

        self.benchmarker.clear_history()
        time_skip_first_n_steps = min(
            self.train_cfg.eval_time_skip_steps, len(full_testsets)
        )
        time_skip_steps_dict = {"encoder": 0, "decoder": 0}
        for batch_idx, batch in tqdm(
            enumerate(full_testsets),
            total=min(len(full_testsets), self.train_cfg.eval_data_length),
        ):
            if batch_idx >= self.train_cfg.eval_data_length:
                break

            batch = self.data_shim(batch)
            batch = self.transfer_batch_to_device(batch, self.device, dataloader_idx=0)

            # Render Gaussians.
            b, v, _, h, w = batch["target"]["image"].shape
            assert b == 1
            if batch_idx < time_skip_first_n_steps:
                time_skip_steps_dict["encoder"] += 1
                time_skip_steps_dict["decoder"] += v

            with self.benchmarker.time("encoder"):
                gaussians_probabilistic = self.encoder(
                    batch["context"],
                    self.global_step,
                    deterministic=False,
                )

                if isinstance(gaussians_probabilistic, dict):
                    pred_depths = gaussians_probabilistic["depths"]
                    if "depth" in batch["context"]:
                        depth_gt = batch["context"]["depth"]
                    gaussians_probabilistic = gaussians_probabilistic["gaussians"]

            if not self.train_cfg.forward_depth_only:
                with self.benchmarker.time("decoder", num_calls=v):
                    output_probabilistic = self.decoder.forward(
                        gaussians_probabilistic,
                        batch["target"]["extrinsics"],
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )
                rgbs = [output_probabilistic.color[0]]
                tags = ["probabilistic"]

                if self.train_cfg.eval_deterministic:
                    gaussians_deterministic = self.encoder(
                        batch["context"],
                        self.global_step,
                        deterministic=True,
                    )
                    output_deterministic = self.decoder.forward(
                        gaussians_deterministic,
                        batch["target"]["extrinsics"],
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )
                    rgbs.append(output_deterministic.color[0])
                    tags.append("deterministic")

                # Compute validation metrics.
                rgb_gt = batch["target"]["image"][0]
                for tag, rgb in zip(tags, rgbs):
                    scores_dict["psnr"][tag].append(
                        compute_psnr(rgb_gt, rgb).mean().item()
                    )
                    scores_dict["lpips"][tag].append(
                        compute_lpips(
                            rgb_gt,
                            rgb,
                            self.train_cfg.validation_lpips_metric_max_dim,
                        ).mean().item()
                    )
                    scores_dict["ssim"][tag].append(
                        compute_ssim(rgb_gt, rgb).mean().item()
                    )

        # summarise scores and log to logger
        for score_tag, methods in scores_dict.items():
            for method_tag, cur_scores in methods.items():
                if len(cur_scores) > 0:
                    cur_mean = sum(cur_scores) / len(cur_scores)
                    metric_name = fixed_eval_metric_name(
                        protocol_tag,
                        score_tag,
                        method_tag,
                    )
                    self.log(metric_name, cur_mean)
                    print(f"{metric_name}: {cur_mean:.6f}")
        # summarise run time
        for tag, times in self.benchmarker.execution_times.items():
            times = times[int(time_skip_steps_dict[tag]) :]
            print(f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call")
            runtime_name = (
                f"test/runtime_avg_{tag}"
                if protocol_tag is None
                else f"test/{protocol_tag}/runtime_avg_{tag}"
            )
            self.log(runtime_name, np.mean(times))
        self.benchmarker.clear_history()

        overall_eval_time = time.time() - start_t
        print(f"Eval total time cost: {overall_eval_time:.3f}s")
        runtime_all_name = (
            "test/runtime_all"
            if protocol_tag is None
            else f"test/{protocol_tag}/runtime_all"
        )
        self.log(runtime_all_name, overall_eval_time)

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample, gaussians=None) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                batch["context"]["extrinsics"][:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(
            batch, trajectory_fn, "wobble", num_frames=60, gaussians=gaussians
        )

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample, gaussians=None) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(
            batch, trajectory_fn, "rgb", gaussians=gaussians
        )

    @rank_zero_only
    def render_video_interpolation_exaggerated(
        self, batch: BatchedExample, gaussians=None
    ) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
            gaussians=gaussians,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: TrajectoryFn,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
        gaussians=None,
    ) -> None:
        # Render probabilistic estimate of scene.
        # `gaussians` lets the caller hand over the ones it has already built
        # from this very batch.  Validation used to encode the same context
        # three times -- once for the metrics, once per video -- and the
        # frontend is the expensive half of the step.
        if gaussians is None:
            gaussians_prob = self.encoder(batch["context"], self.global_step, False)
        else:
            gaussians_prob = gaussians
        # gaussians_det = self.encoder(batch["context"], self.global_step, True)

        if isinstance(gaussians_prob, dict):
            gaussians_prob = gaussians_prob["gaussians"]

        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)

        _, _, _, h, w = batch["context"]["image"].shape

        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output_prob = self.decoder.forward(
            gaussians_prob, extrinsics, intrinsics, near, far, (h, w), "depth"
        )
        images_prob = [
            vcat(rgb, depth)
            for rgb, depth in zip(
                output_prob.color[0], colour_map_depth(output_prob.depth[0])
            )
        ]

        images = [
            add_border(
                hcat(
                    add_label(image_prob, "Prediction"),
                )
            )
            for image_prob, _ in zip(images_prob, images_prob)
        ]

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]

        # This used to hand the frames to wandb, which is disabled in every
        # recipe here, inside a block that was commented out anyway -- so the
        # trajectory was rendered and then dropped.  The logger writes it now.
        log_video = getattr(self.logger, "log_video", None)
        if log_video is None:
            return
        # A PICTURE MAY NOT KILL A RUN.  `write_video_frames` raises on purpose
        # when ffmpeg leaves no `moov` index or when the copy onto the output
        # mount fails, and that is the right behaviour for the writer -- a
        # silently unplayable mp4 is worse than a loud one.  It is the wrong
        # behaviour HERE.  `log_video` is `@rank_zero_only`, so a raise happens
        # on rank 0 and on no other rank: the other seven walk into the next
        # collective and wait for a process that is already unwinding, and the
        # job dies on the NCCL timeout rather than on the traceback.  This
        # repository has lost two runs to exactly that asymmetry.  The frames
        # are cosmetic and the render above is the expensive half and is already
        # spent, so a failure is printed in full and validation continues.
        try:
            log_video(
                f"video/{name}",
                [video],
                step=self.global_step,
                caption=batch.get("scene"),
                fps=30,
            )
        except Exception as e:  # noqa: BLE001 -- see above: never re-raise here
            import traceback

            print(
                f"Warning: failed to write video/{name} at step "
                f"{self.global_step}: {e}"
            )
            traceback.print_exc()

    def configure_optimizers(self):
        trainable_params = [param for param in self.parameters() if param.requires_grad]
        if not trainable_params:
            raise RuntimeError("Cannot configure an optimizer without trainable parameters")

        vggt_param_ids = {
            id(param) for param in self.encoder.depth_predictor.parameters()
        }
        stem_module = getattr(self.encoder, 'appearance_cnn_stem', None)
        stem_param_ids = (
            {id(param) for param in stem_module.parameters()}
            if stem_module is not None
            else set()
        )
        vggt_params = [
            param for param in trainable_params if id(param) in vggt_param_ids
        ]
        stem_params = [
            param for param in trainable_params if id(param) in stem_param_ids
        ]
        other_params = [
            param for param in trainable_params
            if id(param) not in vggt_param_ids and id(param) not in stem_param_ids
        ]

        param_groups = []
        max_lrs = []
        if vggt_params:
            if self.optimizer_cfg.lr_vggt <= 0:
                raise RuntimeError(
                    "VGGT-Omega has trainable parameters, but optimizer.lr_vggt "
                    f"is {self.optimizer_cfg.lr_vggt}. Set "
                    "checkpointing.freeze_vggt=true to freeze the backbone, or "
                    "set optimizer.lr_vggt to a positive learning rate."
                )
            param_groups.append(
                {
                    "params": vggt_params,
                    "lr": self.optimizer_cfg.lr_vggt,
                }
            )
            max_lrs.append(self.optimizer_cfg.lr_vggt)

        if stem_params:
            lr_stem = (
                float(self.optimizer_cfg.lr_stem)
                if getattr(self.optimizer_cfg, 'lr_stem', None) is not None
                else float(self.optimizer_cfg.lr)
            )
            param_groups.append({'params': stem_params, 'lr': lr_stem})
            max_lrs.append(lr_stem)

        if other_params:
            param_groups.append(
                {
                    "params": other_params,
                    "lr": self.optimizer_cfg.lr,
                }
            )
            max_lrs.append(self.optimizer_cfg.lr)

        betas = [float(beta) for beta in self.optimizer_cfg.betas]
        if len(betas) != 2 or not all(0.0 <= beta < 1.0 for beta in betas):
            raise ValueError(
                "optimizer.betas must be two numbers in [0, 1), got "
                f"{self.optimizer_cfg.betas!r}"
            )
        use_fused = bool(getattr(self.optimizer_cfg, "fused", False)) and torch.cuda.is_available()
        if use_fused:
            # Split 1D bias/norm params into weight_decay=0.0 groups & use CUDA fused AdamW
            split_groups = []
            split_max_lrs = []
            for grp, mlr in zip(param_groups, max_lrs):
                decay_p = [p for p in grp["params"] if p.ndim >= 2]
                nodecay_p = [p for p in grp["params"] if p.ndim < 2]
                if decay_p:
                    split_groups.append({"params": decay_p, "lr": grp["lr"], "weight_decay": self.optimizer_cfg.weight_decay})
                    split_max_lrs.append(mlr)
                if nodecay_p:
                    split_groups.append({"params": nodecay_p, "lr": grp["lr"], "weight_decay": 0.0})
                    split_max_lrs.append(mlr)
            param_groups, max_lrs = split_groups, split_max_lrs
            optimizer = optim.AdamW(
                param_groups,
                betas=(betas[0], betas[1]),
                fused=True,
            )
        else:
            optimizer = optim.AdamW(
                param_groups,
                weight_decay=self.optimizer_cfg.weight_decay,
                foreach=self.optimizer_cfg.foreach,
                betas=(betas[0], betas[1]),
            )
        configured_total_steps = self.optimizer_cfg.total_steps
        if configured_total_steps is None:
            total_steps = self.trainer.max_steps + 10
        else:
            if (
                isinstance(configured_total_steps, bool)
                or not isinstance(configured_total_steps, int)
                or configured_total_steps <= 0
            ):
                raise ValueError(
                    "optimizer.total_steps must be a positive integer or null, got "
                    f"{configured_total_steps!r}"
                )
            if configured_total_steps <= self.trainer.max_steps:
                raise ValueError(
                    "optimizer.total_steps must be greater than trainer.max_steps "
                    f"({self.trainer.max_steps}), got {configured_total_steps}"
                )
            total_steps = configured_total_steps
        if (
            isinstance(self.optimizer_cfg.warm_up_steps, bool)
            or not isinstance(self.optimizer_cfg.warm_up_steps, int)
            or not 0 < self.optimizer_cfg.warm_up_steps < total_steps
        ):
            raise ValueError(
                "optimizer.warm_up_steps must be a positive integer smaller than "
                f"optimizer.total_steps ({total_steps}), got "
                f"{self.optimizer_cfg.warm_up_steps!r}"
            )
        warm_up_steps = self.optimizer_cfg.warm_up_steps

        # OneCycleLR starts at max_lr / div_factor and ends at
        # max_lr / (div_factor * final_div_factor).  Both defaults below are
        # torch's, so an arm that says nothing gets exactly the schedule the
        # sealed arms trained under.
        div_factor = 25.0
        final_div_factor = 1.0e4
        final_lr_ratio = self.optimizer_cfg.final_lr_ratio
        if final_lr_ratio is not None:
            if not 0.0 < float(final_lr_ratio) < 1.0:
                raise ValueError(
                    "optimizer.final_lr_ratio must lie strictly between 0 and 1, "
                    f"got {final_lr_ratio!r}"
                )
            final_div_factor = 1.0 / (float(final_lr_ratio) * div_factor)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lrs,
            total_steps,
            pct_start=warm_up_steps / total_steps,
            cycle_momentum=False,
            anneal_strategy="cos",
            div_factor=div_factor,
            final_div_factor=final_div_factor,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
