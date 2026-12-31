import math
import os
from dataclasses import dataclass
from typing import Optional

import MinkowskiEngine as ME
import torch
from einops import rearrange, repeat

from ....geometry.projection import get_world_rays, sample_image_grid


_SPATIAL_HASH_MODULUS = 2_147_483_647
_SPATIAL_HASH_COEFFICIENTS = (73_856_093, 19_349_663, 83_492_791)

# How much rounding slack the surface-medoid comparison allows when deciding which
# rows tie with their voxel's minimum score, expressed in ULPs of the score dtype
# rather than in absolute units.  See `_select_confidence_medoid_indices`: the
# absolute `1.e-12` this replaces was between 1e-5 and 1e-9 of a single fp32 ULP
# across the range this score takes, which made the comparison an exact equality
# test and let a one-ULP disagreement between the reduction and the comparison
# strand a whole voxel.  Eight ULPs is enough to absorb that while staying far
# below the gap between genuinely distinct scores.
_SURFACE_MEDOID_TOLERANCE_ULPS = 8


@dataclass(frozen=True)
class RepresentativeRegressionInputs:
    """Observed rows retained for a per-representative Gaussian regressor.

    ``omega_features`` are the complete primary projection channels supplied as
    ``out``. Local pooling may replace only their configured leading Omega
    channels; all other fields remain tied to the observed representative row.
    ``support`` has five channels: normalized log pixel count, unique-view
    fraction, source-view pixel fraction, source-view confidence-mass fraction,
    and same-source representative fraction. Floating-point fields are zero for
    inactive slots; provenance uses ``-1``. Optional ``local_geometry_statistics``
    contains weighted local displacement mean, twice its standard deviation,
    and signed cluster mass fraction in seven float32 channels.
    """

    omega_features: torch.Tensor
    rgb: Optional[torch.Tensor]
    local_xyz: torch.Tensor
    confidence: torch.Tensor
    source_view_directions: torch.Tensor
    support: torch.Tensor
    validity: torch.Tensor
    source_indices: torch.Tensor
    source_view_ids: torch.Tensor
    local_geometry_statistics: Optional[torch.Tensor] = None



def _fast_unique_4d_coords(
    batch_indices: torch.Tensor,
    quantized_coords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast 1D int64-packed torch.unique for [N, 4] integer voxel coords.

    Falls back to torch.unique(dim=0) if axis spans exceed 2^20 or batch >= 16.
    """
    if quantized_coords.numel() == 0:
        empty = quantized_coords.new_zeros((0, 4), dtype=torch.long)
        return empty, batch_indices.new_zeros((0,), dtype=torch.long), batch_indices.new_zeros((0,), dtype=torch.long)
    b_col = batch_indices.to(torch.int64)
    q_i64 = quantized_coords.to(torch.int64)
    q_min = q_i64.amin(dim=0)
    q_shifted = q_i64 - q_min
    q_max = q_shifted.amax(dim=0)
    # 20 bits per spatial axis (span < 1,048,576) + 3 bits batch (b < 8) fits safely in signed int64
    if int(q_max.max().item()) < (1 << 20) and int(b_col.max().item()) < 8:
        key = (
            (b_col << 60)
            | (q_shifted[:, 0] << 40)
            | (q_shifted[:, 1] << 20)
            | q_shifted[:, 2]
        )
        uniq_key, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        mask20 = (1 << 20) - 1
        ub = (uniq_key >> 60) & 7
        ux = ((uniq_key >> 40) & mask20) + q_min[0]
        uy = ((uniq_key >> 20) & mask20) + q_min[1]
        uz = (uniq_key & mask20) + q_min[2]
        uniq_coords = torch.stack((ub, ux, uy, uz), dim=1)
        return uniq_coords, inv, cnt
    combined_coords = torch.cat((b_col.unsqueeze(1), q_i64), dim=1)
    return torch.unique(combined_coords, dim=0, return_inverse=True, return_counts=True)


def _nyquist_content_bandwidth(
    images: torch.Tensor,
    depth: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Parameter-free per-pixel normalized local signal bandwidth in (0, 1].

    Combines per-view median-normalized RGB gradient and log-depth gradient.
    Smooth flat regions have bandwidth < 1 and coarsen dyadically; textured or
    depth-discontinuity regions clamp to 1 and preserve full projective edge e0.
    """
    b, v, _, h, w = images.shape
    im = images.reshape(b * v, 3, h, w).float()
    gx = torch.nn.functional.pad(torch.abs(im[:, :, :, 2:] - im[:, :, :, :-2]), (1, 1, 0, 0))
    gy = torch.nn.functional.pad(torch.abs(im[:, :, 2:, :] - im[:, :, :-2, :]), (0, 0, 1, 1))
    rgb_g = (gx + gy).mean(dim=1)
    ld = torch.log(depth.reshape(b * v, h, w).float().clamp_min(1e-3))
    dgx = torch.nn.functional.pad(torch.abs(ld[:, :, 2:] - ld[:, :, :-2]), (1, 1, 0, 0))
    dgy = torch.nn.functional.pad(torch.abs(ld[:, 2:, :] - ld[:, :-2, :]), (0, 0, 1, 1))
    dep_g = dgx + dgy
    # 3x3 local average suppresses single-pixel sensor noise
    rgb_s = torch.nn.functional.avg_pool2d(rgb_g.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
    dep_s = torch.nn.functional.avg_pool2d(dep_g.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
    rgb_med = rgb_s.flatten(1).median(dim=1).values[:, None, None].clamp_min(1e-5)
    dep_med = dep_s.flatten(1).median(dim=1).values[:, None, None].clamp_min(1e-5)
    rgb_n = rgb_s / rgb_med
    dep_n = dep_s / dep_med
    if mode == "nyquist_geom":
        g = torch.sqrt((rgb_n * dep_n).clamp_min(1e-8))
    elif mode == "nyquist_mean":
        g = 0.5 * (rgb_n + dep_n)
    elif mode == "nyquist_max":
        g = torch.maximum(rgb_n, dep_n)
    else:
        raise ValueError(f"Unsupported voxel_level_content_mode: {mode!r}")
    return g.clamp(min=1e-3, max=1.0).reshape(-1)


def _spatial_hash(coordinates: torch.Tensor) -> torch.Tensor:
    """Return a deterministic, spatially distributed hash for integer XYZs."""
    coordinates = coordinates.to(torch.int64)
    coefficients = coordinates.new_tensor(_SPATIAL_HASH_COEFFICIENTS)
    remainders = torch.remainder(coordinates, _SPATIAL_HASH_MODULUS)
    return torch.remainder(
        (remainders * coefficients).sum(dim=-1),
        _SPATIAL_HASH_MODULUS,
    )


def _select_voxel_indices(
    unique_coords: torch.Tensor,
    counts: torch.Tensor,
    batch_size: int,
    max_sparse_voxels_per_sample: Optional[int],
    selection_support: Optional[torch.Tensor] = None,
):
    """Select high-support voxels independently for every batch item."""
    if max_sparse_voxels_per_sample is not None and (
        isinstance(max_sparse_voxels_per_sample, bool)
        or not isinstance(max_sparse_voxels_per_sample, int)
        or max_sparse_voxels_per_sample <= 0
    ):
        raise ValueError("max_sparse_voxels_per_sample must be null or a positive integer")

    if selection_support is not None and selection_support.shape != counts.shape:
        raise ValueError("selection_support must have one value per voxel")

    batch_ids = unique_coords[:, 0].long()
    raw_num_voxels = torch.bincount(batch_ids, minlength=batch_size)
    all_indices = torch.arange(unique_coords.shape[0], device=unique_coords.device)

    if max_sparse_voxels_per_sample is None:
        return all_indices, raw_num_voxels, raw_num_voxels.clone()

    selected_per_sample = []
    for batch_index in range(batch_size):
        sample_indices = all_indices[batch_ids == batch_index]
        if sample_indices.numel() > max_sparse_voxels_per_sample:
            # torch.unique returns coordinates lexicographically. A spatial hash avoids
            # retaining only one side of the scene when many voxels have equal support.
            hashes = _spatial_hash(unique_coords[sample_indices, 1:])
            hash_order = torch.argsort(hashes, stable=True)
            support = counts if selection_support is None else selection_support
            support_order = torch.argsort(
                support[sample_indices][hash_order],
                descending=True,
                stable=True,
            )
            sample_indices = sample_indices[
                hash_order[support_order[:max_sparse_voxels_per_sample]]
            ]
        selected_per_sample.append(sample_indices)

    selected_indices = torch.cat(selected_per_sample)
    # Preserve one row mapping for sparse features, projected points, counts, and
    # any auxiliary features aggregated from the same pixels.
    selected_indices = torch.sort(selected_indices).values
    selected_num_voxels = torch.bincount(
        batch_ids[selected_indices],
        minlength=batch_size,
    )
    return selected_indices, raw_num_voxels, selected_num_voxels


def _flatten_image_features(
    features: torch.Tensor,
    *,
    b: int,
    v: int,
    h: int,
    w: int,
    name: str,
) -> torch.Tensor:
    if features.ndim != 4:
        raise ValueError(
            f"{name} must have shape (b * v, c, h, w); got "
            f"{tuple(features.shape)}"
        )
    expected_shape = (b * v, features.shape[1], h, w)
    if tuple(features.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape (b * v, c, h, w); got "
            f"{tuple(features.shape)} for b={b}, v={v}, h={h}, w={w}"
        )
    return rearrange(features, "(b v) c h w -> (b v h w) c", b=b, v=v)


class _ChunkedWeightedVoxelScatterMean(torch.autograd.Function):
    """Memory-optimal chunked FP32 weighted voxel scatter-mean (-8..12 GB VRAM).
    Mathematically identical to FP32 scatter_add_ / denom, without materializing
    [N_points, C] FP32 intermediates in forward or backward.
    """

    @staticmethod
    def forward(
        ctx,
        feats_flat: torch.Tensor,
        selected_inverse_indices: torch.Tensor,
        selected_flat_indices: Optional[torch.Tensor],
        selected_weights: Optional[torch.Tensor],
        denom: torch.Tensor,
        num_voxels: int,
    ) -> torch.Tensor:
        channels = feats_flat.shape[1]
        agg_dtype = (
            torch.float32
            if feats_flat.dtype in (torch.float16, torch.bfloat16)
            else feats_flat.dtype
        )
        out = feats_flat.new_zeros((num_voxels, channels), dtype=agg_dtype)
        n = int(selected_inverse_indices.shape[0])
        chunk = 2_097_152
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            inv_c = selected_inverse_indices[s:e]
            if selected_flat_indices is None:
                x_c = feats_flat[s:e].to(dtype=agg_dtype)
            else:
                x_c = feats_flat[selected_flat_indices[s:e]].to(dtype=agg_dtype)
            if selected_weights is not None:
                x_c = x_c * selected_weights[s:e].to(dtype=agg_dtype).unsqueeze(1)
            out.index_add_(0, inv_c, x_c)
        denom_safe = denom.to(dtype=agg_dtype).clamp_min(1.0e-8)
        ctx.save_for_backward(
            selected_inverse_indices,
            selected_flat_indices if selected_flat_indices is not None else feats_flat.new_empty((0,), dtype=torch.long),
            selected_weights if selected_weights is not None else feats_flat.new_empty((0,), dtype=agg_dtype),
            denom_safe,
        )
        ctx.has_flat_idx = selected_flat_indices is not None
        ctx.has_weights = selected_weights is not None
        ctx.in_shape = feats_flat.shape
        ctx.in_dtype = feats_flat.dtype
        return out / denom_safe.unsqueeze(1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        inv, flat_idx, weights, denom_safe = ctx.saved_tensors
        grad_norm = grad_out.to(dtype=denom_safe.dtype) / denom_safe.unsqueeze(1)
        grad_feats = grad_out.new_zeros(ctx.in_shape, dtype=ctx.in_dtype)
        n = int(inv.shape[0])
        chunk = 2_097_152
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            g_c = grad_norm[inv[s:e]]
            if ctx.has_weights:
                g_c = g_c * weights[s:e].to(dtype=g_c.dtype).unsqueeze(1)
            g_c = g_c.to(dtype=ctx.in_dtype)
            if not ctx.has_flat_idx:
                grad_feats[s:e] = g_c
            else:
                grad_feats.index_copy_(0, flat_idx[s:e], g_c)
        return grad_feats, None, None, None, None, None


def _aggregate_voxel_features(
    features_flat: torch.Tensor,
    selected_inverse_indices: torch.Tensor,
    selected_points_mask: Optional[torch.Tensor],
    selected_counts: torch.Tensor,
    point_weights: Optional[torch.Tensor] = None,
    voxel_weight_sums: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Average flattened pixel features using an existing voxel projection map."""
    num_voxels = int(selected_counts.shape[0])
    agg_dtype = (
        torch.float32
        if features_flat.dtype in (torch.float16, torch.bfloat16)
        else features_flat.dtype
    )
    selected_weights = None
    if point_weights is not None:
        selected_weights = (
            point_weights
            if selected_points_mask is None
            else point_weights[selected_points_mask]
        )
        if selected_weights.shape != selected_inverse_indices.shape:
            raise RuntimeError("Voxel weights do not match the projection map")
    if selected_weights is None:
        denominator = selected_counts.to(dtype=agg_dtype)
    elif voxel_weight_sums is None:
        denominator = features_flat.new_zeros(num_voxels, dtype=agg_dtype)
        denominator.index_add_(0, selected_inverse_indices, selected_weights.to(dtype=agg_dtype))
    else:
        denominator = voxel_weight_sums.to(dtype=agg_dtype)

    if selected_weights is None or not selected_weights.requires_grad:
        flat_idx = None
        if selected_points_mask is not None:
            flat_idx = selected_points_mask.nonzero(as_tuple=False).squeeze(1)
            if flat_idx.shape[0] != selected_inverse_indices.shape[0]:
                raise RuntimeError("Voxel projection map does not match the pixel feature rows")
        elif features_flat.shape[0] != selected_inverse_indices.shape[0]:
            raise RuntimeError("Voxel projection map does not match the pixel feature rows")
        return _ChunkedWeightedVoxelScatterMean.apply(
            features_flat,
            selected_inverse_indices,
            flat_idx,
            selected_weights,
            denominator,
            num_voxels,
        )

    # Differentiable weights fallback
    selected_features = (
        features_flat
        if selected_points_mask is None
        else features_flat[selected_points_mask]
    )
    if selected_features.shape[0] != selected_inverse_indices.shape[0]:
        raise RuntimeError("Voxel projection map does not match the pixel feature rows")
    channels = features_flat.shape[1]
    aggregated_features = features_flat.new_zeros((num_voxels, channels), dtype=agg_dtype)
    selected_features = selected_features.to(dtype=agg_dtype) * selected_weights.to(dtype=agg_dtype).unsqueeze(1)
    aggregated_features.scatter_add_(
        0,
        selected_inverse_indices.unsqueeze(1).expand(-1, channels),
        selected_features,
    )
    return aggregated_features / denominator.clamp_min(1.e-8).unsqueeze(1)


def _flatten_confidence(
    confidence: torch.Tensor,
    *,
    b: int,
    v: int,
    h: int,
    w: int,
) -> torch.Tensor:
    if tuple(confidence.shape) != (b, v, h, w):
        raise ValueError(
            "confidence must have shape (b, v, h, w); got "
            f"{tuple(confidence.shape)} instead of {(b, v, h, w)}"
        )
    if not confidence.is_floating_point():
        raise ValueError("confidence must be floating point")

    # VGGT uses conf = 1 + exp(logit). This is exactly sigmoid(logit), but
    # expressed without recovering an unstable logit from values close to one.
    confidence_probability = 1 - confidence.clamp_min(1 + 1.e-6).reciprocal()
    confidence_probability = torch.nan_to_num(
        confidence_probability,
        nan=1.e-4,
        posinf=1.0,
        neginf=1.e-4,
    )
    return confidence_probability.clamp(1.e-4, 1.0).reshape(-1)


# Three index invariants below (`representative_validity[:, 0].all()`, and the
# two range/consistency checks on `group_indices`) are read back to the host
# with `bool()` / `int()`.  On CUDA that is a stall inside the per-step voxel
# path, so they were written to fire only when the tensors are on CPU -- which
# means that in every arm this report has trained they checked nothing at all
# (§20.25.6's "CUDA path validation is skipped").  Paying for them always is not
# the right trade either.  So they are opt-in: the checks run on CPU as before,
# and anywhere if `VOLSPLAT_VALIDATE_VOXEL_INDICES` is set, which is how a smoke
# run can exercise them on the device the real path uses.  Read through the
# module global rather than `os.environ` directly so a test can flip it.
VALIDATE_VOXEL_INDICES = os.environ.get(
    "VOLSPLAT_VALIDATE_VOXEL_INDICES", ""
).strip().lower() not in ("", "0", "false", "no")


def _index_validation_enabled(tensor: torch.Tensor) -> bool:
    return VALIDATE_VOXEL_INDICES or tensor.device.type == "cpu"


# The one flatten that turns per-pixel world points into voxelizer rows.  Every
# per-row index below is derived by pushing a labelled tensor through *this*
# string rather than by hand-writing the equivalent `repeat_interleave`, so a
# change to the ordering moves the points and their labels together instead of
# silently mislabelling every row (§20.25.6's open item).
POINT_FLATTEN_PATTERN = "b v n c -> (b v n) c"


def _labels_for_flattened_pixels(
    labels: torch.Tensor,
    *,
    b: int,
    v: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """Broadcast `labels` over the pixel axis and flatten it like the points.

    `labels` is indexed `[b, v]`; the result is one label per row of
    `all_points`, in `all_points`' own order because it goes through
    `POINT_FLATTEN_PATTERN` too.
    """
    expanded = labels.reshape(b, v, 1, 1).expand(b, v, h * w, 1)
    return rearrange(expanded, POINT_FLATTEN_PATTERN).squeeze(1)


def _view_ids_for_flattened_pixels(
    *,
    b: int,
    v: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor:
    view_ids = torch.arange(v, device=device).reshape(1, v).expand(b, v)
    return _labels_for_flattened_pixels(view_ids, b=b, v=v, h=h, w=w)


def _batch_ids_for_flattened_pixels(
    *,
    b: int,
    v: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor:
    batch_ids = torch.arange(b, device=device).reshape(b, 1).expand(b, v)
    return _labels_for_flattened_pixels(batch_ids, b=b, v=v, h=h, w=w)


def _view_balanced_weights_and_support(
    inverse_indices: torch.Tensor,
    confidence_weights: torch.Tensor,
    view_ids: torch.Tensor,
    num_voxels: int,
    num_views: int,
    min_view_confidence: float = 0.05,
    view_confidence_floor: float = 0.1,
    view_confidence_power: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Balance pixel density while retaining bounded view-level confidence.

    Returns the point weights, the confidence-gated view support, and a third
    tensor -- the SAME support counted without the gate.  Only the middle one
    feeds weights, selection or features; the third is read-only, and exists
    because the gated count cannot answer the question co-visibility readings
    ask of it (report 20.109.2).  `view_support` counts a `(voxel, view)` pair
    only when that pair's mean confidence clears `min_view_confidence`, so a
    coarser cell -- which averages more points per pair, high and low
    confidence together -- can lose a view it geometrically has.  Merging
    across views and being diluted below the gate move that count the same
    direction, and no reading of it separates them.  `raw_view_support` counts
    distinct views per voxel and nothing else, so it is gate-independent by
    construction.
    """
    voxel_view_keys = inverse_indices.to(torch.int64) * num_views + view_ids
    unique_keys, point_pair_indices = torch.unique(
        voxel_view_keys,
        return_inverse=True,
    )
    pair_weight_sums = confidence_weights.new_zeros(unique_keys.shape[0])
    pair_weight_sums.scatter_add_(0, point_pair_indices, confidence_weights)
    pair_counts = torch.bincount(
        point_pair_indices,
        minlength=unique_keys.shape[0],
    ).to(dtype=confidence_weights.dtype)
    pair_mean_confidence = pair_weight_sums / pair_counts.clamp_min(1)
    pair_mass = pair_mean_confidence.pow(view_confidence_power).clamp_min(
        view_confidence_floor
    )
    point_weights = (
        confidence_weights
        / pair_weight_sums[point_pair_indices].clamp_min(1.e-8)
        * pair_mass[point_pair_indices]
    )
    qualified_keys = unique_keys[pair_mean_confidence >= min_view_confidence]
    view_support = torch.bincount(
        torch.div(qualified_keys, num_views, rounding_mode="floor"),
        minlength=num_voxels,
    )
    # `unique_keys` is already one entry per distinct (voxel, view) pair, so
    # this is the co-visibility count with no threshold anywhere in it.
    raw_view_support = torch.bincount(
        torch.div(unique_keys, num_views, rounding_mode="floor"),
        minlength=num_voxels,
    )
    return point_weights, view_support, raw_view_support


def _subdivide_low_covisibility_voxels(
    all_points: torch.Tensor,
    batch_indices: torch.Tensor,
    unique_coords: torch.Tensor,
    inverse_indices: torch.Tensor,
    raw_view_support: torch.Tensor,
    resolution_per_sample: torch.Tensor,
    *,
    factor: int,
    min_support: int,
    batch_size: int,
    voxel_ceiling_per_sample: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Arm CV: refine only the voxels that cannot fuse, and never past the ceiling.

    Report section 20.168.4 pre-registers the rule.  A voxel carrying points
    from `min_support` or more distinct context views is a *fusion*: the
    coarser cell is buying something, so it keeps L3-A's edge.  A voxel
    carrying one view's points is a requantisation of that view's pointmap and
    buys nothing, so it is subdivided `factor` times per axis.  Report
    20.171.2 is why this is the axis worth conditioning on: when only the
    context span moves, the >=2-view fraction and the quality deficit move
    together (0.051244 -> 0.110701 against -0.895678 -> -0.178699), and within
    a fixed span the two correlate across scenes at r=+0.51 and +0.64.

    THE SUPPORT COUNT IS THE UNGATED ONE.  `raw_view_support`, not
    `view_support`.  Report 20.109.2 measured the confidence gate discarding up
    to 19x more on a coarse grid than a fine one, so a gated count would make
    the subdivision decision depend on the very cell size it is choosing.

    THE LATTICE IS EXACTLY NESTED, AND THE NESTING IS BY CONSTRUCTION RATHER
    THAN BY ROUNDING.  Coordinates are emitted in units of the *fine* edge
    `r / factor`, the same convention Arm ML used in the opposite direction
    (`VolSplat-ml-build/.../me_fea.py:701`): one shared integer lattice, cells
    of different sizes sitting on it.  A point in coarse cell `c` gets

        coord = factor * c + j - factor // 2,   j in [0, factor)

    where `j` is the point's own sub-index inside its parent for a subdivided
    voxel, and the fixed `factor // 2` for one that is kept.  Every coordinate
    a parent can emit therefore lies in the half-open block
    `[factor*c - factor//2, factor*c - factor//2 + factor)`, and those blocks
    tile the lattice without overlap -- so two different parents can never
    collide, whatever mixture of kept and subdivided cells the support happens
    to produce.  ML's `_straddling_fraction` exists because ML re-`round`ed each
    point against a coarser ruler and a cell could then escape its parent; that
    artefact cannot arise here, because `j` is computed *relative to the parent*
    by `floor((u + 0.5) * factor)` with `u` the within-cell offset, never by a
    second independent rounding.  There is nothing to measure and no tolerance
    to set: the partition is a refinement of the coarse one exactly.

    WHAT THIS COSTS, STATED RATHER THAN HIDDEN.  The integer lattice is now
    `factor` times finer, so the sparse backbone's kernels span `1 / factor` of
    the world distance they spanned in L3-A -- `MultiScaleSparseHead`'s stride-32
    stack reaches `32 * r / factor` instead of `32 * r`.  That is intrinsic to
    refining voxels at all: two cell sizes cannot share one lattice at the
    coarse spacing.  It is not a weight-transfer confound, because CV trains
    from scratch and CV-4 fixes the *parameter count*, not the weights.

    THE CEILING IS NOT ADVISORY.  Section 20.168.4 fixes it: a record may never
    emit more voxels than `ctx * H * W`, the count a pixel-aligned method would
    emit.  Any sample that would exceed it reverts to the coarse grid whole --
    not partially, because a partial revert would need a priority order over
    voxels that nothing in the pre-registration supplies.  CV-P measured a
    uniform `m_single = 1.0` peaking at 0.9251 of the ceiling over all 250
    sealed records, and CV's count is bounded above by that uniform count, so
    this branch is expected never to fire; it exists so that CV-3 can be
    *checked* rather than assumed.

    Returns the new coords, inverse, counts, the per-voxel edge length, the
    per-voxel subdivided flag, the per-sample subdivided-voxel fraction, and
    the per-sample ceiling flag.
    """

    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise ValueError("covisibility_subdivision_factor must be an integer >= 1")
    if isinstance(min_support, bool) or not isinstance(min_support, int) or min_support < 2:
        raise ValueError("covisibility_min_support must be an integer >= 2")
    if voxel_ceiling_per_sample <= 0:
        raise ValueError("voxel_ceiling_per_sample must be positive")
    if tuple(raw_view_support.shape) != (unique_coords.shape[0],):
        raise ValueError("raw_view_support must have one entry per coarse voxel")

    device = unique_coords.device
    point_resolution = resolution_per_sample[batch_indices].unsqueeze(1)
    coarse_coords = unique_coords[:, 1:].to(torch.int64)
    kept_slot = factor // 2

    def refine(voxel_subdivide: torch.Tensor):
        """Emit the partition implied by one subdivide/keep decision per voxel."""

        point_subdivide = voxel_subdivide[inverse_indices]
        parent = coarse_coords[inverse_indices]
        # `u` is the point's position inside its parent cell, in [-0.5, 0.5].
        u = all_points / point_resolution.clamp_min(1.0e-12) - parent
        sub_index = torch.clamp(
            torch.floor((u + 0.5) * factor).to(torch.int64),
            min=0,
            max=factor - 1,
        )
        slot = torch.where(
            point_subdivide.unsqueeze(1),
            sub_index,
            torch.full_like(sub_index, kept_slot),
        )
        fine_coords = parent * factor + slot - kept_slot
        combined = torch.cat((batch_indices.unsqueeze(1), fine_coords), dim=1)
        coords, inverse, counts = torch.unique(
            combined,
            dim=0,
            return_inverse=True,
            return_counts=True,
        )
        return coords, inverse, counts, point_subdivide

    # factor == 1 is the degenerate arm: the rule still evaluates, but a cell
    # subdivided once per axis *is* the cell, so nothing is marked fine and the
    # partition must come back bit-identical to the coarse one.  CV-c asserts it.
    voxel_subdivide = (
        (raw_view_support < min_support)
        if factor > 1
        else torch.zeros_like(raw_view_support, dtype=torch.bool)
    )
    coords, inverse, counts, point_subdivide = refine(voxel_subdivide)

    per_sample_voxels = torch.bincount(
        coords[:, 0].long(),
        minlength=batch_size,
    )
    ceiling_fired = per_sample_voxels > voxel_ceiling_per_sample
    if bool(ceiling_fired.any()):
        reverted = ceiling_fired[unique_coords[:, 0].long()]
        voxel_subdivide = voxel_subdivide & ~reverted
        coords, inverse, counts, point_subdivide = refine(voxel_subdivide)
        per_sample_voxels = torch.bincount(
            coords[:, 0].long(),
            minlength=batch_size,
        )
        if bool((per_sample_voxels > voxel_ceiling_per_sample).any()):
            raise RuntimeError(
                "the coarse grid alone exceeds the pixel-count ceiling; the "
                "co-visibility subdivision cannot restore it and CV-3 would be "
                "unreadable"
            )

    num_voxels = coords.shape[0]
    voxel_is_fine = torch.zeros(num_voxels, dtype=torch.bool, device=device)
    voxel_is_fine[inverse] = point_subdivide
    sample_resolution = resolution_per_sample[coords[:, 0].long()]
    voxel_resolution = torch.where(
        voxel_is_fine,
        sample_resolution / factor,
        sample_resolution,
    )
    subdivided_fraction = _per_sample_mean(
        voxel_is_fine.to(resolution_per_sample.dtype),
        coords[:, 0].long(),
        batch_size,
    )
    return (
        coords,
        inverse,
        counts,
        voxel_resolution,
        voxel_is_fine,
        subdivided_fraction,
        ceiling_fired,
    )


def _per_sample_mean(
    values: torch.Tensor,
    batch_ids: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    totals = values.new_zeros(batch_size)
    totals.scatter_add_(0, batch_ids, values)
    counts = torch.bincount(batch_ids, minlength=batch_size).to(values.dtype)
    return totals / counts.clamp_min(1)


def _voxel_resolution_per_sample(
    voxel_resolution: float | torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    resolution = torch.as_tensor(
        voxel_resolution,
        device=device,
        dtype=dtype,
    )
    if resolution.ndim == 0:
        resolution = resolution.expand(batch_size)
    elif tuple(resolution.shape) != (batch_size,):
        raise ValueError(
            "voxel_resolution must be a scalar or one value per batch item; "
            f"got shape {tuple(resolution.shape)} for batch size {batch_size}"
        )
    if not torch.isfinite(resolution).all() or not torch.all(resolution > 0):
        raise ValueError("voxel_resolution values must be finite and positive")
    return resolution


LEVEL_CONSENSUS_STATISTICS = ("min", "median", "octree_bottom_up")


def _pixel_footprint_per_point(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-space width one pixel subtends, per surface point.

    This is the quantity `_voxel_resolution_per_sample`'s caller reduces to one
    number per sample -- `depth / focal_pixels` -- kept per pixel instead of
    median-pooled twice (over a view, then over the views).  The flattening
    order is `(b v (h w))`, which is what `POINT_FLATTEN_PATTERN` produces for
    `all_points`, so element `i` here belongs to point `i` there.

    Points whose depth is not finite and positive have no footprint.  Their
    world coordinate is meaningless too, so rather than invent a number they are
    marked invalid and land on level 0 below, i.e. on the sample's base edge.
    """

    b, v, h, w = depth.shape
    if tuple(intrinsics.shape[:2]) != (b, v):
        raise ValueError("depth and intrinsics must have matching batch/view axes")
    focal_x_pixels = intrinsics[..., 0, 0].abs() * w
    focal_y_pixels = intrinsics[..., 1, 1].abs() * h
    focal_pixels = torch.sqrt(focal_x_pixels * focal_y_pixels)  # [b, v]
    valid_focal = torch.isfinite(focal_pixels) & (focal_pixels > 0)
    safe_focal = torch.where(valid_focal, focal_pixels, torch.ones_like(focal_pixels))
    valid_depth = torch.isfinite(depth) & (depth > 0)
    safe_depth = torch.where(valid_depth, depth, torch.zeros_like(depth))
    footprint = safe_depth / safe_focal[..., None, None]
    valid = valid_depth & valid_focal[..., None, None]
    return footprint.reshape(-1), valid.reshape(-1)


MAX_AUTO_OCTREE_LEVELS = 8


def _auto_scene_octree_levels(
    footprint: torch.Tensor,
    valid: torch.Tensor,
    base_resolution_per_point: torch.Tensor,
    footprint_multiplier: float,
    max_levels: int = MAX_AUTO_OCTREE_LEVELS,
) -> tuple[torch.Tensor, int]:
    """Compute scene-adaptive unbounded dyadic octree levels (zero fixed-L hyperparameter).

    Each valid point computes its ideal Nyquist level `max(0, round(log2(eff_footprint * M / e0)))`.
    The active scene depth L_scene is derived directly from the 99th percentile of valid levels
    (clamped only at `max_levels` for int64 coordinate overflow safety).
    """
    ratio = footprint * footprint_multiplier / base_resolution_per_point
    usable = valid & torch.isfinite(ratio) & (ratio > 0)
    safe_ratio = torch.where(usable, ratio, torch.ones_like(ratio))
    raw_level = torch.round(torch.log2(safe_ratio)).clamp(0, max_levels - 1).long()
    valid_levels = raw_level[usable]
    if valid_levels.numel() == 0:
        return raw_level.zero_(), 1
    if valid_levels.numel() > 200_000:
        step = max(1, valid_levels.numel() // 200_000)
        sample = valid_levels[::step].float()
    else:
        sample = valid_levels.float()
    q99 = int(torch.ceil(torch.quantile(sample, 0.99)).item())
    active_levels = max(1, min(max_levels, q99 + 1))
    return raw_level.clamp(0, active_levels - 1), active_levels


def _octree_bottom_up_consensus(
    all_points: torch.Tensor,
    batch_indices: torch.Tensor,
    base_resolution_per_point: torch.Tensor,
    desired_level: torch.Tensor,
    active_levels: int,
) -> torch.Tensor:
    """Bottom-up hierarchical multi-view octree coarsening consensus.

    Starts all points at level 0 and iteratively tests coarsening to lv = 1..active_levels-1.
    An octree cell at level lv merges its still-eligible points iff >= 50% of those points
    request level >= lv. Fine edges and thin foreground structures lock immediately at lv=1
    and are never swallowed by coarser surrounding walls or far background.
    """
    if active_levels <= 1:
        return desired_level.new_zeros(desired_level.shape)
    assigned = desired_level.new_zeros(desired_level.shape)
    eligible = torch.ones_like(desired_level, dtype=torch.bool)
    for lv in range(1, active_levels):
        active_idx = eligible.nonzero(as_tuple=False).squeeze(1)
        if active_idx.numel() == 0:
            break
        cell_edge = base_resolution_per_point[active_idx] * float(2 ** lv)
        parent_xyz = torch.round(all_points[active_idx] / cell_edge.unsqueeze(-1)).to(torch.int64)
        _, inv, counts = _fast_unique_4d_coords(batch_indices[active_idx], parent_xyz)
        want_up = (desired_level[active_idx] >= lv).to(torch.int64)
        up_counts = torch.zeros(counts.shape[0], dtype=torch.int64, device=all_points.device)
        up_counts.index_add_(0, inv, want_up)
        cell_merges = (up_counts * 2) >= counts
        pt_merges = cell_merges[inv]
        merged_pts = active_idx[pt_merges]
        locked_pts = active_idx[~pt_merges]
        if merged_pts.numel() > 0:
            assigned[merged_pts] = lv
        if locked_pts.numel() > 0:
            eligible[locked_pts] = False
    return assigned


def _voxel_levels_per_point(
    footprint: torch.Tensor,
    valid: torch.Tensor,
    base_resolution_per_point: torch.Tensor,
    voxel_levels: int,
    footprint_multiplier: float,
) -> torch.Tensor:
    """Assign each point a power-of-two level at or above the sample's base edge.

    Report 20.309.3 step 1, which reuses the formula 20.99.3 pre-registered::

        d(p) = clamp(round(log2(footprint(p) * M / base_edge)), 0, L - 1)

    `M` is `voxel_pixel_footprint_multiplier` and it is load-bearing rather than
    decoration.  The base edge is `clamp(median_footprint * M)`, the width that
    covers `M` pixels at the sample's median depth; the width covering `M`
    pixels at *this* point is `footprint(p) * M`.  So the ratio is
    `footprint(p) / median_footprint` and one level is one doubling of depth
    away from the median.  Dropping `M` would divide the ratio by `M` and shift
    every point roughly `log2(M)` levels finer, which on this line's recipes
    (`M = 8`) is three levels -- the whole ladder.

    The floor is 0, never negative: going finer than the base edge here would
    raise the count, and the coarsening half exists to lower it.  The near field
    keeps the base edge and only the far field is coarsened.  `L = 1` returns
    all zeros, which is what makes the hierarchy degenerate to the flat grid
    exactly rather than approximately.

    The *refinement* half is what reaches below the base edge, and it does so
    later and for a different reason (view support, not depth); see
    `_refine_low_support_levels`.
    """

    if isinstance(voxel_levels, bool) or not isinstance(voxel_levels, int):
        raise ValueError("voxel_levels must be an integer")
    if voxel_levels < 1:
        raise ValueError("voxel_levels must be at least 1")
    if not isinstance(footprint_multiplier, (int, float)) or isinstance(
        footprint_multiplier, bool
    ):
        raise ValueError("footprint_multiplier must be a number")
    if not math.isfinite(footprint_multiplier) or footprint_multiplier <= 0:
        raise ValueError("footprint_multiplier must be finite and positive")
    ratio = footprint * footprint_multiplier / base_resolution_per_point
    usable = valid & torch.isfinite(ratio) & (ratio > 0)
    safe_ratio = torch.where(usable, ratio, torch.ones_like(ratio))
    return torch.round(torch.log2(safe_ratio)).clamp(0, voxel_levels - 1).long()


def _coarse_cell_index(
    all_points: torch.Tensor,
    batch_indices: torch.Tensor,
    base_resolution_per_point: torch.Tensor,
    voxel_levels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group points by *position* alone, on the coarsest lattice in the family.

    Report 20.309.3 step 2, and the step the coarsening half rests on::

        c(p) = round(p / (base * 2**(L - 1)))

    Nothing view-dependent enters: `base` is the per-*sample* edge, built from
    the sample's median footprint, and `p` is a world coordinate.  So two points
    on one surface, seen from two cameras at two distances and two incidence
    angles, land in the same coarse cell by construction.  Per-point levels
    alone could not promise that: nesting gives containment, not key equality.

    Returns the integer keys and a dense group index over them.  The batch id is
    carried in the key so two samples cannot share a cell; the world frames are
    per-scene and a shared cell would silently merge two scenes' surfaces.
    """

    if voxel_levels < 1:
        raise ValueError("voxel_levels must be at least 1")
    coarse_edge = base_resolution_per_point * float(2 ** (voxel_levels - 1))
    coarse_keys = torch.round(all_points / coarse_edge[:, None]).long()
    _, coarse_index, _ = _fast_unique_4d_coords(batch_indices, coarse_keys)
    return coarse_keys, coarse_index


def _consensus_levels_per_point(
    desired_level: torch.Tensor,
    coarse_index: torch.Tensor,
    *,
    voxel_levels: int,
    statistic: str,
) -> torch.Tensor:
    """Turn a per-point level into a per-*cell* one (20.309.3 step 2).

    `l(p) = S({d(q) : c(q) = c(p)})`, broadcast back to the points of the cell.
    After this every point of a coarse cell measures with the same ruler, so
    landing in the same voxel stops being a coincidence and becomes structural
    within the cell.

    `min` lets the view that resolves the surface best decide: quality-safe, and
    the fewest voxels saved (in the limit it is `L = 1` again).  `median` saves
    more and coarsens the nearest points of a cell along with the rest.  Which
    one this line uses is fixed by probe rule P-1 (20.309.6) on the count axis
    alone, before any quality number exists.

    The median is the **lower** median -- with an even count it takes the
    smaller of the two middle levels.  A tie rule had to be chosen and it is
    chosen in the same direction as `min`: finer, i.e. towards more voxels and
    away from coarsening a surface on the strength of half its points.  It is
    computed by a cumulative count over levels rather than `torch.median`, which
    would need a ragged gather; the level alphabet is `L` values, so counting is
    exact and needs no sort.
    """

    if statistic not in LEVEL_CONSENSUS_STATISTICS:
        raise ValueError(
            "level consensus statistic must be one of "
            f"{LEVEL_CONSENSUS_STATISTICS}, got {statistic!r}"
        )
    if voxel_levels < 1:
        raise ValueError("voxel_levels must be at least 1")
    if desired_level.shape != coarse_index.shape:
        raise ValueError("desired_level and coarse_index must be one per point")
    if voxel_levels == 1:
        return desired_level

    groups = int(coarse_index.max().item()) + 1 if coarse_index.numel() else 0
    if groups == 0:
        return desired_level
    if statistic == "min":
        per_cell = desired_level.new_full((groups,), voxel_levels - 1)
        per_cell.scatter_reduce_(0, coarse_index, desired_level, reduce="amin")
        return per_cell[coarse_index]

    # Lower median by cumulative counts: histogram [cells, L], then the first
    # level whose running total reaches half the cell's points (rounded up).
    histogram = desired_level.new_zeros(groups * voxel_levels)
    histogram.scatter_add_(
        0,
        coarse_index * voxel_levels + desired_level,
        torch.ones_like(desired_level),
    )
    histogram = histogram.view(groups, voxel_levels)
    running = histogram.cumsum(dim=1)
    half = (histogram.sum(dim=1) + 1) // 2
    reached = running >= half[:, None]
    return torch.argmax(reached.to(torch.uint8), dim=1).long()[coarse_index]


def _level_strides(point_level: torch.Tensor, min_level: int) -> torch.Tensor:
    """Levels as strides on the shared integer lattice whose unit is `min_level`.

    The lattice stays four-column -- `(batch, x, y, z)` -- because
    `ME.SparseTensor` is built straight from these coordinates and takes exactly
    one batch column plus three spatial ones.  A level is therefore not a fifth
    column; it is a *stride* on one shared lattice.  A point on level `l` is
    rounded onto a cell of width `unit * 2**(l - min_level)` and its coordinate
    is written back as a multiple of that stride, which is the octree
    parent-child relation: a fine voxel can only share a key with a coarser
    voxel that geometrically contains it, never with an unrelated one.
    """

    if (point_level < min_level).any():
        raise ValueError("point_level must not fall below min_level")
    return torch.pow(2, point_level - min_level).long()


def _quantize_at_levels(
    all_points: torch.Tensor,
    batch_indices: torch.Tensor,
    unit_per_sample: torch.Tensor,
    point_level: torch.Tensor,
    min_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize at a given per-point level, with the density controller frozen.

    The controller runs exactly once, in `_quantize_surface_points`, on the
    first pass.  The refinement pass reuses the edge it settled on rather than
    re-entering it: a second controller run would react to the refinement's own
    voxels and the two feedback loops would chase each other, so which of them
    set the final edge would stop being answerable.
    """

    stride = _level_strides(point_level, min_level)
    resolution = unit_per_sample[batch_indices].unsqueeze(1) * stride.unsqueeze(1).to(
        unit_per_sample.dtype
    )
    quantized = torch.round(all_points / resolution).long() * stride.unsqueeze(1)
    return _fast_unique_4d_coords(batch_indices, quantized)


def _voxel_levels_from_points(
    point_level: torch.Tensor,
    inverse_indices: torch.Tensor,
    num_voxels: int,
    min_level: int,
) -> torch.Tensor:
    """The level of the cell that actually holds a voxel's points.

    A key can only be shared by a coarse cell and the finer cells it contains
    (see `_level_strides`), so the cell holding every one of its points is the
    coarsest of them.  `amax` is not a tie-break here; it is the containing
    cell.
    """

    voxel_level = point_level.new_full((num_voxels,), min_level)
    voxel_level.scatter_reduce_(0, inverse_indices, point_level, reduce="amax")
    return voxel_level


def _refine_low_support_levels(
    point_level: torch.Tensor,
    inverse_indices: torch.Tensor,
    raw_view_support: torch.Tensor,
    *,
    min_support: int,
    min_level: int,
) -> torch.Tensor:
    """Report 20.309.3 step 3: drop one level where the coarse cell buys nothing.

    A voxel carrying points from `min_support` or more distinct context views is
    a *fusion*, so its edge is earning its size and it keeps it.  A voxel
    carrying one view's points is a requantisation of that view's pointmap and
    buys nothing, so its points drop one level.  This is the axis 20.168.4 fixed
    and 20.171.2 justified; what is new here is only that the move is expressed
    as a level in the same binary family as the coarsening half, instead of as a
    separate subdivision with its own coordinate convention.

    THE SUPPORT COUNT IS THE UNGATED ONE.  `raw_view_support`, not
    `view_support`.  Report 20.109.2 measured the confidence gate discarding up
    to 19x more on a coarse grid than a fine one, so a gated count would make
    the decision about cell size depend on the cell size being decided.

    `min_level` is the floor and it is why 20.309.3 opens the family at -1:
    after the coarsening half most near-field points already sit at level 0, so
    a floor of 0 would leave this step nothing to do in the near field and the
    arm would silently be the coarsening half alone.
    """

    if isinstance(min_support, bool) or not isinstance(min_support, int):
        raise ValueError("voxel_level_refine_min_support must be an integer")
    if min_support < 2:
        raise ValueError("voxel_level_refine_min_support must be at least 2")
    if inverse_indices.numel() and tuple(raw_view_support.shape) != (
        int(inverse_indices.max().item()) + 1,
    ):
        # Guarded on emptiness first: `.max()` on an empty tensor raises, and the
        # `and` would not have short-circuited it because Python evaluates the
        # left operand of `and` -- which is where the `.max()` used to sit.
        raise ValueError("raw_view_support must have one entry per voxel")
    unfused = raw_view_support < min_support
    point_unfused = unfused[inverse_indices]
    return torch.where(
        point_unfused & (point_level > min_level),
        point_level - 1,
        point_level,
    )


def _revert_levels_over_ceiling(
    refined_level: torch.Tensor,
    point_level: torch.Tensor,
    over_ceiling: torch.Tensor,
    batch_indices: torch.Tensor,
) -> torch.Tensor:
    """Put a sample that overflowed back on its pre-refinement levels, whole.

    Report 20.309.3 step 4 supplies no priority order over voxels, so a partial
    revert would have to invent one; the sample that overflows therefore goes
    back entirely and the samples that did not are untouched.

    ONE HONEST CAVEAT, RECORDED HERE RATHER THAN LEFT TO BE DISCOVERED.  The
    ceiling 20.309.3 inherited verbatim from 20.168.4 is `ctx * H * W`, and a
    sample carries exactly `ctx * H * W` surface points, one per pixel.  Every
    point lands in exactly one voxel, so the count is bounded by the point
    count no matter what the levels do, and this branch cannot be reached on
    the real path.  It is kept because the pre-registration fixed the threshold
    before the code existed and moving it afterwards would be rewriting a
    criterion; what changes is only the claim made about it.  Probe rule P-4
    will read a fire rate of exactly zero by construction, not by evidence, and
    it is therefore not a discriminating reading.  The same argument applies to
    Arm CV's ceiling, whose numbers are already sealed.
    """

    if refined_level.shape != point_level.shape:
        raise ValueError("refined_level and point_level must be one per point")
    if batch_indices.numel() > 0 and over_ceiling.shape[0] <= int(batch_indices.max().item()):
        raise ValueError("over_ceiling must have one entry per sample")
    return torch.where(over_ceiling[batch_indices], point_level, refined_level)


def _quantize_surface_points(
    all_points: torch.Tensor,
    batch_indices: torch.Tensor,
    voxel_resolution_per_sample: torch.Tensor,
    *,
    batch_size: int,
    points_per_sample: int,
    reference_pixels_per_sample: int,
    target_voxel_to_pixel_ratio: Optional[float] = None,
    minimum_voxel_to_pixel_ratio: Optional[float] = None,
    revoxelize_max_resolution: float = 0.4,
    revoxelize_max_scale: float = 2.0,
    revoxelize_max_rounds: int = 4,
    revoxelize_margin: float = 1.05,
    revoxelize_geometry_ceiling: bool = False,
    refine_min_resolution: float = 0.001,
    refine_max_scale: float = 16.0,
    refine_max_rounds: int = 6,
    refine_margin: float = 0.95,
    point_stride: Optional[torch.Tensor] = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Quantize all pixels into a configured per-sample density interval."""
    if target_voxel_to_pixel_ratio is not None and not (
        0 < target_voxel_to_pixel_ratio <= 1
    ):
        raise ValueError("target_voxel_to_pixel_ratio must be null or in (0, 1]")
    if minimum_voxel_to_pixel_ratio is not None and not (
        0 < minimum_voxel_to_pixel_ratio <= 1
    ):
        raise ValueError("minimum_voxel_to_pixel_ratio must be null or in (0, 1]")
    if (
        minimum_voxel_to_pixel_ratio is not None
        and target_voxel_to_pixel_ratio is not None
        and minimum_voxel_to_pixel_ratio > target_voxel_to_pixel_ratio
    ):
        raise ValueError("minimum voxel ratio must not exceed the maximum target")
    if revoxelize_max_resolution <= 0:
        raise ValueError("revoxelize_max_resolution must be positive")
    if revoxelize_max_scale < 1:
        raise ValueError("revoxelize_max_scale must be at least 1")
    if (
        isinstance(revoxelize_max_rounds, bool)
        or not isinstance(revoxelize_max_rounds, int)
        or revoxelize_max_rounds < 0
    ):
        raise ValueError("revoxelize_max_rounds must be a non-negative integer")
    if revoxelize_margin < 1:
        raise ValueError("revoxelize_margin must be at least 1")
    if not isinstance(revoxelize_geometry_ceiling, bool):
        raise ValueError("revoxelize_geometry_ceiling must be a boolean")
    if refine_min_resolution <= 0:
        raise ValueError("refine_min_resolution must be positive")
    if refine_max_scale < 1:
        raise ValueError("refine_max_scale must be at least 1")
    if (
        isinstance(refine_max_rounds, bool)
        or not isinstance(refine_max_rounds, int)
        or refine_max_rounds < 0
    ):
        raise ValueError("refine_max_rounds must be a non-negative integer")
    if not 0 < refine_margin < 1:
        raise ValueError("refine_margin must lie strictly between zero and one")
    if points_per_sample <= 0:
        raise ValueError("points_per_sample must be positive")
    if reference_pixels_per_sample <= 0:
        raise ValueError("reference_pixels_per_sample must be positive")
    if tuple(batch_indices.shape) != (all_points.shape[0],):
        raise ValueError("batch_indices must have one value per surface point")
    if point_stride is not None:
        if tuple(point_stride.shape) != (all_points.shape[0],):
            raise ValueError("point_stride must have one value per surface point")
        if point_stride.dtype != torch.long:
            raise ValueError("point_stride must be a long tensor")
        if bool((point_stride < 1).any()):
            raise ValueError("point_stride must be at least 1")

    actual_resolution = voxel_resolution_per_sample.clone()
    requantization_steps = torch.zeros(
        batch_size,
        dtype=torch.long,
        device=all_points.device,
    )
    refinement_steps = torch.zeros_like(requantization_steps)
    minimum_resolution = torch.minimum(
        voxel_resolution_per_sample,
        torch.maximum(
            actual_resolution.new_full((batch_size,), refine_min_resolution),
            voxel_resolution_per_sample / refine_max_scale,
        ),
    )

    def quantize():
        point_resolution = actual_resolution[batch_indices]
        if point_stride is None:
            quantized_coords = torch.round(
                all_points / point_resolution.unsqueeze(1)
            ).long()
        else:
            # `actual_resolution` is the *unit* of the shared lattice; a point on
            # a coarser level is rounded onto a cell `stride` units wide and its
            # coordinate written back as a multiple of `stride`.  The density
            # controller therefore keeps scaling one number and every level moves
            # with it, instead of the hierarchy re-sorting itself between rounds.
            strided_resolution = point_resolution * point_stride.to(
                point_resolution.dtype
            )
            quantized_coords = torch.round(
                all_points / strided_resolution.unsqueeze(1)
            ).long() * point_stride.unsqueeze(1)
        return _fast_unique_4d_coords(batch_indices, quantized_coords)

    unique_coords, inverse_indices, counts = quantize()
    initial_raw_num_voxels = torch.bincount(
        unique_coords[:, 0].long(),
        minlength=batch_size,
    )
    input_num_reference_pixels = actual_resolution.new_full(
        (batch_size,),
        reference_pixels_per_sample,
    )
    if revoxelize_geometry_ceiling:
        if target_voxel_to_pixel_ratio is None:
            maximum_resolution = voxel_resolution_per_sample * max(revoxelize_max_scale, 1.0)
        else:
            if all_points.shape[0] == batch_size * points_per_sample:
                sample_points = all_points.reshape(batch_size, points_per_sample, 3)
                sample_span = sample_points.amax(dim=1) - sample_points.amin(dim=1)
            else:
                b_idx_exp = batch_indices.unsqueeze(1).expand(-1, 3)
                p_max = all_points.new_full((batch_size, 3), -torch.inf)
                p_min = all_points.new_full((batch_size, 3), torch.inf)
                p_max.scatter_reduce_(0, b_idx_exp, all_points, reduce="amax", include_self=True)
                p_min.scatter_reduce_(0, b_idx_exp, all_points, reduce="amin", include_self=True)
                sample_span = torch.where(torch.isfinite(p_max) & torch.isfinite(p_min), p_max - p_min, torch.zeros_like(p_max))
            maximum_resolution = torch.maximum(
                voxel_resolution_per_sample,
                sample_span.amax(dim=1) * 2,
            )
            if not torch.isfinite(maximum_resolution).all():
                raise ValueError("Projected surface geometry has a non-finite span")
    else:
        maximum_resolution = torch.maximum(
            voxel_resolution_per_sample,
            torch.minimum(
                actual_resolution.new_full(
                    (batch_size,),
                    revoxelize_max_resolution,
                ),
                voxel_resolution_per_sample * revoxelize_max_scale,
            ),
        )

    minimum_target = (
        None
        if minimum_voxel_to_pixel_ratio is None
        else actual_resolution.new_tensor(minimum_voxel_to_pixel_ratio)
    )
    maximum_target = (
        None
        if target_voxel_to_pixel_ratio is None
        else actual_resolution.new_tensor(target_voxel_to_pixel_ratio)
    )
    fine_resolution_bound = torch.zeros_like(actual_resolution)
    coarse_resolution_bound = torch.zeros_like(actual_resolution)
    has_fine_bound = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=all_points.device,
    )
    has_coarse_bound = torch.zeros_like(has_fine_bound)
    maximum_controller_rounds = (
        (refine_max_rounds if minimum_target is not None else 0)
        + (revoxelize_max_rounds if maximum_target is not None else 0)
    )
    for _ in range(maximum_controller_rounds):
        raw_num_voxels = torch.bincount(
            unique_coords[:, 0].long(),
            minlength=batch_size,
        ).to(dtype=actual_resolution.dtype)
        ratio = raw_num_voxels / input_num_reference_pixels
        needs_refinement = (
            torch.zeros_like(has_fine_bound)
            if minimum_target is None
            else (
                (ratio < minimum_target)
                & (actual_resolution > minimum_resolution)
                & (refinement_steps < refine_max_rounds)
            )
        )
        needs_revoxelization = (
            torch.zeros_like(has_fine_bound)
            if maximum_target is None
            else (
                (ratio > maximum_target)
                & (actual_resolution < maximum_resolution)
                & (requantization_steps < revoxelize_max_rounds)
            )
        )
        if not bool((needs_refinement | needs_revoxelization).any()):
            break

        fine_resolution_bound = torch.where(
            needs_revoxelization,
            actual_resolution,
            fine_resolution_bound,
        )
        has_fine_bound = has_fine_bound | needs_revoxelization
        coarse_resolution_bound = torch.where(
            needs_refinement,
            actual_resolution,
            coarse_resolution_bound,
        )
        has_coarse_bound = has_coarse_bound | needs_refinement

        candidate_resolution = actual_resolution.clone()
        if minimum_target is not None:
            refine_scale = (
                (ratio / minimum_target).clamp(min=0, max=1).sqrt()
                * refine_margin
            )
            refined_resolution = torch.maximum(
                actual_resolution * refine_scale,
                minimum_resolution,
            )
            candidate_resolution = torch.where(
                needs_refinement,
                refined_resolution,
                candidate_resolution,
            )
        if maximum_target is not None:
            coarse_scale = (
                (ratio / maximum_target).clamp_min(1).sqrt()
                * revoxelize_margin
            )
            coarsened_resolution = torch.minimum(
                actual_resolution * coarse_scale,
                maximum_resolution,
            )
            candidate_resolution = torch.where(
                needs_revoxelization,
                coarsened_resolution,
                candidate_resolution,
            )

        # Once both sides of the interval have been observed, proportional
        # updates can no longer jump across it. Geometric bisection is natural
        # for a positive world-space voxel resolution.
        bracketed = has_fine_bound & has_coarse_bound & (
            needs_refinement | needs_revoxelization
        )
        bracket_midpoint = (
            fine_resolution_bound.clamp_min(torch.finfo(actual_resolution.dtype).tiny)
            * coarse_resolution_bound.clamp_min(
                torch.finfo(actual_resolution.dtype).tiny
            )
        ).sqrt()
        candidate_resolution = torch.where(
            bracketed,
            bracket_midpoint,
            candidate_resolution,
        )
        refinement_changed = needs_refinement & (
            candidate_resolution < actual_resolution * (1 - 1.e-6)
        )
        requantization_changed = needs_revoxelization & (
            candidate_resolution > actual_resolution * (1 + 1.e-6)
        )
        changed = refinement_changed | requantization_changed
        if not bool(changed.any()):
            break
        actual_resolution = torch.where(
            changed,
            candidate_resolution,
            actual_resolution,
        )
        refinement_steps = refinement_steps + refinement_changed.long()
        requantization_steps = (
            requantization_steps + requantization_changed.long()
        )
        unique_coords, inverse_indices, counts = quantize()

    final_num_voxels = torch.bincount(
        unique_coords[:, 0].long(),
        minlength=batch_size,
    ).to(dtype=actual_resolution.dtype)
    final_ratio = final_num_voxels / input_num_reference_pixels
    target_satisfied = (
        torch.ones(batch_size, dtype=torch.bool, device=all_points.device)
        if target_voxel_to_pixel_ratio is None
        else final_ratio <= target_voxel_to_pixel_ratio
    )
    minimum_target_satisfied = (
        torch.ones(batch_size, dtype=torch.bool, device=all_points.device)
        if minimum_voxel_to_pixel_ratio is None
        else final_ratio >= minimum_voxel_to_pixel_ratio
    )
    return (
        unique_coords,
        inverse_indices,
        counts,
        actual_resolution,
        requantization_steps,
        target_satisfied,
        initial_raw_num_voxels,
        maximum_resolution,
        refinement_steps,
        minimum_target_satisfied,
        minimum_resolution,
    )


def _confidence_eligibility_mask(
    inverse_indices: torch.Tensor,
    confidence_weights: torch.Tensor,
    num_voxels: int,
    min_confidence: float = 0.05,
    relative_confidence: float = 0.25,
) -> torch.Tensor:
    """Return the shared per-voxel confidence eligibility for surface slots."""
    if confidence_weights.shape != inverse_indices.shape:
        raise ValueError("confidence_weights must have one value per point")
    max_confidence = confidence_weights.new_zeros(num_voxels)
    max_confidence.scatter_reduce_(
        0,
        inverse_indices,
        confidence_weights,
        reduce="amax",
        include_self=True,
    )
    confidence_threshold = torch.maximum(
        max_confidence.new_full(max_confidence.shape, min_confidence),
        relative_confidence * max_confidence,
    )
    # If an entire voxel is low-confidence, retain its most reliable observation
    # rather than dropping a potentially valid single-view region.
    confidence_threshold = torch.minimum(confidence_threshold, max_confidence)
    return confidence_weights >= confidence_threshold[inverse_indices]


def _select_confidence_medoid_indices(
    points: torch.Tensor,
    inverse_indices: torch.Tensor,
    mean_points: torch.Tensor,
    confidence_weights: torch.Tensor,
    min_confidence: float = 0.05,
    relative_confidence: float = 0.25,
) -> torch.Tensor:
    """Return the source-row index of one reliable surface point per voxel."""
    if points.shape[0] != inverse_indices.shape[0]:
        raise ValueError("points and inverse_indices must have matching rows")
    if confidence_weights.shape != inverse_indices.shape:
        raise ValueError("confidence_weights must have one value per point")
    # Shape and dtype preconditions only, because those are the ones that can be
    # checked without touching the device.  `inverse_indices` is used below as a
    # scatter index into `mean_points`-sized tensors and as a gather index into
    # `mean_points` itself, so its *range* matters just as much -- but reading
    # `inverse_indices.max()` costs a host synchronisation on every step, and on
    # CUDA an out-of-range index is reported asynchronously at whatever
    # synchronising call happens next, which on 2026-09-10 put the traceback in
    # `torch.bincount` several hundred lines from the kernel that failed.  So the
    # range stays the caller's precondition -- `torch.unique(...,
    # return_inverse=True)` satisfies it by construction -- and is covered by a
    # CPU test, where the identical violation raises cleanly instead of
    # asserting.  Checking it here would trade a per-step sync for a message we
    # get anyway.
    if inverse_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("inverse_indices must use an integer dtype")
    if mean_points.ndim != 2 or mean_points.shape[1] != points.shape[1]:
        raise ValueError("mean_points must have one row per voxel matching points")
    squared_distance = (
        points - mean_points[inverse_indices]
    ).square().sum(dim=1)
    eligible = _confidence_eligibility_mask(
        inverse_indices,
        confidence_weights,
        mean_points.shape[0],
        min_confidence,
        relative_confidence,
    )
    score = squared_distance / confidence_weights.clamp_min(1.e-4).sqrt()
    # THE FINITE-SCORE FILTER.
    #
    # This mirrors the predicate `_select_diverse_surface_indices` already
    # applies to its own candidates -- `eligible & (~chosen) &
    # torch.isfinite(score)` -- when it picks the second and later
    # representatives.  The first representative is picked here, and it was the
    # only selection in this file that did not require a finite score.
    #
    # A non-finite score cannot be ranked, and NaN is the fatal shape: the
    # `scatter_reduce(amin)` below propagates it into `min_score`, and
    # `NaN <= NaN` is False for every member, so no candidate index is ever
    # written for that voxel and the sentinel survives into the raise.  `points`
    # is already finite here -- the gate above `_quantize_surface_points` drops
    # non-finite rows -- but the score is not a function of `points` alone.  It
    # divides a distance to an *aggregated* `mean_points` by
    # `confidence_weights`, so a NaN can still arrive from the aggregation or
    # from a float32 overflow to +/-inf without one non-finite input point,
    # which is exactly the shape that reaches here with the upstream gate's
    # counters reading zero.
    #
    # WHY NON-FINITE SCORES ARE MAPPED ONTO +inf RATHER THAN EXCLUDED AS
    # CANDIDATES.  Ineligible rows are already sent to +inf, and
    # `inf <= inf + 1.e-12` is True, so a voxel whose every row is +inf still
    # selects its lowest-numbered member through the `amin` below.  That
    # deterministic fallback is pre-existing behaviour, and
    # `_confidence_eligibility_mask` relies on it: it clamps the threshold to
    # the voxel maximum so the most reliable observation is always eligible,
    # which leaves NaN confidence as the one way to make a voxel wholly
    # ineligible.  Sending non-finite scores to the same +inf therefore gives
    # them the same already-exercised fallback.  Putting `torch.isfinite` into
    # the *candidate* comparison instead -- the naive reading of the mirror --
    # would have removed the last candidate from every wholly ineligible voxel
    # and converted a working path into a new raise.
    #
    # A voxel with at least one point can no longer reach the raise: every row
    # is now either finite-scored or +inf, so `amin` always yields a member.
    # The raise below is therefore left for the empty-voxel case it exists to
    # catch, and it now says which of the two it found.
    #
    # ^^^ RECORDED CORRECTION (2026-09-10). THE PARAGRAPH ABOVE IS FALSE and is
    # kept verbatim because the next reader will otherwise reason from it exactly
    # as its author did.  Measured on the restart that carried this filter:
    #
    #     51 of 1209134 voxels have none.
    #     0 received no points at all.
    #     51 have points but no selectable representative.
    #
    # So this filter is a REDUCTION of the failure rate, not a closure of it, and
    # the raise is NOT left only for the empty-voxel case -- that route measured
    # exactly 0 while the populated route measured 51 (0.0042% of voxels).
    #
    # Why the reasoning failed: it assumed the only reachable values of
    # `min_score` were "finite" and "+inf".  A NaN `min_score` satisfies neither
    # branch of that argument -- `nan <= nan + 1.e-12` is False for every row, so
    # the sentinel survives -- and `torch.isinf(nan)` is False, so the fallback
    # counter below does not see it either.  Zero fallback warnings were emitted
    # on that run, which is what excludes the "+inf" and "finite" cases and leaves
    # NaN as the only value consistent with the evidence.
    #
    # By the same measurement, `missing` does NOT imply `unrankable_voxel`.  The
    # diagnostic block below is deliberately guarded by the disjunction for that
    # reason; do not "simplify" it back to the conjunction.
    #
    # HOW THE NaN GETS PAST A LINE THAT FILTERS NaN IS NOT YET KNOWN.  Two
    # mechanisms remain, and they want fixes in different places, which is why
    # the raise below reports the triple rather than guessing:
    #   (i)  the NaN is in the source handed to the reduction -- the filter is
    #        not doing what this line says;
    #   (ii) the NaN is produced by `scatter_reduce_(amin)` on CUDA, whose NaN
    #        behaviour was only ever verified on CPU.
    #
    # WHICH ONE IT IS REMAINS **CANNOT_DISTINGUISH**, and is deliberately no
    # longer on the critical path.  An earlier version of this block printed the
    # triple that separates them from inside the raise; it died on CUDA with an
    # index-out-of-bounds before it could print anything, which was the second
    # self-inflicted crash on this error path in three restarts.  The reason is
    # structural rather than careless: the error path executes only on the rare
    # fatal batch, so anything written there is written blind and first exercised
    # in production, on CUDA.  That instrumentation is reverted.
    #
    # The distinction is not needed to choose the remedy: the fallback below is
    # correct under both mechanisms, because in both of them `min_score` ends up
    # non-finite and a member still has to be selected.  The mechanism is now
    # measured by the fallback counter instead -- on a step that COMPLETES, which
    # can be read at leisure and repeated, rather than at the instant everything
    # dies.
    nonfinite_score = ~torch.isfinite(score)
    score = torch.where(
        eligible & (~nonfinite_score),
        score,
        score.new_full(score.shape, torch.inf),
    )
    min_score = score.new_full((mean_points.shape[0],), torch.inf)
    min_score.scatter_reduce_(
        0,
        inverse_indices,
        score,
        reduce="amin",
        include_self=True,
    )
    point_indices = torch.arange(points.shape[0], device=points.device)
    sentinel = points.shape[0]
    # THE UNRANKABLE-VOXEL FALLBACK.
    #
    # `min_score` is non-finite exactly when no row of that voxel could be
    # ranked, and it arrives that way through two routes that this code no longer
    # needs to distinguish: `+inf` when every row was ineligible or filtered, and
    # NaN when a NaN reached the reduction.  Both mean the same thing -- there is
    # nothing to compare against -- and both want the same answer, because
    # `torch.unique` guarantees the voxel has at least one point, so a
    # representative EXISTS and only the ranking is missing.
    #
    # WHY THE TEST IS HERE AND NOT ONLY AT THE SOURCE.  Filtering non-finite
    # scores upstream reduced this failure but did not close it: measured on
    # 2026-09-10, `51 of 1209134` voxels still reached the raise with 0 of them
    # empty.  A remedy at the comparison is robust to both routes, including the
    # one where the NaN is created by the reduction itself, which no amount of
    # filtering the input can prevent.
    #
    # WHY IT DOES NOT DISTURB HEALTHY VOXELS.  For a finite `min_score` the first
    # operand is False and the expression is exactly the comparison that was here
    # before, so those voxels are bit-identical.  It also no longer leans on
    # `inf <= inf + 1.e-12` being True, which is what used to carry the
    # all-ineligible case by accident.
    #
    # ^^^ SCOPE CORRECTION (2026-09-10).  That paragraph is true of the
    # `unrankable_voxel` term above and is NOT true of the ULP tolerance below it.
    # Widening the tolerance admits additional near-minimal rows as candidates, and
    # the `amin` over `point_indices` then takes the lowest index among them, so a
    # healthy voxel CAN change which member it selects -- whenever two rows differ
    # by a few ULPs without being bitwise equal and the lower-indexed one is not
    # the exact minimum.  This was measured rather than assumed: see the report
    # section for the count of representatives that change on healthy batches.  A
    # swap is a change of which observed row represents the voxel, not a change of
    # any metric, but it is a real difference and it is recorded as one.
    #
    # The `amin` below then picks the lowest-numbered member of an unrankable
    # voxel: deterministic, and the same shape of answer
    # `_select_diverse_surface_indices` already gives at its own fallback
    # (`torch.where(valid, selected, first)`).
    #
    # An EMPTY voxel is untouched by this: no row scatters into it at all, so it
    # keeps the sentinel and still reaches the raise, which is the invariant that
    # check exists for.
    unrankable_voxel = ~torch.isfinite(min_score)
    # THE TOLERANCE, SIZED IN ULPs OF THE SCORE DTYPE.
    #
    # The constant it replaces was `1.e-12`, and the constant was the bug.  A
    # single fp32 ULP is 1.19e-07 at score 1, 7.6e-06 at score 100 and 9.8e-04 at
    # score 1e4, so `1.e-12` is between 1e-5 and 1e-9 of ONE ULP: it adds nothing
    # at any magnitude this score takes.  `score <= min_score + 1.e-12` was
    # therefore an exact float equality test wearing the costume of a tolerance,
    # and it required `scatter_reduce_(amin)` to hand back a value bitwise
    # identical to one of its inputs.  When the reduced minimum landed even one
    # ULP below the true row minimum, EVERY row of that voxel failed the test and
    # the voxel reached the raise with a perfectly finite `min_score` -- measured
    # 2026-09-10 as `20 with finite min_score => reduction and comparison
    # disagree`, having previously read 51 and 22 on the same checkpoint and
    # cursor.  That drift is explained by this: an exact-equality knife-edge moves
    # whenever scores wobble in their last bits, so the "non-deterministic
    # magnitude" was a symptom of the mis-sized constant, not a separate
    # phenomenon.
    #
    # The whole NaN excursion happened for the same reason: the comparison LOOKED
    # like it had a tolerance, so a finite `min_score` that admitted no row read
    # as impossible, and the only value that seemed to explain it was NaN.  There
    # was never a NaN -- the counter measured zero.  The mechanism is mundane.
    #
    # `score` is non-negative by construction: the numerator is a sum of squares
    # and the denominator is `clamp_min(1.e-4).sqrt() >= 0.01`, so relative
    # scaling on `min_score` needs no sign handling.  `tiny` is the floor for the
    # `min_score == 0` case, where a purely relative tolerance would collapse to
    # zero and restore the equality test.
    #
    # `+inf` and NaN minima are already admitted by the `unrankable_voxel` term,
    # so this expression only has to be right for finite minima.
    _score_info = torch.finfo(score.dtype)
    gathered_min = min_score[inverse_indices]
    minimum_tolerance = (
        _SURFACE_MEDOID_TOLERANCE_ULPS * _score_info.eps * gathered_min
        + _score_info.tiny
    )
    candidate_indices = torch.where(
        unrankable_voxel[inverse_indices]
        | (score <= gathered_min + minimum_tolerance),
        point_indices,
        point_indices.new_full(point_indices.shape, sentinel),
    )
    representative_indices = point_indices.new_full(
        (mean_points.shape[0],),
        sentinel,
    )
    representative_indices.scatter_reduce_(
        0,
        inverse_indices,
        candidate_indices,
        reduce="amin",
        include_self=True,
    )
    missing = representative_indices == sentinel
    # `fell_back` costs nothing: both operands are per-voxel and already in hand.
    # A voxel is a fallback exactly when it could not be ranked AND a member was
    # still selected.  An unrankable voxel that selected nothing received no
    # points at all -- that is the fatal case below, not a fallback, and keeping
    # the two apart stops this counter from reporting a populated-voxel cause for
    # a voxel that has no points.
    fell_back = unrankable_voxel & (~missing)
    # ONE host sync, where the original code already paid for one (`torch.any`
    # was itself a sync).  Both questions come out of the same two-element
    # transfer, so a healthy step costs no more than it did before.
    fell_back_any, missing_any = (
        bool(flag) for flag in torch.stack((fell_back.any(), missing.any())).cpu()
    )
    if fell_back_any or missing_any:
        # THE COUNTER NOW SITS ON A PATH THAT COMPLETES, AND THAT IS THE POINT.
        #
        # Every earlier attempt to describe an unrankable voxel ran inside the
        # raise, which means it executed only on a step that was already dying, it
        # could never be exercised a second time, and it was written blind because
        # the batch that reaches it cannot be reproduced outside production.  Two
        # separate restarts died *inside* that instrumentation before it printed
        # anything -- first a CPU-only `bool` scatter, then an index out of bounds.
        # Once the condition is survivable the measurement moves onto a step that
        # finishes, so it can be read at leisure, repeated, and trusted.
        #
        # Per-rank, in the training log, and deliberately NOT in `metrics.jsonl`:
        # that would mean adding a key to the encoder stats `all_reduce`, and a key
        # present on some ranks and absent on others changes that collective's
        # shape and hangs the job.
        #
        # Only per-voxel tensors are read here.  Nothing walks the point tensor,
        # and no scatter or gather is performed -- which is the other half of the
        # lesson from those two crashes.
        #
        # THE NaN/+inf SPLIT BELOW IS THE DISCRIMINATOR, obtained for free.  The
        # filter above maps every non-finite raw score onto `+inf`, so the source
        # handed to the reduction cannot contain NaN.  Therefore a NaN `min_score`
        # observed here could only have been produced BY the reduction, and
        # `num_nan_min > 0` in production is direct evidence for that mechanism
        # rather than for a leaky filter.  `num_nan_min == 0` with a non-zero
        # `num_inf_min` says the opposite: nothing NaN survives and these voxels
        # are simply unrankable.  That is the question a dedicated instrumentation
        # pass was going to answer from inside the raise, and it is answered here
        # on a step that lives.
        num_fell_back = int(fell_back.sum())
        num_nan_min = int((fell_back & torch.isnan(min_score)).sum())
        num_inf_min = num_fell_back - num_nan_min
        # AND THE TWO NUMBERS THAT SAY WHY A VOXEL STILL HAS NO REPRESENTATIVE.
        #
        # If the fallback works as written, a voxel with non-finite `min_score`
        # has EVERY row admitted as a candidate and therefore cannot end up
        # missing.  On 2026-09-10 twenty-two still did.  Exactly two things can
        # produce that, and they are distinguished by whether those voxels'
        # `min_score` is finite:
        #   missing & non-finite min_score  => the fallback is not reaching them
        #       (the gate or its indexing is wrong).
        #   missing & finite min_score      => `min_score` is finite and no row
        #       satisfies `score <= min_score + 1.e-12` anyway, which means the
        #       reduction and the comparison disagree about the same voxel.
        # Printing both is the alternative to picking one.  Per-voxel reads only:
        # no scatter, no gather, no new kernel class on this path.
        num_missing = int(missing.sum())
        missing_nonfinite_min = int((missing & (~torch.isfinite(min_score))).sum())
        missing_finite_min = num_missing - missing_nonfinite_min
        # `print`, NOT `warnings.warn`.  `src/main.py:598` calls
        # `warnings.filterwarnings("ignore")` at the training entry point, so every
        # Python warning raised anywhere in this process is discarded.  Three
        # rounds of instrumentation went into that void, and the resulting "zero
        # fallback warnings" was then used as evidence -- a broken instrument
        # reporting a zero, which is worse than no instrument.  `print` is the
        # channel `model_wrapper.py:1942` already uses for `train step` lines, and
        # those demonstrably reach the mirrored training log.
        #
        # `flush=True` because a CUDA abort does not run buffer flushing: an
        # unflushed diagnostic on a step that dies is another dead instrument.
        #
        # THE GATE IS THE DISJUNCTION so that this line is also its own non-zero
        # control.  The raise below is known to reach the log (it has, three
        # times).  If the raise appears and this line does not, the channel is
        # still dead and no zero it would have printed may be believed.
        print(
            "[me_fea] surface representative: "
            f"{num_fell_back} of {mean_points.shape[0]} voxels fell back to their "
            f"lowest-indexed member ({num_nan_min} NaN min_score, "
            f"{num_inf_min} +inf); "
            f"{num_missing} still have no representative "
            f"({missing_nonfinite_min} with non-finite min_score => the fallback "
            f"is not reaching them, {missing_finite_min} with finite min_score => "
            "reduction and comparison disagree)",
            flush=True,
        )
    if missing_any:
        # THE EMPTY-VOXEL INVARIANT.  Still fatal, and now the only route here:
        # any voxel with at least one point selects a member, either by rank or by
        # the fallback above.  That claim was made once before and measured false,
        # so it is VERIFIED here rather than assumed -- the counts below say which
        # kind of voxel was actually found, and a populated one appearing in this
        # message means the fallback did not hold and the message says so.
        #
        # INDEX RANGE, stated because an out-of-bounds index cost a restart on
        # 2026-09-10.  The scatter below indexes a `mean_points`-sized tensor with
        # `inverse_indices`, which is the same index and the same target size as
        # the `min_score` reduction far above; an out-of-range value would have
        # asserted there first, so this line adds no new range risk.  A runtime
        # range check inside this function is not available cheaply: reading
        # `inverse_indices.max()` costs a host sync on every step, and on CUDA a
        # violation is reported asynchronously at the next synchronizing call --
        # which is precisely why the 05:42 crash pointed at a `torch.bincount`
        # several hundred lines away from the kernel that actually failed.  The
        # range precondition is therefore the caller's (`torch.unique(...,
        # return_inverse=True)` produces it by construction) and is covered by a
        # CPU test, where the same violation raises cleanly instead of asserting.
        voxel_point_count = torch.zeros(
            mean_points.shape[0],
            dtype=torch.long,
            device=points.device,
        )
        voxel_point_count.scatter_add_(
            0,
            inverse_indices,
            torch.ones_like(inverse_indices),
        )
        empty_voxels = int((missing & (voxel_point_count == 0)).sum())
        populated_voxels = int((missing & (voxel_point_count > 0)).sum())
        raise RuntimeError(
            "Could not select a surface representative for every voxel: "
            f"{int(missing.sum())} of {mean_points.shape[0]} voxels have none. "
            f"{empty_voxels} received no points at all (broken voxel partition; "
            "this is the invariant the check exists for). "
            f"{populated_voxels} have points but no selectable representative "
            "(the unrankable-voxel fallback should make this unreachable; if it "
            "is non-zero, that fallback is what to look at, not the partition)."
        )

    return representative_indices


def _select_confidence_medoid_points(
    points: torch.Tensor,
    inverse_indices: torch.Tensor,
    mean_points: torch.Tensor,
    confidence_weights: torch.Tensor,
    min_confidence: float = 0.05,
    relative_confidence: float = 0.25,
) -> torch.Tensor:
    """Choose a real surface point near each confidence-weighted voxel center."""
    representative_indices = _select_confidence_medoid_indices(
        points,
        inverse_indices,
        mean_points,
        confidence_weights,
        min_confidence,
        relative_confidence,
    )
    return points[representative_indices]


def _select_diverse_surface_indices(
    points: torch.Tensor,
    inverse_indices: torch.Tensor,
    mean_points: torch.Tensor,
    confidence_weights: torch.Tensor,
    num_representatives: int,
    voxel_resolution: torch.Tensor,
    auxiliary_features: Optional[torch.Tensor] = None,
    auxiliary_weight: float = 1.0,
    min_confidence: float = 0.05,
    view_ids: Optional[torch.Tensor] = None,
    return_validity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Greedily retain diverse observed point/color rows inside every voxel."""
    if (
        isinstance(num_representatives, bool)
        or not isinstance(num_representatives, int)
        or num_representatives <= 0
    ):
        raise ValueError("num_representatives must be a positive integer")
    if voxel_resolution.shape != (mean_points.shape[0],):
        raise ValueError("voxel_resolution must contain one value per voxel")
    if auxiliary_features is not None and auxiliary_features.shape[0] != points.shape[0]:
        raise ValueError("auxiliary_features must have one row per point")
    if view_ids is not None:
        if view_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("view_ids must use an integer dtype")
        if tuple(view_ids.shape) != (points.shape[0],):
            raise ValueError("view_ids must have one entry per point")
    if auxiliary_weight < 0:
        raise ValueError("auxiliary_weight must be non-negative")

    first = _select_confidence_medoid_indices(
        points,
        inverse_indices,
        mean_points,
        confidence_weights,
        min_confidence,
    )
    representatives = [first]
    representative_views = None if view_ids is None else [view_ids[first]]
    validities = [torch.ones_like(first, dtype=torch.bool)]
    if num_representatives == 1:
        indices = first.unsqueeze(1)
        validity = validities[0].unsqueeze(1)
        return (indices, validity) if return_validity else indices

    point_indices = torch.arange(points.shape[0], device=points.device)
    chosen = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    chosen[first] = True
    eligible = _confidence_eligibility_mask(
        inverse_indices,
        confidence_weights,
        mean_points.shape[0],
        min_confidence,
    )
    resolution = voxel_resolution[inverse_indices].clamp_min(1.e-8).unsqueeze(1)

    def distance_to(selected: torch.Tensor) -> torch.Tensor:
        selected_for_point = selected[inverse_indices]
        distance = ((points - points[selected_for_point]) / resolution).square().sum(1)
        if auxiliary_features is not None and auxiliary_weight > 0:
            auxiliary_distance = (
                auxiliary_features - auxiliary_features[selected_for_point]
            ).square().mean(1)
            distance = distance + auxiliary_weight * auxiliary_distance
        return distance

    minimum_distance = distance_to(first)
    num_voxels = mean_points.shape[0]
    for _ in range(1, num_representatives):
        score = minimum_distance * confidence_weights.clamp_min(1.e-4).sqrt()
        candidate_mask = eligible & (~chosen) & torch.isfinite(score)
        if representative_views is not None:
            already_represented = torch.zeros_like(candidate_mask)
            for selected_views in representative_views:
                already_represented |= view_ids == selected_views[inverse_indices]
            unrepresented_candidate = candidate_mask & (~already_represented)
            has_unrepresented = torch.zeros(
                num_voxels,
                dtype=torch.int8,
                device=points.device,
            )
            has_unrepresented.scatter_reduce_(
                0,
                inverse_indices,
                unrepresented_candidate.to(torch.int8),
                reduce="amax",
                include_self=True,
            )
            has_unrepresented = has_unrepresented.bool()
            candidate_mask &= (
                ~has_unrepresented[inverse_indices]
            ) | (~already_represented)
        score = torch.where(
            candidate_mask,
            score,
            score.new_full(score.shape, -torch.inf),
        )
        maximum = score.new_full((num_voxels,), -torch.inf)
        maximum.scatter_reduce_(
            0,
            inverse_indices,
            score,
            reduce="amax",
            include_self=True,
        )
        sentinel = points.shape[0]
        gathered_max = maximum[inverse_indices]
        finfo = torch.finfo(score.dtype)
        ulp_tol = _SURFACE_MEDOID_TOLERANCE_ULPS * finfo.eps * gathered_max.abs() + finfo.tiny
        candidates = torch.where(
            candidate_mask & (score >= gathered_max - ulp_tol),
            point_indices,
            point_indices.new_full(point_indices.shape, sentinel),
        )
        selected = point_indices.new_full((num_voxels,), sentinel)
        selected.scatter_reduce_(
            0,
            inverse_indices,
            candidates,
            reduce="amin",
            include_self=True,
        )
        valid = selected != sentinel
        # Preserve a fixed tensor shape while explicitly marking fallback rows as
        # inactive. The encoder forces their opacity to zero.
        safe_selected = torch.where(valid, selected, first)
        representatives.append(safe_selected)
        if representative_views is not None:
            representative_views.append(view_ids[safe_selected])
        validities.append(valid)
        chosen[safe_selected[valid]] = True
        if len(representatives) < num_representatives:
            minimum_distance = torch.minimum(
                minimum_distance,
                distance_to(safe_selected),
            )

    indices = torch.stack(representatives, dim=1)
    validity = torch.stack(validities, dim=1)
    return (indices, validity) if return_validity else indices


def _assign_selected_points_to_representative_slots(
    points: torch.Tensor,
    inverse_indices: torch.Tensor,
    representative_indices: torch.Tensor,
    representative_validity: torch.Tensor,
    voxel_resolution: torch.Tensor,
    auxiliary_features: Optional[torch.Tensor] = None,
    auxiliary_weight: float = 1.0,
) -> torch.Tensor:
    """Assign selected points without materializing point-by-slot tensors."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [point, 3]")
    if inverse_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("inverse_indices must use an integer dtype")
    if tuple(inverse_indices.shape) != (points.shape[0],):
        raise ValueError("inverse_indices must have one entry per point")
    if representative_indices.ndim != 2:
        raise ValueError("representative_indices must have shape [voxel, slot]")
    num_voxels, num_slots = representative_indices.shape
    if num_slots <= 0:
        raise ValueError("representative_indices must contain at least one slot")
    if (
        representative_validity.dtype != torch.bool
        or tuple(representative_validity.shape) != (num_voxels, num_slots)
    ):
        raise ValueError("representative_validity must be a boolean voxel-slot mask")
    if tuple(voxel_resolution.shape) != (num_voxels,):
        raise ValueError("voxel_resolution must contain one value per voxel")
    if auxiliary_features is not None and tuple(auxiliary_features.shape[:1]) != (
        points.shape[0],
    ):
        raise ValueError("auxiliary_features must have one row per point")
    if auxiliary_weight < 0:
        raise ValueError("auxiliary_weight must be non-negative")
    if (
        _index_validation_enabled(representative_validity)
        and not bool(representative_validity[:, 0].all())
    ):
        raise RuntimeError("The first representative slot must be valid for every voxel")

    # Hard assignment is intentionally non-differentiable. Iterate over the
    # fixed, small slot axis so high-context inputs never materialize P x S x C.
    with torch.no_grad():
        point_resolution = voxel_resolution[inverse_indices].clamp_min(1.e-8)
        assigned_slots = torch.zeros_like(inverse_indices)
        minimum_distance = points.new_full((points.shape[0],), torch.inf)
        for slot in range(num_slots):
            representative_rows = representative_indices[:, slot][inverse_indices]
            distance = (
                (points - points[representative_rows])
                / point_resolution.unsqueeze(1)
            ).square().sum(1)
            if auxiliary_features is not None and auxiliary_weight > 0:
                distance = distance + auxiliary_weight * (
                    auxiliary_features - auxiliary_features[representative_rows]
                ).square().mean(1)
            valid_for_point = representative_validity[:, slot][inverse_indices]
            distance.masked_fill_(
                ~(valid_for_point & torch.isfinite(distance)),
                torch.inf,
            )
            # Strictly lower keeps slot ties deterministic in favor of the first
            # representative, matching the ordered surface-slot contract.
            update = distance < minimum_distance
            minimum_distance = torch.where(update, distance, minimum_distance)
            assigned_slots.masked_fill_(update, slot)

        # A valid representative always owns its anchor observation, even when
        # coincident representatives would otherwise tie into an earlier slot.
        for slot in range(num_slots):
            anchor_rows = representative_indices[:, slot]
            current_slots = assigned_slots[anchor_rows]
            assigned_slots.scatter_(
                0,
                anchor_rows,
                torch.where(
                    representative_validity[:, slot],
                    current_slots.new_full(current_slots.shape, slot),
                    current_slots,
                ),
            )
        return inverse_indices.to(torch.long) * num_slots + assigned_slots.to(torch.long)


def _aggregate_representative_feature_groups(
    features: torch.Tensor,
    group_indices: torch.Tensor,
    *,
    num_voxels: int,
    num_slots: int,
    point_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pool feature rows into cap-aligned voxel-slot groups."""
    if features.ndim != 2:
        raise ValueError("features must have shape [point, channel]")
    if group_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("group_indices must use an integer dtype")
    if tuple(group_indices.shape) != (features.shape[0],):
        raise ValueError("group_indices must have one entry per feature row")
    if num_voxels <= 0 or num_slots <= 0:
        raise ValueError("num_voxels and num_slots must be positive")
    if point_weights is not None and tuple(point_weights.shape) != (
        features.shape[0],
    ):
        raise ValueError("point_weights must have one value per feature row")

    num_groups = num_voxels * num_slots
    if (
        _index_validation_enabled(group_indices)
        and group_indices.numel()
        and (
            int(group_indices.min()) < 0
            or int(group_indices.max()) >= num_groups
        )
    ):
        raise ValueError("group_indices must refer to voxel-slot groups")
    channels = features.shape[1]
    pooled = features.new_zeros((num_groups, channels))
    if point_weights is None:
        pooled.scatter_add_(
            0,
            group_indices.unsqueeze(1).expand(-1, channels),
            features,
        )
        denominator = torch.bincount(
            group_indices,
            minlength=num_groups,
        ).to(dtype=features.dtype)
    else:
        aggregation_weights = point_weights.to(dtype=features.dtype)
        weighted_features = features * aggregation_weights.unsqueeze(1)
        pooled.scatter_add_(
            0,
            group_indices.unsqueeze(1).expand(-1, channels),
            weighted_features,
        )
        denominator = features.new_zeros(num_groups)
        denominator.scatter_add_(0, group_indices, aggregation_weights)
    return (
        pooled / denominator.clamp_min(1.e-8).unsqueeze(1)
    ).reshape(num_voxels, num_slots, channels)


@torch.no_grad()
def _aggregate_representative_local_geometry(
    points: torch.Tensor,
    inverse_indices: torch.Tensor,
    representative_indices: torch.Tensor,
    representative_validity: torch.Tensor,
    group_indices: torch.Tensor,
    voxel_resolution: torch.Tensor,
    point_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Summarize each hard-assigned surface cluster relative to its anchor."""
    if points.ndim != 2 or points.shape[1] != 3 or not points.is_floating_point():
        raise ValueError("points must be floating point with shape [point, 3]")
    if inverse_indices.dtype not in (torch.int32, torch.int64) or tuple(
        inverse_indices.shape
    ) != (points.shape[0],):
        raise ValueError("inverse_indices must be integer with one entry per point")
    if representative_indices.ndim != 2 or representative_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("representative_indices must be integer [voxel, slot]")
    num_voxels, num_slots = representative_indices.shape
    if num_voxels <= 0 or num_slots <= 0:
        raise ValueError("representative_indices must contain voxel-slot rows")
    if (
        representative_validity.dtype != torch.bool
        or tuple(representative_validity.shape) != (num_voxels, num_slots)
    ):
        raise ValueError("representative_validity must be a boolean voxel-slot mask")
    if group_indices.dtype not in (torch.int32, torch.int64) or tuple(
        group_indices.shape
    ) != (points.shape[0],):
        raise ValueError("group_indices must be integer with one entry per point")
    if tuple(voxel_resolution.shape) != (num_voxels,):
        raise ValueError("voxel_resolution must contain one value per voxel")
    if point_weights is not None and tuple(point_weights.shape) != (
        points.shape[0],
    ):
        raise ValueError("point_weights must have one value per point")

    num_groups = num_voxels * num_slots
    if _index_validation_enabled(group_indices) and group_indices.numel():
        if int(group_indices.min()) < 0 or int(group_indices.max()) >= num_groups:
            raise ValueError("group_indices must refer to voxel-slot groups")
        if not torch.equal(
            torch.div(group_indices, num_slots, rounding_mode="floor"),
            inverse_indices,
        ):
            raise ValueError("group_indices must preserve each point's voxel row")

    # Geometry moments remain stable under autocast and large-context reductions.
    points_float = points.to(dtype=torch.float32)
    weights = (
        points_float.new_ones(points.shape[0])
        if point_weights is None
        else point_weights.to(device=points.device, dtype=torch.float32)
    )
    weights = torch.nan_to_num(
        weights,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0)
    group_indices = group_indices.to(torch.long)
    point_voxels = inverse_indices.to(torch.long)
    point_slots = torch.remainder(group_indices, num_slots)
    anchor_rows = representative_indices.to(torch.long)[point_voxels, point_slots]
    resolution = torch.nan_to_num(
        voxel_resolution.to(dtype=torch.float32),
        nan=1.0,
        posinf=1.0,
        neginf=1.0,
    ).abs().clamp_min(1.e-8)
    displacement = (
        points_float - points_float[anchor_rows]
    ) / resolution[point_voxels].unsqueeze(1)
    displacement = torch.nan_to_num(
        displacement,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    cluster_mass = points_float.new_zeros(num_groups)
    cluster_mass.scatter_add_(0, group_indices, weights)
    weighted_displacement = displacement * weights.unsqueeze(1)
    first_moment = points_float.new_zeros((num_groups, 3))
    first_moment.scatter_add_(
        0,
        group_indices.unsqueeze(1).expand(-1, 3),
        weighted_displacement,
    )
    second_moment = points_float.new_zeros((num_groups, 3))
    second_moment.scatter_add_(
        0,
        group_indices.unsqueeze(1).expand(-1, 3),
        displacement.square() * weights.unsqueeze(1),
    )

    safe_cluster_mass = cluster_mass.clamp_min(1.e-8).unsqueeze(1)
    mean = first_moment / safe_cluster_mass
    variance = (second_moment / safe_cluster_mass - mean.square()).clamp_min(0)
    _safe_var = torch.where(variance > 0, variance, torch.ones_like(variance))
    twice_std = torch.where(variance > 0, 2 * (_safe_var + 1.e-12).sqrt(), torch.zeros_like(variance))

    voxel_mass = points_float.new_zeros(num_voxels)
    voxel_mass.scatter_add_(0, point_voxels, weights)
    group_voxels = torch.arange(
        num_voxels,
        device=points.device,
    ).repeat_interleave(num_slots)
    has_voxel_mass = voxel_mass[group_voxels] > 0
    relative_mass = 2 * cluster_mass / voxel_mass[
        group_voxels
    ].clamp_min(1.e-8) - 1
    relative_mass = torch.where(
        has_voxel_mass,
        relative_mass,
        torch.zeros_like(relative_mass),
    )

    statistics = torch.cat(
        (mean, twice_std, relative_mass.unsqueeze(1)),
        dim=1,
    ).reshape(num_voxels, num_slots, 7)
    statistics = torch.nan_to_num(
        statistics,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return torch.where(
        representative_validity.unsqueeze(-1),
        statistics,
        torch.zeros_like(statistics),
    )


def _normalized_within_voxel_xyz(
    representative_points: torch.Tensor,
    mean_points: torch.Tensor,
    voxel_resolution: torch.Tensor,
    representative_validity: torch.Tensor,
) -> torch.Tensor:
    """Encode slot geometry relative to its voxel mean and world-space scale."""
    if representative_points.ndim != 3 or representative_points.shape[-1] != 3:
        raise ValueError("representative_points must have shape [voxel, slot, 3]")
    num_voxels, num_slots, _ = representative_points.shape
    if tuple(mean_points.shape) != (num_voxels, 3):
        raise ValueError("mean_points must have shape [voxel, 3]")
    if tuple(voxel_resolution.shape) != (num_voxels,):
        raise ValueError("voxel_resolution must have one value per voxel")
    if (
        representative_validity.dtype != torch.bool
        or tuple(representative_validity.shape) != (num_voxels, num_slots)
    ):
        raise ValueError("representative_validity must be a boolean voxel-slot mask")

    normalized = (
        representative_points - mean_points.unsqueeze(1)
    ) / voxel_resolution[:, None, None].clamp_min(1.e-8)
    return torch.where(
        representative_validity.unsqueeze(-1),
        normalized,
        torch.zeros_like(normalized),
    )


def project_features_to_me(
    intrinsics,
    extrinsics,
    out,
    depth,
    voxel_resolution,
    b,
    v,
    max_sparse_voxels_per_sample: Optional[int] = None,
    return_stats: bool = False,
    auxiliary_features: Optional[torch.Tensor] = None,
    return_auxiliary: bool = False,
    confidence: Optional[torch.Tensor] = None,
    view_balanced: bool = False,
    append_voxel_statistics: bool = False,
    anchor_position_mode: str = "mean",
    min_view_confidence: float = 0.05,
    view_confidence_floor: float = 0.1,
    view_confidence_power: float = 0.5,
    target_voxel_to_pixel_ratio: Optional[float] = None,
    minimum_voxel_to_pixel_ratio: Optional[float] = None,
    revoxelize_max_resolution: float = 0.4,
    revoxelize_max_scale: float = 2.0,
    revoxelize_max_rounds: int = 4,
    revoxelize_margin: float = 1.05,
    revoxelize_geometry_ceiling: bool = False,
    refine_min_resolution: float = 0.001,
    refine_max_scale: float = 16.0,
    refine_max_rounds: int = 6,
    refine_margin: float = 0.95,
    auxiliary_aggregation_mode: str = "mean",
    surface_representatives: int = 1,
    representative_color_weight: float = 1.0,
    representative_view_diverse: bool = False,
    append_surface_auxiliary_to_features: bool = False,
    return_representative_validity: bool = False,
    return_representative_conditioning: bool = False,
    return_representative_regression_inputs: bool = False,
    representative_feature_aggregation_mode: str = "point",
    representative_omega_channels: Optional[int] = None,
    return_representative_local_geometry: bool = False,
    return_voxel_evidence: bool = False,
    covisibility_subdivision_factor: int = 1,
    covisibility_min_support: int = 2,
    voxel_levels: int = 1,
    voxel_level_consensus: str = "off",
    voxel_level_footprint_multiplier: float = 8.0,
    voxel_level_refine_min_support: int = 0,
    minkowski_memory_efficient: bool = False,
    radial_contraction: bool = False,
    radial_contraction_quantile: float = 0.25,
    voxel_level_content_mode: str = "off",
    context_images: Optional[torch.Tensor] = None,
):
    device = out.device
  
    h, w = depth.shape[2:]
    feats_flat = _flatten_image_features(
        out,
        b=b,
        v=v,
        h=h,
        w=w,
        name="out",
    )
    auxiliary_flat = None
    if auxiliary_features is not None:
        if auxiliary_features.device != device:
            raise ValueError("auxiliary_features must be on the same device as out")
        auxiliary_flat = _flatten_image_features(
            auxiliary_features,
            b=b,
            v=v,
            h=h,
            w=w,
            name="auxiliary_features",
        )
    if confidence is not None and confidence.device != device:
        raise ValueError("confidence must be on the same device as out")
    confidence_weights = (
        None
        if confidence is None
        else _flatten_confidence(confidence, b=b, v=v, h=h, w=w)
    )
    if view_balanced and confidence_weights is None:
        confidence_weights = out.new_ones(b * v * h * w)
    if anchor_position_mode not in ("mean", "confidence_medoid"):
        raise ValueError(
            "anchor_position_mode must be 'mean' or 'confidence_medoid'"
        )
    if representative_feature_aggregation_mode not in ("point", "local_pool"):
        raise ValueError(
            "representative_feature_aggregation_mode must be 'point' or "
            "'local_pool'"
        )
    if representative_omega_channels is not None and (
        isinstance(representative_omega_channels, bool)
        or not isinstance(representative_omega_channels, int)
        or not 0 < representative_omega_channels <= feats_flat.shape[1]
    ):
        raise ValueError(
            "representative_omega_channels must be null or an integer in "
            "[1, out_channels]"
        )
    if auxiliary_aggregation_mode not in ("mean", "anchor", "surface"):
        raise ValueError(
            "auxiliary_aggregation_mode must be 'mean', 'anchor', or 'surface'"
        )
    if (
        auxiliary_aggregation_mode == "anchor"
        and anchor_position_mode != "confidence_medoid"
    ):
        raise ValueError(
            "anchor auxiliary aggregation requires confidence_medoid anchors"
        )
    if (
        isinstance(surface_representatives, bool)
        or not isinstance(surface_representatives, int)
        or surface_representatives <= 0
    ):
        raise ValueError("surface_representatives must be a positive integer")
    if surface_representatives > 1 and anchor_position_mode != "confidence_medoid":
        raise ValueError(
            "multiple surface representatives require confidence_medoid anchors"
        )
    if not isinstance(representative_view_diverse, bool):
        raise ValueError("representative_view_diverse must be a boolean")
    if representative_view_diverse and surface_representatives <= 1:
        raise ValueError(
            "view-diverse representatives require multiple surface slots"
        )
    if auxiliary_aggregation_mode == "surface" and (
        anchor_position_mode != "confidence_medoid"
        or surface_representatives <= 1
    ):
        raise ValueError(
            "surface auxiliary aggregation requires multiple confidence_medoid representatives"
        )
    if not isinstance(append_surface_auxiliary_to_features, bool):
        raise ValueError("append_surface_auxiliary_to_features must be a boolean")
    if append_surface_auxiliary_to_features and auxiliary_aggregation_mode != "surface":
        raise ValueError(
            "appending surface auxiliary features requires surface aggregation"
        )
    if not isinstance(return_representative_conditioning, bool):
        raise ValueError("return_representative_conditioning must be a boolean")
    if (
        return_representative_conditioning
        and anchor_position_mode != "confidence_medoid"
    ):
        raise ValueError(
            "representative conditioning requires confidence_medoid anchors"
        )
    if not isinstance(return_representative_regression_inputs, bool):
        raise ValueError(
            "return_representative_regression_inputs must be a boolean"
        )
    if (
        return_representative_regression_inputs
        and anchor_position_mode != "confidence_medoid"
    ):
        raise ValueError(
            "representative regression inputs require confidence_medoid anchors"
        )
    if not isinstance(return_representative_local_geometry, bool):
        raise ValueError("return_representative_local_geometry must be a boolean")
    if (
        return_representative_local_geometry
        and anchor_position_mode != "confidence_medoid"
    ):
        # The seven channels are displacements *from the anchor*, so they only
        # mean what section 20.80.1 says they mean when the anchor is the
        # selected observation.  This replaces the old "requires regression
        # inputs" coupling: what the statistics actually need is the medoid, not
        # a regression head (report section 20.80.2).
        raise ValueError(
            "representative local geometry requires confidence_medoid anchors"
        )
    if representative_feature_aggregation_mode == "local_pool":
        if surface_representatives <= 1:
            raise ValueError("local representative pooling requires multiple slots")
        if not return_representative_regression_inputs:
            raise ValueError(
                "local representative pooling requires regression inputs"
            )
        if representative_omega_channels is None:
            raise ValueError(
                "local representative pooling requires representative_omega_channels"
            )
    if not 0 <= min_view_confidence <= 1:
        raise ValueError("min_view_confidence must be in [0, 1]")
    if not 0 < view_confidence_floor <= 1:
        raise ValueError("view_confidence_floor must be in (0, 1]")
    if view_confidence_power <= 0:
        raise ValueError("view_confidence_power must be positive")
    if isinstance(voxel_levels, bool) or not isinstance(voxel_levels, int):
        raise ValueError("voxel_levels must be an integer")
    if voxel_levels < 0:
        raise ValueError("voxel_levels must be 0 (auto unbounded octree) or >= 1")
    if voxel_level_consensus not in ("off",) + LEVEL_CONSENSUS_STATISTICS:
        raise ValueError(
            "voxel_level_consensus must be 'off' or one of "
            f"{LEVEL_CONSENSUS_STATISTICS}, got {voxel_level_consensus!r}"
        )
    if isinstance(voxel_level_refine_min_support, bool) or not isinstance(
        voxel_level_refine_min_support, int
    ):
        raise ValueError("voxel_level_refine_min_support must be an integer")
    if voxel_level_refine_min_support == 1 or voxel_level_refine_min_support < 0:
        raise ValueError(
            "voxel_level_refine_min_support must be 0 (off) or at least 2"
        )
    if (voxel_levels == 0 or voxel_levels > 1) and voxel_level_consensus == "off":
        # Enforced here and not only in the encoder's config validation, because
        # it is a property of the mechanism rather than of the config surface: a
        # level read per point is read per *view*, so one surface seen from two
        # distances would be measured with two rulers and the cell a point lands
        # in would depend on which camera saw it.  20.309.3 step 2 exists to
        # remove exactly that, so "many levels, no consensus" is not a cheaper
        # variant of the arm -- it is the defect the arm was designed against.
        raise ValueError(
            "voxel_levels > 1 requires voxel_level_consensus 'min' or 'median'"
        )
    hierarchical = (voxel_levels == 0) or (voxel_levels > 1) or (voxel_level_refine_min_support > 0)
    if hierarchical and covisibility_subdivision_factor > 1:
        # Both mechanisms decide a per-voxel edge, and they disagree about the
        # coordinate convention: CV emits in units of `r / factor` relative to a
        # parent, the hierarchy emits multiples of a stride on a shared lattice.
        # Running both would give one voxel two edges, so this is refused rather
        # than resolved by precedence.
        raise ValueError(
            "voxel_levels/voxel_level_refine_min_support and "
            "covisibility_subdivision_factor are mutually exclusive"
        )
    if hierarchical and not (return_stats and append_voxel_statistics):
        # Same reason Arm CV requires them: the per-voxel edge leaves this
        # function through the statistics dict, and that is where the head is
        # told how big its own cell is.  Without both, the hierarchy would run
        # and then hand every consumer the unit edge -- silently wrong rather
        # than failed.
        raise ValueError(
            "hierarchical voxel levels require return_stats and "
            "append_voxel_statistics"
        )

    # Read the footprint before `intrinsics` is reshaped for `get_world_rays`:
    # this needs the plain [b, v, 3, 3] form, and reading it here keeps the one
    # place that decides a voxel's width next to the one place that decides
    # where the point is.
    point_footprint = None
    point_footprint_valid = None
    if hierarchical:
        point_footprint, point_footprint_valid = _pixel_footprint_per_point(
            depth,
            intrinsics,
        )

    intrinsics = rearrange(intrinsics, "b v i j -> b v () () () i j")
    extrinsics = rearrange(extrinsics, "b v i j -> b v () () () i j")
    depths = rearrange(depth, "b v h w -> b v (h w) () ()")

    uv_grid = sample_image_grid((h, w), device)[0]
    uv_grid = repeat(uv_grid, "h w c -> 1 v (h w) () () c", v=v)
    origins, directions = get_world_rays(uv_grid, extrinsics, intrinsics)
    world_coords = origins + directions * depths[..., None]
    world_coords = world_coords.squeeze(3).squeeze(3)  # [B, V, N, 3]

    all_points = rearrange(world_coords, POINT_FLATTEN_PATTERN)  # [B*V*N, 3]

    # THE FINITENESS GATE.
    #
    # `depth` is a network output, and Omega's clamp to [near, far] cannot
    # remove a NaN, so one non-finite depth makes one non-finite world point --
    # and one is enough to kill the step.  `_select_confidence_medoid_indices`
    # reduces each voxel's scores with `scatter_reduce(amin)`; NaN propagates
    # through that reduction, and `NaN <= NaN` is False for every member, so no
    # candidate index is ever written and the sentinel survives into the raise
    # at the top of this file.  Report 20.131.1 argued that raise unreachable:
    # the argument is correct about *eligibility* -- the clamp in
    # `_confidence_eligibility_mask` really does keep one point per voxel
    # eligible -- and silent about *finiteness*, which is the case where
    # eligibility holds and the comparison still selects nothing.  The LP960
    # delivery arm hit it on rank 4 twice, at steps 104010 and 104001.
    #
    # WHY THE GATE IS HERE AND NOT NEXT TO THE CODE THAT RAISES.  The voxel
    # partition is `torch.unique` over the rows that reach
    # `_quantize_surface_points`, so a voxel exists only because some surviving
    # point created it: dropping a row *above* the quantizer cannot leave a
    # voxel with no points.  Dropping the same row *below* it would empty
    # voxels instead, which is the other -- and equally fatal -- route into the
    # very same raise.  That raise is left intact so the empty-voxel route can
    # still fire; only the NaN route is closed.
    #
    # The predicate is the one this module and the pixel-aligned arm already
    # use: `_pixel_footprint_per_point` above marks a point invalid when its
    # depth is not finite and positive and says in as many words that "their
    # world coordinate is meaningless too", and
    # `encoder_volsplat_vggt.py:4128` builds `finite_anchor` the same way.
    # Reading finiteness off `all_points` rather than off `depth` also covers
    # a non-finite camera, which the depth-only predicate would miss.
    batch_indices = _batch_ids_for_flattened_pixels(
        b=b,
        v=v,
        h=h,
        w=w,
        device=device,
    )
    nonfinite_point = ~torch.isfinite(all_points).all(dim=-1)
    # Computed on EVERY step, dropped points or not.  `reduce_stats_across_ranks`
    # skips a reduction whose source key is absent (`model_wrapper.py:237-238`)
    # and stacks the survivors into one `all_reduce`, so a key present on some
    # ranks and missing on others would change that collective's shape and hang
    # the job.  An unconditional key cannot do that.
    #
    # The reshape is the counting trick that keeps this cheap: the flatten is
    # `(b v n)`, b-major, so row `i` of the view is sample `i`.  Summing the
    # bool directly avoids materialising a float copy of a fifteen-million-row
    # tensor on an arm that already skips ten percent of its steps to OOM.
    # float32 rather than the point dtype because this is a count, and a count
    # of a few thousand stops being exact in float16.
    nonfinite_points_per_sample = (
        nonfinite_point.view(b, v * h * w).sum(dim=1).to(dtype=torch.float32)
    )
    surface_nonfinite_point_fraction = nonfinite_points_per_sample / float(v * h * w)
    # `None` means "nothing was dropped", and on that path every tensor below
    # is bit-for-bit what it was before this gate existed.  That matters on a
    # delivery arm: the gate changes the arithmetic only for batches that would
    # otherwise have crashed.
    finite_point_mask = None
    # One scalar host sync, on a path that already pays for one inside the
    # refinement loop (`if bool(over.any())`).  It buys the common case: no
    # 15M-row gather when there is nothing to drop.
    if bool(nonfinite_points_per_sample.sum() > 0):
        finite_points_per_sample = (
            float(v * h * w) - nonfinite_points_per_sample
        )
        if bool((finite_points_per_sample <= 0).any()):
            # Deliberately loud, and deliberately NOT the medoid raise.  A
            # sample with no finite surface point has no surface to voxelize;
            # continuing would hand MinkowskiEngine an empty coordinate tensor
            # and fail later somewhere with no bearing on the cause.  This is
            # not expected to fire in practice: a degenerate baseline falls
            # back to a finite metric scale of 1.0
            # (`compute_metric_scale_with_fallback`), so whole-sample
            # non-finiteness means the depth head itself produced no usable
            # geometry.
            raise RuntimeError(
                "every surface point of at least one sample is non-finite; "
                "per-sample finite point counts "
                f"{finite_points_per_sample.detach().cpu().tolist()} out of "
                f"{v * h * w}"
            )
        finite_point_mask = ~nonfinite_point
        all_points = all_points[finite_point_mask]
        batch_indices = batch_indices[finite_point_mask]
        feats_flat = feats_flat[finite_point_mask]
        if auxiliary_flat is not None:
            auxiliary_flat = auxiliary_flat[finite_point_mask]
        if confidence_weights is not None:
            confidence_weights = confidence_weights[finite_point_mask]
        if point_footprint is not None:
            point_footprint = point_footprint[finite_point_mask]
        if point_footprint_valid is not None:
            point_footprint_valid = point_footprint_valid[finite_point_mask]

    voxel_resolution_per_sample = _voxel_resolution_per_sample(
        voxel_resolution,
        batch_size=b,
        device=device,
        dtype=all_points.dtype,
    )

    with torch.no_grad():
        # `batch_indices` is built and masked by the finiteness gate above, so
        # it is not rebuilt here.  Every other per-point tensor in this
        # function is either derived from it or masked at its own construction
        # site; the only two that are neither are `view_ids` and
        # `flattened_directions`, both marked where they are built.
        point_level = None
        point_stride = None
        min_level = 0
        base_per_point = None
        if hierarchical:
            # `min_level` opens the family below the base edge exactly when the
            # refinement half is on, and the lattice unit is that level's edge.
            # With refinement off the family is {base, 2*base, ...} and the unit
            # is `base` itself, so a `voxel_levels == 1` run with refinement off
            # reproduces the flat grid bit for bit rather than approximately.
            min_level = -1 if voxel_level_refine_min_support > 0 else 0
            unit_per_sample = voxel_resolution_per_sample * float(2.0**min_level)
            # Levels are fixed against the *base* edge, once, before the density
            # controller runs.  The controller then scales every level together,
            # so a sample that gets requantized keeps the same hierarchy instead
            # of re-sorting its points between rounds.
            base_per_point = voxel_resolution_per_sample[batch_indices]
            if voxel_level_content_mode != "off" and context_images is not None:
                bw = _nyquist_content_bandwidth(context_images, depth, voxel_level_content_mode)
                if finite_point_mask is not None:
                    bw = bw[finite_point_mask]
                # Content smoothness coarsens at most 2 dyadic levels (bw >= 0.25 -> <= 4x = 8px on screen),
                # while geometric projective footprint (d_p / f_p) scales unboundedly with scene depth!
                bw_bounded = bw.clamp(min=0.25, max=1.0) if voxel_levels == 0 else bw
                eff_footprint = point_footprint / bw_bounded.to(dtype=point_footprint.dtype)
            else:
                eff_footprint = point_footprint
            if voxel_levels == 0:
                point_level, active_octree_levels = _auto_scene_octree_levels(
                    eff_footprint,
                    point_footprint_valid,
                    base_per_point,
                    voxel_level_footprint_multiplier,
                )
            else:
                active_octree_levels = voxel_levels
                point_level = _voxel_levels_per_point(
                    eff_footprint,
                    point_footprint_valid,
                    base_per_point,
                    active_octree_levels,
                    voxel_level_footprint_multiplier,
                )
            if voxel_level_consensus == "octree_bottom_up":
                point_level = _octree_bottom_up_consensus(
                    all_points,
                    batch_indices,
                    base_per_point,
                    point_level,
                    active_levels=active_octree_levels,
                )
            elif voxel_level_consensus != "off":
                _coarse_keys, coarse_index = _coarse_cell_index(
                    all_points,
                    batch_indices,
                    base_per_point,
                    active_octree_levels,
                )
                point_level = _consensus_levels_per_point(
                    point_level,
                    coarse_index,
                    voxel_levels=active_octree_levels,
                    statistic=voxel_level_consensus,
                )
            point_stride = _level_strides(point_level, min_level)
            voxel_resolution_per_sample = unit_per_sample
        radial_origin = None
        radial_r_ref = None
        quant_points = all_points
        if radial_contraction and not hierarchical:
            radial_origin = extrinsics[:, :, 0, 0, 0, :3, 3].mean(dim=1).to(device=device, dtype=all_points.dtype)
            rel = all_points - radial_origin[batch_indices]
            dist = torch.linalg.norm(rel, dim=-1).clamp_min(1e-6)
            r_refs = []
            for bi in range(b):
                d_bi = dist[batch_indices == bi]
                if d_bi.numel() > 200000:
                    stride_q = max(1, d_bi.numel() // 200000)
                    d_bi = d_bi[::stride_q]
                r_q = torch.quantile(d_bi.float(), radial_contraction_quantile).clamp_min(0.25)
                r_refs.append(r_q)
            radial_r_ref = torch.stack(r_refs).to(device=device, dtype=all_points.dtype)
            r_ref_pt = radial_r_ref[batch_indices]
            far_mask = dist > r_ref_pt
            scale_c = torch.where(
                far_mask,
                (1.0 + torch.log((dist / r_ref_pt).clamp_min(1.0))) * (r_ref_pt / dist),
                torch.ones_like(dist),
            )
            quant_points = rel * scale_c.unsqueeze(-1)
        (
            unique_coords,
            inverse_indices,
            counts,
            voxel_resolution_per_sample,
            requantization_steps,
            requantization_target_satisfied,
            initial_raw_num_voxels,
            requantization_ceiling,
            refinement_steps,
            refinement_target_satisfied,
            refinement_floor,
        ) = _quantize_surface_points(
            quant_points,
            batch_indices,
            voxel_resolution_per_sample,
            batch_size=b,
            points_per_sample=v * h * w,
            reference_pixels_per_sample=h * w,
            target_voxel_to_pixel_ratio=target_voxel_to_pixel_ratio,
            minimum_voxel_to_pixel_ratio=minimum_voxel_to_pixel_ratio,
            revoxelize_max_resolution=revoxelize_max_resolution,
            revoxelize_max_scale=revoxelize_max_scale,
            revoxelize_max_rounds=revoxelize_max_rounds,
            revoxelize_margin=revoxelize_margin,
            revoxelize_geometry_ceiling=revoxelize_geometry_ceiling,
            refine_min_resolution=refine_min_resolution,
            refine_max_scale=refine_max_scale,
            refine_max_rounds=refine_max_rounds,
            refine_margin=refine_margin,
            point_stride=point_stride,
        )

    num_raw_voxels = unique_coords.shape[0]

    view_support = None
    raw_view_support = None
    view_ids = None
    point_weights = confidence_weights
    subdividing = covisibility_subdivision_factor > 1
    refining_levels = voxel_level_refine_min_support > 0
    # Arm CV needs the support counts to *decide* the partition, so when it is
    # on they are no longer optional -- the consumer list below stops being the
    # thing that gates them.
    want_support = subdividing or refining_levels or (
        view_balanced
        or return_stats
        or append_voxel_statistics
        or representative_view_diverse
        or return_representative_regression_inputs
        or return_voxel_evidence
    )
    if want_support:
        # Built from the pixel grid, so it is one of the two per-point tensors
        # the finiteness gate above cannot reach at its own site.  It is
        # indexed by row numbers into `all_points` further down, so it has to
        # lose exactly the rows `all_points` lost.
        view_ids = _view_ids_for_flattened_pixels(
            b=b,
            v=v,
            h=h,
            w=w,
            device=device,
        )
        if finite_point_mask is not None:
            view_ids = view_ids[finite_point_mask]
        support_confidence = (
            out.new_ones(inverse_indices.shape[0])
            if confidence_weights is None
            else confidence_weights
        )

        def read_support(voxel_inverse, voxel_count):
            return _view_balanced_weights_and_support(
                voxel_inverse,
                support_confidence,
                view_ids,
                voxel_count,
                v,
                min_view_confidence,
                view_confidence_floor,
                view_confidence_power,
            )

        (
            balanced_weights,
            view_support,
            raw_view_support,
        ) = read_support(inverse_indices, num_raw_voxels)
        if view_balanced:
            point_weights = balanced_weights

    voxel_resolution_per_voxel = None
    covisibility_statistics = None
    hierarchy_statistics = None
    if hierarchical:
        # The controller has settled by now, so this is the unit of the lattice
        # every level below is expressed on.
        unit_per_sample = voxel_resolution_per_sample
        ceiling_per_sample = float(v * h * w)
        ceiling_fired = unit_per_sample.new_zeros(b)
        coarse_voxels_per_sample = torch.bincount(
            unique_coords[:, 0].long(),
            minlength=b,
        ).to(unit_per_sample.dtype)
        if refining_levels:
            with torch.no_grad():
                refined_level = _refine_low_support_levels(
                    point_level,
                    inverse_indices,
                    raw_view_support,
                    min_support=voxel_level_refine_min_support,
                    min_level=min_level,
                )
                candidate = _quantize_at_levels(
                    all_points,
                    batch_indices,
                    unit_per_sample,
                    refined_level,
                    min_level,
                )
                # 20.309.3 step 4, and 20.168.4's ceiling verbatim: a record may
                # never emit more voxels than `ctx * H * W`, the count a
                # pixel-aligned method emits.  See
                # `_revert_levels_over_ceiling` for why this can never fire and
                # why it is kept anyway.
                over = torch.bincount(
                    candidate[0][:, 0].long(),
                    minlength=b,
                ) > int(ceiling_per_sample)
                ceiling_fired = over.to(unit_per_sample.dtype)
                if bool(over.any()):
                    refined_level = _revert_levels_over_ceiling(
                        refined_level,
                        point_level,
                        over,
                        batch_indices,
                    )
                    candidate = _quantize_at_levels(
                        all_points,
                        batch_indices,
                        unit_per_sample,
                        refined_level,
                        min_level,
                    )
                unique_coords, inverse_indices, counts = candidate
                point_level = refined_level
            num_raw_voxels = unique_coords.shape[0]
            # The partition moved, so every quantity indexed by it is stale.
            # Recomputing is not an optimisation: `point_weights`,
            # `view_support` and `raw_view_support` feed selection, aggregation
            # and the reported co-visibility, and a count taken on the
            # pre-refinement cells would describe a partition that is gone.
            (
                balanced_weights,
                view_support,
                raw_view_support,
            ) = read_support(inverse_indices, num_raw_voxels)
            if view_balanced:
                point_weights = balanced_weights

        voxel_level = _voxel_levels_from_points(
            point_level,
            inverse_indices,
            num_raw_voxels,
            min_level,
        )
        voxel_batch = unique_coords[:, 0].long()
        voxel_resolution_per_voxel = unit_per_sample[voxel_batch] * torch.pow(
            2.0,
            (voxel_level - min_level).to(unit_per_sample.dtype),
        )
        fine_voxels_per_sample = torch.bincount(
            voxel_batch,
            minlength=b,
        ).to(unit_per_sample.dtype)

        def level_fraction(mask: torch.Tensor) -> torch.Tensor:
            return _per_sample_mean(mask.to(unit_per_sample.dtype), voxel_batch, b)

        # `ModelWrapper` logs every stats value as `value.detach().mean()`, so
        # each of these is a per-sample float tensor.  A bare int would crash the
        # logger at the first training step rather than at review time.
        hierarchy_statistics = {
            "hierarchy_num_voxels": fine_voxels_per_sample,
            "hierarchy_coarsened_voxel_fraction": level_fraction(voxel_level > 0),
            "hierarchy_refined_voxel_fraction": level_fraction(voxel_level < 0),
            "hierarchy_base_voxel_fraction": level_fraction(voxel_level == 0),
            "hierarchy_voxel_level_mean": _per_sample_mean(
                voxel_level.to(unit_per_sample.dtype),
                voxel_batch,
                b,
            ),
            "hierarchy_ceiling_fired": ceiling_fired,
            "hierarchy_pixel_ceiling_headroom": (
                fine_voxels_per_sample / ceiling_per_sample
            ),
            "hierarchy_refinement_expansion_ratio": (
                fine_voxels_per_sample / coarse_voxels_per_sample.clamp_min(1)
            ),
        }
        # Per-level occupancy, printed rather than summarised: P-2 needs to see
        # whether the top level is actually occupied, because an empty top level
        # means `L` is effectively one smaller than it is written as, and that
        # gets reported rather than quietly kept (20.232).
        report_levels = 6 if voxel_levels == 0 else voxel_levels
        if voxel_levels == 0:
            hierarchy_statistics["hierarchy_active_levels"] = unit_per_sample.new_full(
                (b,), float(active_octree_levels)
            )
        for level in range(min_level, report_levels):
            hierarchy_statistics[f"hierarchy_level_fraction_{level}"] = level_fraction(
                voxel_level == level
            )

    if subdividing:
        if not (return_stats and append_voxel_statistics):
            # The per-voxel edge leaves this function through the statistics
            # dict, and the appended statistics block is where the head is told
            # how big its own cell is.  Without both, Arm CV would run the
            # subdivision and then hand every consumer the coarse edge -- a
            # silently wrong arm rather than a failed one.
            raise ValueError(
                "covisibility_subdivision_factor > 1 requires return_stats and "
                "append_voxel_statistics"
            )
        coarse_voxels_per_sample = torch.bincount(
            unique_coords[:, 0].long(),
            minlength=b,
        )
        with torch.no_grad():
            (
                unique_coords,
                inverse_indices,
                counts,
                voxel_resolution_per_voxel,
                voxel_is_subdivided,
                subdivided_voxel_fraction,
                subdivision_ceiling_fired,
            ) = _subdivide_low_covisibility_voxels(
                all_points,
                batch_indices,
                unique_coords,
                inverse_indices,
                raw_view_support,
                voxel_resolution_per_sample,
                factor=covisibility_subdivision_factor,
                min_support=covisibility_min_support,
                batch_size=b,
                voxel_ceiling_per_sample=v * h * w,
            )
        num_raw_voxels = unique_coords.shape[0]
        # The partition moved, so every quantity that was indexed by it is
        # stale.  Recomputing is not an optimisation choice: `point_weights`,
        # `view_support` and `raw_view_support` feed selection, aggregation and
        # the reported co-visibility, and a count taken on the coarse cells
        # would describe a partition that no longer exists.
        (
            balanced_weights,
            view_support,
            raw_view_support,
        ) = read_support(inverse_indices, num_raw_voxels)
        if view_balanced:
            point_weights = balanced_weights
        # `ModelWrapper` logs every stats value as `value.detach().mean()`, so
        # each of these is a per-sample float tensor.  A bare int would crash the
        # logger at the first training step rather than at review time.
        fine_voxels_per_sample = torch.bincount(
            unique_coords[:, 0].long(),
            minlength=b,
        )
        coarse_float = coarse_voxels_per_sample.float()
        covisibility_statistics = {
            "covisibility_coarse_num_voxels": coarse_float,
            "covisibility_refined_num_voxels": fine_voxels_per_sample.float(),
            "covisibility_subdivided_voxel_fraction": subdivided_voxel_fraction.float(),
            "covisibility_voxel_expansion_ratio": (
                fine_voxels_per_sample.float() / coarse_float.clamp_min(1)
            ),
            "covisibility_ceiling_fired": subdivision_ceiling_fired.float(),
            "covisibility_pixel_ceiling_headroom": (
                fine_voxels_per_sample.float() / float(v * h * w)
            ),
        }

    selected_indices, raw_num_voxels, selected_num_voxels = _select_voxel_indices(
        unique_coords,
        counts,
        b,
        max_sparse_voxels_per_sample,
        selection_support=(view_support if view_balanced else None),
    )

    selection_is_identity = selected_indices.shape[0] == num_raw_voxels
    selected_voxel_resolution = None
    if selection_is_identity:
        selected_coords = unique_coords
        selected_counts = counts
        selected_inverse_indices = inverse_indices
        selected_points_mask = None
        if voxel_resolution_per_voxel is not None:
            selected_voxel_resolution = voxel_resolution_per_voxel
    else:
        selected_coords = unique_coords[selected_indices]
        selected_counts = counts[selected_indices]
        if voxel_resolution_per_voxel is not None:
            selected_voxel_resolution = voxel_resolution_per_voxel[selected_indices]
        raw_to_selected = torch.full(
            (num_raw_voxels,),
            -1,
            dtype=torch.long,
            device=device,
        )
        raw_to_selected[selected_indices] = torch.arange(
            selected_indices.shape[0],
            device=device,
        )
        selected_inverse_indices = raw_to_selected[inverse_indices]
        selected_points_mask = selected_inverse_indices >= 0
        selected_inverse_indices = selected_inverse_indices[selected_points_mask]

    num_voxels = selected_coords.shape[0]
    shared_voxel_weight_sums = None
    if point_weights is not None:
        _sw = point_weights if selected_points_mask is None else point_weights[selected_points_mask]
        shared_voxel_weight_sums = feats_flat.new_zeros(num_voxels, dtype=torch.float32)
        shared_voxel_weight_sums.index_add_(0, selected_inverse_indices, _sw.float())

    aggregated_feats = _aggregate_voxel_features(
        feats_flat,
        selected_inverse_indices,
        selected_points_mask,
        selected_counts,
        point_weights,
        voxel_weight_sums=shared_voxel_weight_sums,
    )

    aggregated_auxiliary = None
    if auxiliary_flat is not None and auxiliary_aggregation_mode == "mean":
        aggregated_auxiliary = _aggregate_voxel_features(
            auxiliary_flat,
            selected_inverse_indices,
            selected_points_mask,
            selected_counts,
            point_weights,
            voxel_weight_sums=shared_voxel_weight_sums,
        )

    mean_points = _aggregate_voxel_features(
        all_points,
        selected_inverse_indices,
        selected_points_mask,
        selected_counts,
        point_weights,
        voxel_weight_sums=shared_voxel_weight_sums,
    )
    aggregated_points = mean_points
    if radial_contraction and radial_origin is not None and selected_voxel_resolution is None:
        v_batch = selected_coords[:, 0].long()
        v_dist = torch.linalg.norm(mean_points - radial_origin[v_batch], dim=-1)
        v_ratio = (v_dist / radial_r_ref[v_batch].clamp_min(1e-6)).clamp_min(1.0)
        selected_voxel_resolution = voxel_resolution_per_sample[v_batch] * v_ratio
    representative_indices = None
    representative_primary_features = None
    representative_regression_omega_features = None
    representative_local_xyz = None
    representative_local_geometry_statistics = None
    representative_regression_inputs = None
    representative_validity = torch.ones(
        (num_voxels, surface_representatives),
        dtype=torch.bool,
        device=device,
    )
    if anchor_position_mode == "confidence_medoid":
        selected_points = (
            all_points
            if selected_points_mask is None
            else all_points[selected_points_mask]
        )
        medoid_confidence = (
            out.new_ones(all_points.shape[0])
            if confidence_weights is None
            else confidence_weights
        )
        if selected_points_mask is not None:
            medoid_confidence = medoid_confidence[selected_points_mask]
        selected_view_ids = None
        if representative_view_diverse or return_representative_regression_inputs:
            if view_ids is None:
                raise RuntimeError("representative selection has no source view IDs")
            selected_view_ids = (
                view_ids
                if selected_points_mask is None
                else view_ids[selected_points_mask]
            )
        selected_auxiliary = None
        if auxiliary_flat is not None:
            selected_auxiliary = (
                auxiliary_flat
                if selected_points_mask is None
                else auxiliary_flat[selected_points_mask]
            )
        # CV-b: the edge a voxel was actually built with, not the one its
        # sample was.  Under Arm CV these differ by `factor` on the subdivided
        # cells, and every consumer below -- diverse-representative spacing,
        # slot assignment, local-geometry pooling, within-voxel normalisation --
        # measures distances against it.  The four already accept a per-voxel
        # tensor; before CV nothing ever handed them one.
        selected_resolution = (
            selected_voxel_resolution
            if selected_voxel_resolution is not None
            else voxel_resolution_per_sample[selected_coords[:, 0].long()]
        )
        representative_indices, representative_validity = (
            _select_diverse_surface_indices(
                selected_points,
                selected_inverse_indices,
                mean_points,
                medoid_confidence,
                surface_representatives,
                selected_resolution,
                selected_auxiliary,
                representative_color_weight,
                min_view_confidence,
                view_ids=(selected_view_ids if representative_view_diverse else None),
                return_validity=True,
            )
        )
        representative_points = selected_points[representative_indices]
        aggregated_points = (
            representative_points[:, 0]
            if surface_representatives == 1
            else representative_points.flatten(1)
        )
        if (
            return_representative_conditioning
            or return_representative_regression_inputs
            or return_representative_local_geometry
        ):
            selected_primary_features = (
                feats_flat
                if selected_points_mask is None
                else feats_flat[selected_points_mask]
            )
            representative_mask = representative_validity.unsqueeze(-1)
            if (
                return_representative_conditioning
                or representative_feature_aggregation_mode == "point"
            ):
                selected_representative_features = selected_primary_features[
                    representative_indices
                ]
                representative_primary_features = torch.where(
                    representative_mask,
                    selected_representative_features,
                    torch.zeros_like(selected_representative_features),
                )
            representative_local_xyz = _normalized_within_voxel_xyz(
                representative_points,
                mean_points,
                selected_resolution,
                representative_validity,
            )
            # The hard slot assignment and the local geometry moments used to
            # live inside the regression-inputs branch, which made the seven
            # channels reachable only through a representative geometry head.
            # Arm S5-a-I (report section 20.80.2) feeds the same channels to the
            # slot conditioner with the head left at `shared_voxel`, so the
            # computation is hoisted to whichever caller asked for it.
            selected_point_weights = (
                None
                if point_weights is None
                else (
                    point_weights
                    if selected_points_mask is None
                    else point_weights[selected_points_mask]
                )
            )
            representative_groups = None
            if (
                (
                    return_representative_regression_inputs
                    and representative_feature_aggregation_mode == "local_pool"
                )
                or return_representative_local_geometry
            ):
                representative_groups = (
                    _assign_selected_points_to_representative_slots(
                        selected_points,
                        selected_inverse_indices,
                        representative_indices,
                        representative_validity,
                        selected_resolution,
                        selected_auxiliary,
                        representative_color_weight,
                    )
                )
            if return_representative_local_geometry:
                if representative_groups is None:
                    raise RuntimeError(
                        "Representative local geometry has no hard assignment"
                    )
                representative_local_geometry_statistics = (
                    _aggregate_representative_local_geometry(
                        selected_points,
                        selected_inverse_indices,
                        representative_indices,
                        representative_validity,
                        representative_groups,
                        selected_resolution,
                        selected_point_weights,
                    )
                )
            if return_representative_regression_inputs:
                if representative_feature_aggregation_mode == "point":
                    if representative_primary_features is None:
                        raise RuntimeError(
                            "Point representative features were not computed"
                        )
                    representative_regression_omega_features = (
                        representative_primary_features
                    )
                else:
                    if representative_omega_channels is None:
                        raise RuntimeError(
                            "Local representative pooling has no Omega channel count"
                        )
                    if representative_groups is None:
                        raise RuntimeError(
                            "Local representative pooling has no hard assignment"
                        )
                    pooled_omega = _aggregate_representative_feature_groups(
                        selected_primary_features[:, :representative_omega_channels],
                        representative_groups,
                        num_voxels=num_voxels,
                        num_slots=surface_representatives,
                        point_weights=selected_point_weights,
                    )
                    pooled_omega = torch.where(
                        representative_mask,
                        pooled_omega,
                        torch.zeros_like(pooled_omega),
                    )
                    if representative_omega_channels == selected_primary_features.shape[1]:
                        representative_regression_omega_features = pooled_omega
                    else:
                        if representative_primary_features is None:
                            selected_representative_tail = selected_primary_features[
                                :, representative_omega_channels:
                            ][representative_indices]
                            representative_tail = torch.where(
                                representative_mask,
                                selected_representative_tail,
                                torch.zeros_like(selected_representative_tail),
                            )
                        else:
                            representative_tail = representative_primary_features[
                                ..., representative_omega_channels:
                            ]
                        representative_regression_omega_features = torch.cat(
                            (pooled_omega, representative_tail),
                            dim=-1,
                        )

        if return_representative_regression_inputs:
            if (
                representative_regression_omega_features is None
                or representative_local_xyz is None
                or selected_view_ids is None
                or view_support is None
            ):
                raise RuntimeError(
                    "Representative regression input tensors were not computed"
                )

            representative_mask = representative_validity.unsqueeze(-1)
            representative_rgb = None
            if selected_auxiliary is not None:
                selected_representative_rgb = selected_auxiliary[
                    representative_indices
                ]
                representative_rgb = torch.where(
                    representative_mask,
                    selected_representative_rgb,
                    torch.zeros_like(selected_representative_rgb),
                )

            selected_representative_confidence = medoid_confidence[
                representative_indices
            ].unsqueeze(-1)
            representative_confidence = torch.where(
                representative_mask,
                selected_representative_confidence,
                torch.zeros_like(selected_representative_confidence),
            )

            # Indexed by `selected_points_mask` and `representative_indices`,
            # both of which are row numbers into `all_points`, so this flatten
            # has to be the same one -- including the rows the finiteness gate
            # removed from `all_points`.  This is the second of the two
            # per-point tensors that gate cannot reach at its own site.
            flattened_directions = rearrange(
                directions.squeeze(3).squeeze(3),
                POINT_FLATTEN_PATTERN,
            )
            if finite_point_mask is not None:
                flattened_directions = flattened_directions[finite_point_mask]
            flattened_directions = flattened_directions / torch.linalg.vector_norm(
                flattened_directions,
                dim=-1,
                keepdim=True,
            ).clamp_min(1.e-8)
            selected_directions = (
                flattened_directions
                if selected_points_mask is None
                else flattened_directions[selected_points_mask]
            )
            selected_representative_directions = selected_directions[
                representative_indices
            ]
            representative_directions = torch.where(
                representative_mask,
                selected_representative_directions,
                torch.zeros_like(selected_representative_directions),
            )

            all_source_indices = torch.arange(
                all_points.shape[0],
                dtype=torch.long,
                device=device,
            )
            selected_source_indices = (
                all_source_indices
                if selected_points_mask is None
                else all_source_indices[selected_points_mask]
            )
            representative_source_indices = selected_source_indices[
                representative_indices
            ]
            representative_source_view_ids = selected_view_ids[
                representative_indices
            ]
            invalid_source = torch.full_like(representative_source_indices, -1)
            representative_source_indices = torch.where(
                representative_validity,
                representative_source_indices,
                invalid_source,
            )
            representative_source_view_ids = torch.where(
                representative_validity,
                representative_source_view_ids,
                torch.full_like(representative_source_view_ids, -1),
            )

            selected_log_count = torch.log1p(selected_counts.to(dtype=out.dtype))
            selected_log_count = selected_log_count / torch.log1p(
                selected_log_count.new_tensor(v * h * w)
            )
            selected_view_fraction = (
                view_support[selected_indices].to(dtype=out.dtype) / max(v, 1)
            )

            voxel_view_keys = selected_inverse_indices.to(torch.int64) * v
            voxel_view_keys = voxel_view_keys + selected_view_ids
            num_voxel_view_pairs = num_voxels * v
            voxel_view_pixel_counts = torch.bincount(
                voxel_view_keys,
                minlength=num_voxel_view_pairs,
            ).to(dtype=out.dtype)
            voxel_view_confidence_mass = out.new_zeros(num_voxel_view_pairs)
            voxel_view_confidence_mass.scatter_add_(
                0,
                voxel_view_keys,
                medoid_confidence,
            )
            voxel_confidence_mass = out.new_zeros(num_voxels)
            voxel_confidence_mass.scatter_add_(
                0,
                selected_inverse_indices,
                medoid_confidence,
            )
            representative_voxel_ids = torch.arange(
                num_voxels,
                dtype=torch.long,
                device=device,
            )[:, None].expand(-1, surface_representatives)
            representative_voxel_view_keys = (
                representative_voxel_ids * v + representative_source_view_ids
            )
            safe_representative_keys = representative_voxel_view_keys.clamp_min(0)
            source_pixel_fraction = voxel_view_pixel_counts[
                safe_representative_keys
            ] / selected_counts.to(dtype=out.dtype)[:, None].clamp_min(1)
            source_confidence_fraction = voxel_view_confidence_mass[
                safe_representative_keys
            ] / voxel_confidence_mass[:, None].clamp_min(1.e-8)
            same_source = (
                representative_source_view_ids.unsqueeze(2)
                == representative_source_view_ids.unsqueeze(1)
            ) & representative_validity.unsqueeze(1)
            same_source_fraction = same_source.sum(2).to(dtype=out.dtype) / (
                representative_validity.sum(1, keepdim=True)
                .to(dtype=out.dtype)
                .clamp_min(1)
            )
            shared_support = torch.stack(
                (selected_log_count, selected_view_fraction),
                dim=-1,
            )[:, None].expand(-1, surface_representatives, -1)
            representative_support = torch.cat(
                (
                    shared_support,
                    source_pixel_fraction.unsqueeze(-1),
                    source_confidence_fraction.unsqueeze(-1),
                    same_source_fraction.unsqueeze(-1),
                ),
                dim=-1,
            )
            representative_support = torch.where(
                representative_mask,
                representative_support,
                torch.zeros_like(representative_support),
            )
            representative_regression_inputs = RepresentativeRegressionInputs(
                omega_features=representative_regression_omega_features,
                rgb=representative_rgb,
                local_xyz=representative_local_xyz,
                confidence=representative_confidence,
                source_view_directions=representative_directions,
                support=representative_support,
                validity=representative_validity,
                source_indices=representative_source_indices,
                source_view_ids=representative_source_view_ids,
                local_geometry_statistics=(
                    representative_local_geometry_statistics
                ),
            )

    if auxiliary_flat is not None and auxiliary_aggregation_mode == "anchor":
        if representative_indices is None:
            raise RuntimeError("anchor auxiliary aggregation has no anchor indices")
        selected_auxiliary = (
            auxiliary_flat
            if selected_points_mask is None
            else auxiliary_flat[selected_points_mask]
        )
        aggregated_auxiliary = selected_auxiliary[representative_indices[:, 0]]
    elif auxiliary_flat is not None and auxiliary_aggregation_mode == "surface":
        if representative_indices is None:
            raise RuntimeError("surface auxiliary aggregation has no representative indices")
        selected_auxiliary = (
            auxiliary_flat
            if selected_points_mask is None
            else auxiliary_flat[selected_points_mask]
        )
        aggregated_auxiliary = selected_auxiliary[representative_indices].flatten(1)
        if append_surface_auxiliary_to_features:
            aggregated_feats = torch.cat(
                (
                    aggregated_feats,
                    aggregated_auxiliary.to(aggregated_feats.dtype) - 0.5,
                ),
                dim=1,
            )

    if append_voxel_statistics:
        aggregated_squared_points = _aggregate_voxel_features(
            all_points.square(),
            selected_inverse_indices,
            selected_points_mask,
            selected_counts,
            point_weights,
        )
        _point_var = (aggregated_squared_points - mean_points.square()).clamp_min(0)
        _safe_pvar = torch.where(_point_var > 0, _point_var, torch.ones_like(_point_var))
        point_std = torch.where(_point_var > 0, (_safe_pvar + 1.e-12).sqrt(), torch.zeros_like(_point_var))
        selected_batch_ids = selected_coords[:, 0].long()
        # CV-b again, and here it is load-bearing twice over: the appended
        # statistics both *normalise* the within-voxel spread by the edge and
        # carry the edge itself as a channel, so under Arm CV this is the only
        # place the head can learn that two cells in one scene are different
        # sizes.  Feeding the per-sample edge here would tell it they are not.
        selected_resolution = (
            selected_voxel_resolution
            if selected_voxel_resolution is not None
            else voxel_resolution_per_sample[selected_batch_ids]
        )
        normalized_point_std = point_std / selected_resolution.unsqueeze(1)
        count_feature = torch.log1p(selected_counts.float()) / torch.log1p(
            selected_counts.new_tensor(v * h * w, dtype=torch.float32)
        )
        if view_support is None:
            raise RuntimeError("view support is required for voxel statistics")
        selected_view_support = view_support[selected_indices]
        view_support_feature = selected_view_support.float() / max(v, 1)
        bounded_confidence = (
            # Sized from the surviving rows, not from the pixel grid: the
            # finiteness gate above can make those two differ, and this tensor
            # is handed to `_aggregate_voxel_features` alongside
            # `selected_inverse_indices`, which counts surviving rows.  Its
            # sibling default at `support_confidence` already sizes itself this
            # way, off `inverse_indices.shape[0]`.
            out.new_ones(all_points.shape[0])
            if confidence_weights is None
            else confidence_weights
        )
        mean_confidence = _aggregate_voxel_features(
            bounded_confidence.unsqueeze(1),
            selected_inverse_indices,
            selected_points_mask,
            selected_counts,
            point_weights,
        ).squeeze(1)
        voxel_statistics = torch.cat(
            (
                normalized_point_std,
                count_feature.unsqueeze(1),
                view_support_feature.unsqueeze(1),
                mean_confidence.unsqueeze(1),
                selected_resolution.unsqueeze(1),
            ),
            dim=1,
        ).to(dtype=aggregated_feats.dtype)
        aggregated_feats = torch.cat((aggregated_feats, voxel_statistics), dim=1)

    # Use correct coordinate format: batch index + quantized coordinates
    me_coordinates = selected_coords.int()
    # The coordinate manager born here is inherited by every sparse tensor
    # downstream -- the trunk's levels, the skips and the Gaussian head all
    # reuse it -- so this one construction fixes the kernel-map strategy for the
    # whole graph.  `MEMORY_EFFICIENT` builds each convolution's kernel map with
    # a smaller working set instead of the default's speed-first layout.  Those
    # buffers come from MinkowskiEngine's own C++ side, outside PyTorch's
    # caching allocator, which is exactly what runs out at 32 context views: the
    # head's first convolution dies on `std::bad_alloc` while PyTorch still
    # holds cached blocks that MinkowskiEngine cannot see or reuse.
    #
    # Off by default.  Every sealed number was measured under `DEFAULT`, and the
    # two modes need not accumulate a convolution in the same order.
    minkowski_algorithm = (
        ME.MinkowskiAlgorithm.MEMORY_EFFICIENT if minkowski_memory_efficient else None
    )
    if torch.cuda.is_available() and torch.cuda.memory_reserved() > 44 * (1024 ** 3):
        # Release idle PyTorch cache so MinkowskiEngine C++ cudaMalloc never hits std::bad_alloc
        torch.cuda.empty_cache()
    sparse_tensor = ME.SparseTensor(
        features=aggregated_feats,
        coordinates=me_coordinates,
        tensor_stride=1,
        device=device,
        minkowski_algorithm=minkowski_algorithm,
    )
    if not torch.equal(sparse_tensor.C, me_coordinates):
        raise RuntimeError(
            "MinkowskiEngine reordered voxel coordinates; dense voxel outputs "
            "would no longer share the sparse tensor row order"
        )

    result = (sparse_tensor, aggregated_points, selected_counts)

    if return_stats:
        raw_num_voxels_float = raw_num_voxels.float()
        selected_num_voxels_float = selected_num_voxels.float()
        input_num_surface_pixels = raw_num_voxels_float.new_full(
            (b,),
            v * h * w,
        )
        input_num_reference_pixels = raw_num_voxels_float.new_full((b,), h * w)
        stats = {
            # These are per-sample tensors; ModelWrapper logs their batch means.
            "initial_raw_num_voxels": initial_raw_num_voxels.float(),
            # How much the finiteness gate above removed.  Both are emitted on
            # every step, including the overwhelmingly common one where they
            # are zero, because a key that came and went would change the
            # shape of the stats `all_reduce`.  Both are registered in
            # `_ENCODER_DDP_EXTREMA` as rank maxima: the pre-existing
            # `depth_nonfinite_fraction` is rank-0 only, read 0.0 across all
            # 104,708 rows of the LP960 run, and was blind to the rank that
            # actually died -- which is the whole reason nobody saw this
            # coming.
            "surface_nonfinite_point_count": nonfinite_points_per_sample,
            "surface_nonfinite_point_fraction": surface_nonfinite_point_fraction,
            "raw_num_voxels": raw_num_voxels_float,
            "selected_num_voxels": selected_num_voxels_float,
            "sparse_voxel_keep_ratio": (
                selected_num_voxels_float / raw_num_voxels_float.clamp_min(1)
            ),
            "input_num_surface_pixels": input_num_surface_pixels,
            "input_num_reference_pixels": input_num_reference_pixels,
            # The adaptive density controller uses one image plane as its
            # view-count-independent anchor budget. Cross-view merge quality is
            # reported separately against all V*H*W surface samples below.
            "natural_voxel_to_pixel_ratio": (
                raw_num_voxels_float / input_num_reference_pixels.clamp_min(1)
            ),
            "natural_merge_ratio": (
                1 - raw_num_voxels_float / input_num_surface_pixels.clamp_min(1)
            ),
            "mean_pixels_per_raw_voxel": (
                input_num_surface_pixels / raw_num_voxels_float.clamp_min(1)
            ),
            "surface_voxel_resolution": voxel_resolution_per_sample.float(),
            "surface_requantization_ceiling": requantization_ceiling.float(),
            "surface_requantization_steps": requantization_steps.float(),
            "surface_requantization_target_satisfied": (
                requantization_target_satisfied.float()
            ),
            "surface_requantization_saturated": (
                torch.zeros_like(requantization_target_satisfied)
                if target_voxel_to_pixel_ratio is None
                else (
                    (~requantization_target_satisfied)
                    & (
                        voxel_resolution_per_sample
                        >= requantization_ceiling
                        * (1 - 1.e-6)
                    )
                )
            ).float(),
            "surface_refinement_floor": refinement_floor.float(),
            "surface_refinement_steps": refinement_steps.float(),
            "surface_refinement_target_satisfied": (
                refinement_target_satisfied.float()
            ),
            "surface_refinement_saturated": (
                torch.zeros_like(refinement_target_satisfied)
                if minimum_voxel_to_pixel_ratio is None
                else (
                    (~refinement_target_satisfied)
                    & (
                        (
                            voxel_resolution_per_sample
                            <= refinement_floor * (1 + 1.e-6)
                        )
                        | (refinement_steps >= refine_max_rounds)
                    )
                )
            ).float(),
            "emergency_cap_hit": (
                selected_num_voxels < raw_num_voxels
            ).float(),
        }
        if covisibility_statistics is not None:
            # `surface_voxel_resolution` above is the *parent* edge under Arm CV
            # and stays that, because the density controller it reports on still
            # works on the coarse grid.  The edge a voxel was actually built with
            # is a different number and gets its own key rather than quietly
            # replacing one that other sections already cite.
            stats.update(covisibility_statistics)
            # The one entry here that is NOT per-sample.  It is the tensor the
            # Gaussian adapter has to receive -- one edge per selected voxel --
            # and the encoder pops it out before the rest of this dict is handed
            # to the logger.  It rides in `stats` rather than in the return tuple
            # because that tuple's length is already a function of six flags.
            stats["covisibility_selected_voxel_resolution"] = (
                selected_voxel_resolution
            )
            stats["covisibility_mean_selected_voxel_resolution"] = _per_sample_mean(
                selected_voxel_resolution.float(),
                selected_coords[:, 0].long(),
                b,
            )
            stats["covisibility_selected_subdivided_fraction"] = _per_sample_mean(
                voxel_is_subdivided[selected_indices].float(),
                selected_coords[:, 0].long(),
                b,
            )
        if radial_contraction and selected_voxel_resolution is not None and not hierarchical and not subdividing:
            stats['radial_selected_voxel_resolution'] = selected_voxel_resolution
            stats['radial_mean_selected_voxel_resolution'] = _per_sample_mean(
                selected_voxel_resolution.float(), selected_coords[:, 0].long(), b
            )
        if hierarchy_statistics is not None:
            # Same contract as Arm CV's block above and for the same reason:
            # `surface_voxel_resolution` keeps meaning the lattice unit the
            # density controller settled on, and the edge a voxel was actually
            # built with gets its own key rather than quietly replacing a number
            # other sections already cite.  A separate key from CV's, because the
            # two arms are mutually exclusive and a shared name would make the
            # encoder's CV guard pass on an arm that is not CV.
            stats.update(hierarchy_statistics)
            stats["hierarchy_selected_voxel_resolution"] = selected_voxel_resolution
            stats["hierarchy_mean_selected_voxel_resolution"] = _per_sample_mean(
                selected_voxel_resolution.float(),
                selected_coords[:, 0].long(),
                b,
            )
            stats["hierarchy_selected_level_mean"] = _per_sample_mean(
                voxel_level[selected_indices].float(),
                selected_coords[:, 0].long(),
                b,
            )
        selected_batch_ids = selected_coords[:, 0].long()
        valid_representatives_per_voxel = representative_validity.float().sum(
            dim=1
        )
        valid_representatives_per_sample = raw_num_voxels_float.new_zeros(b)
        valid_representatives_per_sample.scatter_add_(
            0,
            selected_batch_ids,
            valid_representatives_per_voxel,
        )
        representative_slots_per_sample = (
            selected_num_voxels_float * surface_representatives
        ).clamp_min(1)
        representative_unique_ratio = (
            valid_representatives_per_sample / representative_slots_per_sample
        )
        stats.update(
            {
                "surface_representative_unique_ratio": representative_unique_ratio,
                "surface_representative_duplicate_ratio": (
                    1 - representative_unique_ratio
                ),
            }
        )
        if view_support is not None:
            selected_view_support = view_support[selected_indices]
            selected_batch_ids = selected_coords[:, 0].long()
            support_float = selected_view_support.float()
            stats.update(
                {
                    "mean_views_per_selected_voxel": _per_sample_mean(
                        support_float,
                        selected_batch_ids,
                        b,
                    ),
                    "multi_view_selected_voxel_fraction": _per_sample_mean(
                        (selected_view_support >= 2).float(),
                        selected_batch_ids,
                        b,
                    ),
                    "three_plus_view_selected_voxel_fraction": _per_sample_mean(
                        (selected_view_support >= 3).float(),
                        selected_batch_ids,
                        b,
                    ),
                }
            )
        if raw_view_support is not None:
            # The same three readings with the confidence gate taken out, which
            # is the whole of ML-e-0d (report 20.109.3), ported here because
            # OV-1 (report 20.125.5) needs a per-record co-visibility covariate
            # and the gated one is a meter report 20.111.2 measured as biased.
            # They are emitted BESIDE the gated keys, never in place of them:
            # the gated support is what weights, selection and the appended
            # feature are built from, and none of that moves.  Nothing here is
            # read by the model.
            raw_selected_support = raw_view_support[selected_indices]
            raw_selected_batch_ids = selected_coords[:, 0].long()
            stats.update(
                {
                    "raw_mean_views_per_selected_voxel": _per_sample_mean(
                        raw_selected_support.float(),
                        raw_selected_batch_ids,
                        b,
                    ),
                    "raw_multi_view_selected_voxel_fraction": _per_sample_mean(
                        (raw_selected_support >= 2).float(),
                        raw_selected_batch_ids,
                        b,
                    ),
                    "raw_three_plus_view_selected_voxel_fraction": (
                        _per_sample_mean(
                            (raw_selected_support >= 3).float(),
                            raw_selected_batch_ids,
                            b,
                        )
                    ),
                }
            )
        result = (*result, stats)

    if return_auxiliary:
        result = (*result, aggregated_auxiliary)

    if return_representative_validity:
        result = (*result, representative_validity)

    if return_representative_conditioning:
        if (
            representative_primary_features is None
            or representative_local_xyz is None
        ):
            raise RuntimeError("Representative conditioning tensors were not computed")
        result = (
            *result,
            representative_primary_features,
            representative_local_xyz,
        )

    if return_representative_local_geometry:
        # A positional element rather than a field on the regression inputs,
        # because arm S5-a-I asks for these channels with no regression head at
        # all.  The regression path keeps its own copy inside
        # `RepresentativeRegressionInputs` so the head's signature is unchanged;
        # the tuple stays a pure function of the flags.
        if representative_local_geometry_statistics is None:
            raise RuntimeError("Representative local geometry was not computed")
        result = (*result, representative_local_geometry_statistics)

    if return_representative_regression_inputs:
        if representative_regression_inputs is None:
            raise RuntimeError("Representative regression inputs were not computed")
        result = (*result, representative_regression_inputs)

    if return_voxel_evidence:
        # Arm Z's instrument (report section 20.131).  Two per-voxel columns, in
        # the same row order as `selected_coords` -- i.e. the order the sparse
        # tensor and `representative_validity` already use -- so a caller can
        # push it through the same `_sparse_to_batched` call and get an
        # alignment guaranteed by construction rather than by argument.
        #
        # Column 0 is the voxel's MAXIMUM raw frontend confidence, which is the
        # quantity 20.131.3's rule thresholds.  It is read off
        # `confidence_weights`, not `point_weights`: the latter has already been
        # through view balancing, and thresholding a balanced weight would make
        # the rule depend on how many views happened to see the voxel, which is
        # the co-visibility axis and not the evidence axis.
        #
        # Column 1 is `raw_view_support` -- the co-visibility count with no
        # threshold in it, the same tensor section 20.114.4's fractions come
        # from -- which is what Z-4 needs to say whether the voxels a
        # confidence rule deletes are the single-view ones.
        #
        # Nothing here is read by the model, nothing here is differentiable,
        # and with the flag off not one line of it runs.
        if confidence_weights is None:
            raise ValueError(
                "return_voxel_evidence needs the frontend's confidence; this "
                "call was made with confidence=None, so column 0 would be a "
                "column of ones and the rule built on it would be vacuous"
            )
        if raw_view_support is None:
            raise RuntimeError("View support was not computed")
        raw_maximum_confidence = confidence_weights.new_zeros(num_raw_voxels)
        raw_maximum_confidence.scatter_reduce_(
            0,
            inverse_indices,
            confidence_weights,
            reduce="amax",
            include_self=True,
        )
        voxel_evidence = torch.stack(
            (
                raw_maximum_confidence[selected_indices],
                raw_view_support[selected_indices].to(confidence_weights.dtype),
            ),
            dim=1,
        )
        result = (*result, voxel_evidence)

    return result
