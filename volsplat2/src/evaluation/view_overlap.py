"""How much of one view's field of view another view also sees.

Report section 20.284.3 replaced gate B-3 with a geometric admission rule, and
this module is the geometry.  Nothing here renders, loads a checkpoint or reads
an image; the input is poses and intrinsics and the output is a fraction.

WHY NOT THE CO-VISIBILITY WE ALREADY HAVE.  ``scripts/covisibility_per_record.py``
measures the share of occupied voxels seen by two or more context views, which
is a better statistic in every way except the one that matters here: it needs a
forward pass of the frozen VGGT-Omega frontend.  That frontend is *ours*.  An
admission rule computed from it would keep the frames where our own geometry
predictor happens to work and drop the rest, and the benchmark it defines would
favour this method over baselines that carry a different frontend --- silently,
and in exactly the direction that would flatter us.  So the rule that decides
which frames a record contains is computed from the poses alone, which every
compared method receives identically.

WHY INFINITE DEPTH.  True co-visibility needs depth, and the DL3DV chunks carry
none: ``src/dataset/dataset_dl3dv.py`` exposes ``near``/``far`` as global
constants (0.1 and 1000), not per-scene bounds, and the chunks hold no points.
Poses alone do not determine scene scale, so any "reference depth" would be a
free parameter chosen by whoever runs this.  Instead the overlap is evaluated in
the limit of large depth, where it depends on rotation and intrinsics only and
on translation not at all.

That limit is a stated approximation with a known sign.  Ignoring parallax and
occlusion, it can only *overstate* how much of a target a context view actually
shows, so ``covered_fraction`` is an upper bound on true co-visibility.  A gate
built on it therefore rejects a record only when the cameras genuinely point
apart, and never rejects one merely because something moved in front of
something else.  What it cannot see is recorded beside it rather than left
implicit: the caller is expected to print translation alongside, which is what
``scripts/benchmark_diagnosis/overlap_floor.py`` does.

CONVENTIONS.  Extrinsics are camera-to-world 4x4, matching
``scripts/benchmark_diagnosis/copy_floor.py``.  Intrinsics are the normalised
3x3 the sample provider builds, so the image occupies [0, 1] x [0, 1] and a
projected ray is inside the frame exactly when both of its coordinates are.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import Tensor

#: Rays are sampled on this many points per side of the source image.  1024 rays
#: resolve a fraction to about a tenth of a percent, which is finer than any
#: threshold in 20.284.3 by two orders of magnitude, and the whole ladder still
#: costs seconds on a CPU.  Fixed here rather than exposed as a flag: a sample
#: count chosen per run is a fraction whose denominator changes per run.
GRID = 32


class OverlapError(ValueError):
    """The geometry cannot be read as specified."""


def ray_directions(intrinsics: Tensor, *, grid: int = GRID) -> Tensor:
    """Unit ray directions through a ``grid`` x ``grid`` lattice of pixels.

    The lattice is on pixel centres of a normalised image, so it neither
    duplicates the border nor omits it, and it is identical for every view.
    """

    if intrinsics.shape[-2:] != (3, 3):
        raise OverlapError(f"intrinsics must be 3x3, got {tuple(intrinsics.shape)}")
    if grid < 2:
        raise OverlapError(f"grid must be at least 2, got {grid}")
    centres = (torch.arange(grid, dtype=torch.float64) + 0.5) / grid
    v, u = torch.meshgrid(centres, centres, indexing="ij")
    matrix = intrinsics.detach().to(torch.float64)
    fx, fy = matrix[0, 0], matrix[1, 1]
    if fx.abs() < 1e-12 or fy.abs() < 1e-12:
        raise OverlapError("intrinsics have a zero focal length")
    x = (u.reshape(-1) - matrix[0, 2]) / fx
    y = (v.reshape(-1) - matrix[1, 2]) / fy
    directions = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    return directions / directions.norm(dim=-1, keepdim=True)


def _rotation(extrinsic: Tensor) -> Tensor:
    if extrinsic.shape[-2:] != (4, 4):
        raise OverlapError(f"extrinsics must be 4x4, got {tuple(extrinsic.shape)}")
    return extrinsic.detach().to(torch.float64)[:3, :3]


def rays_land_inside(
    directions: Tensor,
    source_extrinsic: Tensor,
    other_extrinsic: Tensor,
    other_intrinsics: Tensor,
) -> Tensor:
    """Which of ``directions`` fall inside the other view's frame, at infinity.

    Returns a boolean vector over rays.  A ray behind the other camera is
    outside, which is the case a projection written without the depth test would
    silently report as inside at the mirrored pixel.
    """

    world = directions @ _rotation(source_extrinsic).transpose(0, 1)
    local = world @ _rotation(other_extrinsic)
    matrix = other_intrinsics.detach().to(torch.float64)
    depth = local[..., 2]
    ahead = depth > 1e-9
    safe = torch.where(ahead, depth, torch.ones_like(depth))
    u = matrix[0, 0] * local[..., 0] / safe + matrix[0, 2]
    v = matrix[1, 1] * local[..., 1] / safe + matrix[1, 2]
    inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    return ahead & inside


def pair_overlap(
    source_extrinsic: Tensor,
    source_intrinsics: Tensor,
    other_extrinsic: Tensor,
    other_intrinsics: Tensor,
    *,
    grid: int = GRID,
) -> float:
    """Share of the source view's field of view the other view also covers.

    Directed, and deliberately so.  Cameras here do not all carry the same
    intrinsics, and a wide view can contain a narrow one while the narrow one
    covers a fraction of the wide.  The gate asks whether the *target* is
    covered, so the direction is part of the question.
    """

    directions = ray_directions(source_intrinsics, grid=grid)
    inside = rays_land_inside(
        directions, source_extrinsic, other_extrinsic, other_intrinsics
    )
    return float(inside.to(torch.float64).mean().item())


def covered_fraction(
    source_extrinsic: Tensor,
    source_intrinsics: Tensor,
    other_extrinsics: Sequence[Tensor] | Tensor,
    other_intrinsics: Sequence[Tensor] | Tensor,
    *,
    grid: int = GRID,
) -> float:
    """Share of the source's field of view seen by *at least one* other view.

    This is 20.284.3's ``visible_fraction``.  The union, not the sum and not the
    best single view: a target assembled from two contexts that each show half
    of it is answerable, and a rule that scored it by its best context would call
    it unanswerable.
    """

    extrinsics = list(other_extrinsics)
    intrinsics = list(other_intrinsics)
    if len(extrinsics) != len(intrinsics):
        raise OverlapError(
            f"{len(extrinsics)} extrinsics against {len(intrinsics)} intrinsics"
        )
    if not extrinsics:
        raise OverlapError("no other views to be covered by")
    directions = ray_directions(source_intrinsics, grid=grid)
    union = torch.zeros(directions.shape[0], dtype=torch.bool)
    for extrinsic, matrix in zip(extrinsics, intrinsics):
        union |= rays_land_inside(directions, source_extrinsic, extrinsic, matrix)
    return float(union.to(torch.float64).mean().item())


def pairwise_overlap(
    extrinsics: Sequence[Tensor] | Tensor,
    intrinsics: Sequence[Tensor] | Tensor,
    *,
    grid: int = GRID,
    device: torch.device | str | None = None,
) -> Tensor:
    """Every ordered pair at once: ``[i, j]`` is what view ``j`` covers of ``i``.

    Same quantity as ``pair_overlap`` and the same arithmetic, evaluated for all
    n^2 pairs in one batch instead of one call per pair.  ``island_views`` costs
    O(n^2) pair calls, which at 32 context views is 992 separate 1024-ray
    constructions, and C-3 runs it on every training draw.  The batched form is
    what makes the rule affordable inside the sampler.

    ``device`` moves the arithmetic; ``cuda`` is worth it from roughly eight
    views up.  The dtype stays float64 on either device, so the two agree to
    round-off and the tests assert it.  The diagonal is set to one --- a view
    covers itself --- and callers that ask about *other* views must exclude it.
    """

    extrinsics = list(extrinsics)
    intrinsics = list(intrinsics)
    if len(extrinsics) != len(intrinsics):
        raise OverlapError(
            f"{len(extrinsics)} extrinsics against {len(intrinsics)} intrinsics"
        )
    count = len(extrinsics)
    if count == 0:
        raise OverlapError("no views to compare")
    target = torch.device(device) if device is not None else extrinsics[0].device
    rotations = torch.stack([_rotation(matrix) for matrix in extrinsics]).to(target)
    matrices = torch.stack(
        [matrix.detach().to(torch.float64) for matrix in intrinsics]
    ).to(target)
    directions = torch.stack(
        [ray_directions(matrix, grid=grid) for matrix in intrinsics]
    ).to(target)

    # dirs are in each source's own camera frame; lift to world, then drop into
    # every other camera frame.  Indices: i source, j other, r ray.
    world = torch.einsum("iak,irk->ira", rotations, directions)
    local = torch.einsum("ira,jab->ijrb", world, rotations)
    depth = local[..., 2]
    ahead = depth > 1e-9
    safe = torch.where(ahead, depth, torch.ones_like(depth))
    u = matrices[None, :, 0, 0, None] * local[..., 0] / safe
    u = u + matrices[None, :, 0, 2, None]
    v = matrices[None, :, 1, 1, None] * local[..., 1] / safe
    v = v + matrices[None, :, 1, 2, None]
    inside = ahead & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    overlap = inside.to(torch.float64).mean(dim=-1)
    overlap.fill_diagonal_(1.0)
    return overlap


def best_neighbour_overlap(
    extrinsics: Sequence[Tensor] | Tensor,
    intrinsics: Sequence[Tensor] | Tensor,
    *,
    grid: int = GRID,
    device: torch.device | str | None = None,
) -> list[float]:
    """For each view, the largest share of it that any *other* view covers.

    A single view has no neighbour and the list is empty, which is what both
    probes already assume when they skip a draw of one.
    """

    count = len(list(extrinsics))
    if count < 2:
        return []
    overlap = pairwise_overlap(extrinsics, intrinsics, grid=grid, device=device)
    overlap = overlap.clone()
    overlap.fill_diagonal_(-1.0)
    return [float(value) for value in overlap.max(dim=1).values.cpu()]


def island_views(
    extrinsics: Sequence[Tensor] | Tensor,
    intrinsics: Sequence[Tensor] | Tensor,
    *,
    threshold: float,
    grid: int = GRID,
    device: torch.device | str | None = None,
) -> list[int]:
    """Indices of views that overlap no other view by more than ``threshold``.

    20.284.3's C-3 drops low-overlap *inputs* at training time.  A view is
    judged against the other inputs rather than against the targets: scoring an
    input by how well it covers what will be supervised would build the training
    set out of the answers, and a reviewer would be right to call that a leak.
    The failure this catches is the one that made ctx2 degenerate --- an input
    that shares nothing with the rest of the set contributes nothing to fuse.
    """

    if not 0.0 <= threshold <= 1.0:
        raise OverlapError(f"threshold must be a fraction, got {threshold}")
    extrinsics = list(extrinsics)
    intrinsics = list(intrinsics)
    if len(extrinsics) != len(intrinsics):
        raise OverlapError(
            f"{len(extrinsics)} extrinsics against {len(intrinsics)} intrinsics"
        )
    best = best_neighbour_overlap(
        extrinsics, intrinsics, grid=grid, device=device
    )
    return [index for index, value in enumerate(best) if value <= threshold]


def keep_after_dropping(
    extrinsics: Sequence[Tensor] | Tensor,
    intrinsics: Sequence[Tensor] | Tensor,
    *,
    threshold: float,
    minimum: int = 2,
    grid: int = GRID,
) -> list[int]:
    """The kept input indices, in order, honouring C-3's floor of ``minimum``.

    Dropping is refused outright rather than applied partially when it would
    take the set below ``minimum``.  A rule that dropped "as many as it could"
    would make the surviving count depend on the order the islands happened to
    be enumerated in, and two runs of the same recipe would train on different
    inputs.
    """

    total = len(list(extrinsics))
    if minimum < 1:
        raise OverlapError(f"minimum must be at least 1, got {minimum}")
    islands = set(island_views(extrinsics, intrinsics, threshold=threshold, grid=grid))
    if total - len(islands) < minimum:
        return list(range(total))
    return [index for index in range(total) if index not in islands]


def summarise(fractions: Iterable[float]) -> dict[str, float]:
    """Median, the low tail C-1 bounds, and the count they are shares of."""

    values = sorted(float(value) for value in fractions)
    if not values:
        raise OverlapError("nothing to summarise")
    middle = len(values) // 2
    median = (
        values[middle]
        if len(values) % 2
        else 0.5 * (values[middle - 1] + values[middle])
    )
    return {
        "n": float(len(values)),
        "median": median,
        "mean": sum(values) / len(values),
        "minimum": values[0],
        "below_0.25": sum(value < 0.25 for value in values) / len(values),
        "below_0.50": sum(value < 0.50 for value in values) / len(values),
    }
