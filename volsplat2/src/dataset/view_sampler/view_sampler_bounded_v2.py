"""Bounded view sampling with extrapolation and multiple context views."""

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from jaxtyping import Float, Int64
from torch import Tensor

from .view_sampler import ViewSampler


def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """

    device = xyz.device
    B, N, C = xyz.shape
    if npoint > N:
        raise ValueError(f"Cannot sample {npoint} unique points from {N} candidates.")

    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    selected = torch.zeros(B, N, dtype=torch.bool, device=device)

    batch_indices = torch.arange(B, dtype=torch.long).to(device)

    barycenter = torch.sum((xyz), 1)
    barycenter = barycenter / xyz.shape[1]
    barycenter = barycenter.view(B, 1, 3)

    dist = torch.sum((xyz - barycenter) ** 2, -1)
    farthest = torch.max(dist, 1)[1]

    for i in range(npoint):
        # print("The %d farthest pts %s " % (i, farthest))
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        selected[batch_indices, farthest] = True
        distance[selected] = -1
        farthest = torch.max(distance, -1)[1]

    return centroids


@dataclass
class ViewSamplerBoundedV2Cfg:
    name: Literal["boundedv2"]
    num_context_views: int | list[int]
    num_target_views: int
    min_distance_between_context_views: int
    max_distance_between_context_views: int
    max_distance_to_context_views: int
    context_gap_warm_up_steps: int
    target_gap_warm_up_steps: int
    initial_min_distance_between_context_views: int
    initial_max_distance_between_context_views: int
    initial_max_distance_to_context_views: int
    extra_views_sampling_strategy: Optional[Literal["random", "farthest_point", "equal"]] = "random"
    target_views_replace_sample: Optional[bool] = True
    scale_context_gap_by_view_count: bool = True
    ensure_target_capacity: bool = False
    train_num_context_targets: int = 0
    #: Floor for the novel-target count when it is allowed to follow the context
    #: count.  Zero keeps `num_target_views` novel targets at every context
    #: count, which is what every recipe sealed before this field existed does.
    #:
    #: Report 20.286.6 is why a positive value exists.  `ensure_target_capacity`
    #: widens the context span until it can also hold every disjoint novel
    #: target, so sixteen targets pin a two-view sample's span at seventeen
    #: frames no matter how the gap is configured, and two views seventeen
    #: frames apart share under a third of their field.  Letting the target
    #: count fall with the context count releases that floor.  It never rises
    #: above `num_target_views`, so this can only reduce supervision per step,
    #: never invent it.
    target_views_floor: int = 0
    extrapolation_prob: float = 0.0
    log_uniform_context_views: bool = False
    dynamic_target_views: bool = False
    stratified_target_sampling: bool = False
    max_frame_stride_per_view: int = 0


class ViewSamplerBoundedV2(ViewSampler[ViewSamplerBoundedV2Cfg]):
    @property
    def context_view_bounds(self) -> tuple[int, int]:
        value = self.cfg.num_context_views
        if type(value) is int:
            lower = upper = value
        elif isinstance(value, list):
            if len(value) != 2:
                raise ValueError(
                    "num_context_views must be an integer or [minimum, maximum]"
                )
            if any(type(item) is not int for item in value):
                raise ValueError("num_context_views bounds must be integers")
            lower, upper = value
        else:
            raise ValueError(
                "num_context_views must be an integer or [minimum, maximum]"
            )
        if lower < 2 or lower > upper:
            raise ValueError(
                "num_context_views must satisfy 2 <= minimum <= maximum, got "
                f"{value!r}"
            )
        return lower, upper

    def _effective_context_view_bounds(
        self,
        context_view_cap: int | None,
    ) -> tuple[int, int]:
        lower, configured_upper = self.context_view_bounds
        if context_view_cap is None:
            return lower, configured_upper
        if type(context_view_cap) is not int:
            raise ValueError("context_view_cap must be an integer")
        if not lower <= context_view_cap <= configured_upper:
            raise ValueError(
                "context_view_cap must be inside the configured context range "
                f"[{lower}, {configured_upper}], got {context_view_cap}"
            )
        return lower, context_view_cap

    @property
    def train_num_context_targets(self) -> int:
        value = self.cfg.train_num_context_targets
        if type(value) is not int:
            raise ValueError("train_num_context_targets must be an integer")
        minimum_context_views, _ = self.context_view_bounds
        maximum = min(minimum_context_views, self.cfg.num_target_views)
        if not 0 <= value <= maximum:
            raise ValueError(
                "train_num_context_targets must satisfy "
                f"0 <= value <= {maximum}, got {value}"
            )
        return value

    def _scaled_novel_targets(
        self,
        configured: int,
        total_num_views: int,
        max_context_views: int,
    ) -> int:
        """How many novel targets a draw of ``total_num_views`` contexts gets.

        Proportional to the context count and rounded up, then clamped into
        ``[target_views_floor, configured]``.  Proportional rather than constant
        because the quantity the span must hold is contexts plus targets, so a
        constant target count is what makes the span refuse to shrink at the low
        end of the context ladder; rounded up and floored so no draw is left
        with too little supervision to be worth a forward pass.
        """

        floor = self.cfg.target_views_floor
        if type(floor) is not int:
            raise ValueError("target_views_floor must be an integer")
        if floor < 0 or floor > self.cfg.num_target_views:
            raise ValueError(
                "target_views_floor must satisfy "
                f"0 <= value <= {self.cfg.num_target_views}, got {floor}"
            )
        if self.stage != "train":
            return configured
        if getattr(self.cfg, "dynamic_target_views", False):
            # Scale target view count cleanly with context count so every scene
            # gets full-trajectory supervision while keeping VRAM balanced.
            if total_num_views <= 4:
                dyn = 8
            elif total_num_views <= 16:
                dyn = 12
            elif total_num_views <= 32:
                dyn = 16
            elif total_num_views <= 64:
                dyn = 24
            else:
                dyn = 32
            dyn = min(configured, dyn)
            return max(floor, dyn) if floor > 0 else dyn
        if floor == 0:
            return configured
        scaled = -(-configured * total_num_views // max_context_views)
        return max(floor, min(configured, scaled))

    def _sample_context_view_count(
        self,
        lower: int,
        upper: int,
        schedule_step: int | None,
    ) -> int:
        if lower == upper:
            return lower
        if self.stage == "test":
            raise ValueError(
                "Variable num_context_views is training-only; use the evaluation "
                "view sampler with a fixed context protocol for testing"
            )
        if self.stage == "val":
            return upper

        effective_step = self.global_step if schedule_step is None else schedule_step
        if effective_step < 0:
            raise ValueError(
                f"schedule_step must be non-negative, got {effective_step}"
            )
        # Keep the context count identical across DDP ranks and independent of
        # worker prefetch/RNG history. The dataset passes an absolute cursor-derived
        # schedule step for production training.
        generator = torch.Generator().manual_seed(effective_step)
        if getattr(self.cfg, "log_uniform_context_views", False):
            import math
            u = torch.rand((), generator=generator).item()
            lo_l, hi_l = math.log2(lower), math.log2(upper)
            if upper > 64 and lower < 64:
                mid_l = math.log2(64.0)
                if u < 0.90:
                    t = u / 0.90
                    val = 2.0 ** (lo_l + t * (mid_l - lo_l))
                else:
                    t = (u - 0.90) / 0.10
                    val = 2.0 ** (mid_l + t * (hi_l - mid_l))
            else:
                val = 2.0 ** (lo_l + u * (hi_l - lo_l))
            return max(lower, min(upper, int(round(val))))
        return torch.randint(
            lower,
            upper + 1,
            size=(),
            generator=generator,
        ).item()

    def planned_context_views(
        self,
        schedule_step: int,
        context_view_cap: int | None = None,
    ) -> int:
        lower, upper = self._effective_context_view_bounds(context_view_cap)
        return self._sample_context_view_count(lower, upper, schedule_step)

    def schedule(
        self,
        initial: int,
        final: int,
        steps: int,
        global_step: int | None = None,
    ) -> int:
        fraction = (
            self.global_step if global_step is None else global_step
        ) / steps
        return min(initial + int((final - initial) * fraction), final)

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
        max_num_views: Optional[int] = None,
        context_view_cap: int | None = None,
        min_view_dist: int | None = None,
        max_view_dist: int | None = None,
        schedule_step: int | None = None,
        forced_context_views: int | None = None,
    ) -> tuple[
        Int64[Tensor, " context_view"],  # indices for context views
        Int64[Tensor, " target_view"],  # indices for target views
    ]:
        num_views, _, _ = extrinsics.shape
        if max_num_views is not None:
            num_views = min(num_views, max_num_views)

        min_context_views, max_context_views = (
            self._effective_context_view_bounds(context_view_cap)
        )
        configured_context_targets = self.train_num_context_targets
        num_context_targets = (
            configured_context_targets if self.stage == "train" else 0
        )
        num_novel_targets = self.cfg.num_target_views - num_context_targets

        # Variable-context training must reserve enough scene frames for all
        # disjoint novel targets before drawing the context count. This keeps a
        # short but otherwise valid scene from failing only because it drew a
        # context count that the scene cannot support.
        if forced_context_views is not None:
            total_num_views = int(forced_context_views)
            num_novel_targets = self._scaled_novel_targets(
                num_novel_targets, total_num_views, max_context_views
            )
            if num_views < total_num_views + num_novel_targets:
                raise ValueError(
                    f"Scene {scene!r} has only {num_views} views, cannot provide "
                    f"{total_num_views} forced context views + {num_novel_targets} novel targets."
                )
        else:
            context_view_upper = max_context_views
            if self.stage == "train" and min_context_views != max_context_views:
                context_view_upper = min(
                    max_context_views,
                    num_views - num_novel_targets,
                )
                if context_view_upper < min_context_views:
                    raise ValueError(
                        f"Scene {scene!r} cannot provide the minimum "
                        f"{min_context_views} context views while reserving "
                        f"{num_novel_targets} disjoint novel target views."
                    )

            total_num_views = self._sample_context_view_count(
                min_context_views,
                context_view_upper,
                schedule_step,
            )
            # Only now is the context count known, so only now can the target count
            # follow it.  The reservation above deliberately kept the unscaled count:
            # scaling it there would let a short scene admit more context views than
            # the unscaled recipe does, which is a change to which scenes are usable
            # rather than to how they are sampled.
            num_novel_targets = self._scaled_novel_targets(
                num_novel_targets, total_num_views, max_context_views
            )

        # Compute the context view spacing based on the current global step.
        if self.stage == "test":
            # When testing, always use the full gap.
            max_context_gap = self.cfg.max_distance_between_context_views
            min_context_gap = self.cfg.max_distance_between_context_views
        elif self.cfg.context_gap_warm_up_steps > 0:   # Dynamic context gap control
            max_context_gap = self.schedule(
                self.cfg.initial_max_distance_between_context_views,
                self.cfg.max_distance_between_context_views,
                self.cfg.context_gap_warm_up_steps,
                schedule_step,
            )
            min_context_gap = self.schedule(
                self.cfg.initial_min_distance_between_context_views,
                self.cfg.min_distance_between_context_views,
                self.cfg.context_gap_warm_up_steps,
                schedule_step,
            )
        else:
            max_context_gap = self.cfg.max_distance_between_context_views
            min_context_gap = self.cfg.min_distance_between_context_views

        if min_view_dist is not None and max_view_dist is not None:
            # for mixed dataset training, with different sampling distance
            min_context_gap = min_view_dist
            max_context_gap = max_view_dist

        max_stride_pv = int(getattr(self.cfg, "max_frame_stride_per_view", 0))
        if self.stage == "train" and max_stride_pv > 0:
            stride_cap = max(total_num_views - 1, 1) * max_stride_pv
            max_context_gap = min(max_context_gap, stride_cap)
            min_context_gap = min(min_context_gap, max_context_gap)
        elif (
            min_context_views != max_context_views
            and self.cfg.scale_context_gap_by_view_count
        ):
            # smaller context gap accordingly
            scale_factor = max(max_context_views // total_num_views, 1)
            max_context_gap = max_context_gap // scale_factor
            min_context_gap = min_context_gap // scale_factor

        # Compute the margin from context window to target window based on the current global step
        if self.stage != "test" and self.cfg.target_gap_warm_up_steps > 0:
            max_target_gap = self.schedule(   # Target view gap calculation
                self.cfg.initial_max_distance_to_context_views,
                self.cfg.max_distance_to_context_views,
                self.cfg.target_gap_warm_up_steps,
                schedule_step,
            )
        else:
            max_target_gap = self.cfg.max_distance_to_context_views

        # A context interval needs one distinct frame for every requested view.
        min_context_gap = max(min_context_gap, total_num_views - 1)
        if self.stage != "test" and self.cfg.ensure_target_capacity:
            # When stratified_target_sampling is enabled, ensure the interior
            # context span itself can hold the novel targets so low-view clips
            # never get forced to pick far-out unseen frames.
            margin_credit = 0 if getattr(self.cfg, "stratified_target_sampling", False) else (2 * max_target_gap)
            required_for_targets = (
                total_num_views
                + num_novel_targets
                - 1
                - margin_credit
            )
            min_context_gap = max(min_context_gap, required_for_targets)
            max_context_gap = max(max_context_gap, required_for_targets)
        if not self.cameras_are_circular:
            physical_span = num_views - 1
            max_context_gap = min(physical_span, max_context_gap)
            if (
                self.stage != "test"
                and self.cfg.ensure_target_capacity
                and max_context_gap == physical_span < min_context_gap
                and num_views >= total_num_views + num_novel_targets
            ):
                # The configured gap may exceed a short scene even though the
                # full scene contains a complete disjoint context/target sample.
                min_context_gap = physical_span
        if max_context_gap < min_context_gap:
            raise ValueError(
                f"Scene {scene!r} cannot provide {total_num_views} unique context "
                f"views with a maximum context gap of {max_context_gap}."
            )
        context_gap = torch.randint(
            min_context_gap,
            max_context_gap + 1,
            size=tuple(),
            device=device,
        ).item()

        # Pick the left and right context indices.
        index_context_left = torch.randint(   # Randomly select left boundary viewpoint
            low=0,
            high=num_views if self.cameras_are_circular else num_views - context_gap,
            size=tuple(),
            device=device,
        ).item()
        if self.stage == "test":
            index_context_left = index_context_left * 0
        # Keep indices unwrapped until every context and target candidate has been
        # selected. This preserves the interval semantics for circular cameras.
        index_context_right = index_context_left + context_gap

        # Pick all context views before constructing the target candidate set.
        num_extra_views = total_num_views - 2
        if num_extra_views > 0:
            interior = torch.arange(
                index_context_left + 1,
                index_context_right,
                device=device,
                dtype=torch.int64,
            )
            if interior.numel() < num_extra_views:
                raise ValueError(
                    f"Scene {scene!r} has only {interior.numel()} interior context "
                    f"candidates, but {num_extra_views} are required."
                )

            strategy = self.cfg.extra_views_sampling_strategy
            if strategy == "random":
                selection = torch.randperm(interior.numel(), device=device)[
                    :num_extra_views
                ]
                extra_views = interior[selection]
            elif strategy == "farthest_point":
                physical_interior = (
                    interior.remainder(num_views)
                    if self.cameras_are_circular
                    else interior
                )
                candidate_positions = extrinsics[
                    physical_interior.to(extrinsics.device), :3, -1
                ].unsqueeze(0)
                selection = farthest_point_sample(
                    candidate_positions, num_extra_views
                ).squeeze(0)
                extra_views = interior[selection.to(device)]
            elif strategy == "equal":
                offsets = torch.div(
                    torch.arange(1, total_num_views - 1, device=device)
                    * context_gap,
                    total_num_views - 1,
                    rounding_mode="floor",
                )
                extra_views = index_context_left + offsets
            else:
                raise ValueError(
                    f"Unsupported extra view sampling strategy: {strategy!r}."
                )
            extra_views = extra_views.sort().values
        else:
            extra_views = torch.empty(0, dtype=torch.int64, device=device)

        index_context_unwrapped = torch.cat(
            (
                torch.tensor([index_context_left], dtype=torch.int64, device=device),
                extra_views,
                torch.tensor([index_context_right], dtype=torch.int64, device=device),
            )
        )
        index_context = (
            index_context_unwrapped.remainder(num_views)
            if self.cameras_are_circular
            else index_context_unwrapped
        )
        if index_context.unique().numel() != total_num_views:
            raise ValueError(
                f"Scene {scene!r} cannot provide {total_num_views} unique context "
                "views within the selected circular interval."
            )

        # Target viewpoint boundary calculation
        eff_target_gap = max_target_gap
        if self.stage == "train" and getattr(self.cfg, "stratified_target_sampling", False) and max_target_gap > 0:
            # Keep extrapolation physically realistic (<= 20% of context span)
            eff_target_gap = min(max_target_gap, max(4, int(round(0.20 * context_gap))))
        index_target_left = index_context_left - eff_target_gap
        index_target_right = index_context_right + eff_target_gap

        if not self.cameras_are_circular:
            index_target_left = max(0, index_target_left)
            index_target_right = min(num_views - 1, index_target_right)

        # Pick the target view indices.
        if self.stage == "test":
            # When testing, pick all.
            index_target = torch.arange(
                index_target_left,
                index_target_right + 1,
                device=device,
            )
            if self.cameras_are_circular:
                index_target %= num_views
        else:
            # Novel targets stay unique and disjoint from every context view.
            # Training can explicitly append a small, fixed number of context
            # targets so the global 3D representation learns self-consistency.
            index_target_candidates = torch.arange(
                index_target_left,
                index_target_right + 1,
                device=device,
                dtype=torch.int64,
            )
            if self.cameras_are_circular:
                index_target_candidates = index_target_candidates.remainder(num_views)
                index_target_candidates = index_target_candidates.unique()

            is_context = torch.isin(index_target_candidates, index_context)
            index_target_candidates = index_target_candidates[~is_context]
            num_candidates = index_target_candidates.numel()
            if num_candidates < num_novel_targets:
                raise ValueError(
                    f"Scene {scene!r} has only {num_candidates} legal target views "
                    f"after excluding all {total_num_views} context views, but "
                    f"{num_novel_targets} novel targets are required."
                )
            def _pick_candidates(cands: Tensor, k: int) -> Tensor:
                n = int(cands.numel())
                if k <= 0:
                    return cands[:0]
                if k >= n:
                    return cands
                if self.stage == "train" and getattr(self.cfg, "stratified_target_sampling", False):
                    # Evenly stratify across the full sorted trajectory span so
                    # every segment of the scene receives target supervision.
                    edges = torch.linspace(0, n, steps=k + 1, device=device).long()
                    picks = []
                    for i in range(k):
                        lo = int(edges[i].item())
                        hi = max(lo + 1, int(edges[i + 1].item()))
                        hi = min(hi, n)
                        idx = lo if hi - lo <= 1 else int(torch.randint(lo, hi, size=(), device=device).item())
                        picks.append(idx)
                    return cands[torch.tensor(picks, dtype=torch.int64, device=device)]
                return cands[torch.randperm(n, device=device)[:k]]

            extrap_prob = float(getattr(self.cfg, 'extrapolation_prob', 0.0))
            if self.stage == 'train' and extrap_prob > 0.0 and not self.cameras_are_circular and max_target_gap > 0:
                extrap_mask = (index_target_candidates < index_context_left) | (index_target_candidates > index_context_right)
                extrap_candidates = index_target_candidates[extrap_mask]
                interp_candidates = index_target_candidates[~extrap_mask]
                want_extrap = min(int(extrap_candidates.numel()), int((torch.rand(num_novel_targets, device=device) < extrap_prob).sum().item())) if extrap_candidates.numel() > 0 else 0
                want_interp = min(int(interp_candidates.numel()), num_novel_targets - want_extrap)
                rem = num_novel_targets - want_extrap - want_interp
                if rem > 0 and extrap_candidates.numel() > want_extrap:
                    add = min(rem, int(extrap_candidates.numel()) - want_extrap)
                    want_extrap += add
                    rem -= add
                parts = []
                if want_extrap > 0:
                    parts.append(_pick_candidates(extrap_candidates, want_extrap))
                if want_interp > 0:
                    parts.append(_pick_candidates(interp_candidates, want_interp))
                index_target = torch.cat(parts) if parts else _pick_candidates(index_target_candidates, num_novel_targets)
            else:
                index_target = _pick_candidates(index_target_candidates, num_novel_targets)

            if num_context_targets:
                effective_step = (
                    self.global_step if schedule_step is None else schedule_step
                )
                evenly_spaced = torch.div(
                    torch.arange(num_context_targets, device=device)
                    * total_num_views,
                    num_context_targets,
                    rounding_mode="floor",
                )
                context_target_positions = (
                    evenly_spaced + effective_step
                ).remainder(total_num_views)
                index_target = torch.cat(
                    (index_target, index_context[context_target_positions])
                )

        return index_context, index_target

    @property
    def num_context_views(self) -> int | list[int]:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return self.cfg.num_target_views
