import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from dacite import Config, from_dict
from jaxtyping import Float, Int64
from torch import Tensor

from ...evaluation.evaluation_index_generator import IndexEntry
from ...misc.step_tracker import StepTracker
from ..types import Stage
from .view_sampler import ViewSampler


@dataclass
class ViewSamplerEvaluationCfg:
    name: Literal["evaluation"]
    index_path: Path
    num_context_views: int
    enforce_strict_protocol: bool = False
    num_target_views: int | None = None


class ViewSamplerEvaluation(ViewSampler[ViewSamplerEvaluationCfg]):
    index: dict[str, IndexEntry | None]

    def __init__(
        self,
        cfg: ViewSamplerEvaluationCfg,
        stage: Stage,
        is_overfitting: bool,
        cameras_are_circular: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, is_overfitting, cameras_are_circular, step_tracker)

        dacite_config = Config(cast=[tuple])
        with cfg.index_path.open("r") as f:
            raw_index = json.load(f)
        if not isinstance(raw_index, dict):
            raise ValueError(
                f"Evaluation index {cfg.index_path} must contain a JSON object."
            )

        self.index = {}
        for scene, raw_entry in raw_index.items():
            if raw_entry is None:
                self.index[scene] = None
                continue
            try:
                entry = from_dict(IndexEntry, raw_entry, dacite_config)
            except Exception as error:
                raise ValueError(
                    f"Invalid evaluation entry for scene {scene!r}."
                ) from error
            self._validate_entry(scene, entry)
            self.index[scene] = entry

    def _validate_entry(self, scene: str, entry: IndexEntry) -> None:
        context = entry.context
        target = entry.target
        if len(context) != self.cfg.num_context_views:
            raise ValueError(
                f"Evaluation entry {scene!r} has {len(context)} context views; "
                f"expected exactly {self.cfg.num_context_views}."
            )
        if len(set(context)) != len(context):
            raise ValueError(
                f"Evaluation entry {scene!r} contains duplicate context views."
            )
        if self.cfg.num_target_views is not None and len(target) != self.cfg.num_target_views:
            raise ValueError(
                f"Evaluation entry {scene!r} has {len(target)} target views; "
                f"expected exactly {self.cfg.num_target_views}."
            )
        if any(index < 0 for index in (*context, *target)):
            raise ValueError(
                f"Evaluation entry {scene!r} contains a negative view index."
            )
        if self.cfg.enforce_strict_protocol:
            if len(set(target)) != len(target):
                raise ValueError(
                    f"Evaluation entry {scene!r} contains duplicate target views."
                )
            overlap = set(context).intersection(target)
            if overlap:
                raise ValueError(
                    f"Evaluation entry {scene!r} has overlapping context and target "
                    f"views: {sorted(overlap)}."
                )

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
        **kwargs,
    ) -> tuple[
        Int64[Tensor, " context_view"],  # indices for context views
        Int64[Tensor, " target_view"],  # indices for target views
    ]:
        entry = self.index.get(scene)
        if entry is None:
            raise ValueError(f"No indices available for scene {scene}.")
        num_views = extrinsics.shape[0]
        if intrinsics.shape[0] != num_views:
            raise ValueError(
                f"Scene {scene!r} has {num_views} extrinsics but "
                f"{intrinsics.shape[0]} intrinsics."
            )
        indices = (*entry.context, *entry.target)
        if indices and max(indices) >= num_views:
            raise ValueError(
                f"Evaluation entry {scene!r} contains view index {max(indices)}, "
                f"but the scene has only {num_views} views."
            )
        context_indices = torch.tensor(entry.context, dtype=torch.int64, device=device)
        target_indices = torch.tensor(entry.target, dtype=torch.int64, device=device)
        return context_indices, target_indices

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return self.cfg.num_target_views or 0
