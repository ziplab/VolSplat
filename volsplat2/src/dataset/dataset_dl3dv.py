import json
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from hashlib import blake2b
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset

from ..evaluation.view_overlap import island_views
from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .dl3dv_geometry import (
    DL3DVSceneGeometry,
    UNDISTORTED_PINHOLE_GEOMETRY,
    decode_dl3dv_images,
    load_dl3dv_geometry_sidecar,
    validate_scene_intrinsics,
)
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_geometry import crop_adjusted_intrinsics
from .shims.crop_shim import apply_crop_shim_to_views
from .types import Stage
from .view_sampler import ViewSampler



@dataclass(frozen=True)
class ResolutionContextScheduleStageCfg:
    start_step: int
    image_shape: list[int]
    max_context_views: int


@dataclass
class DatasetDL3DVCfg(DatasetCfgCommon):
    name: Literal["dl3dv"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_len: int
    test_chunk_interval: int
    train_times_per_scene: int
    test_times_per_scene: int
    ori_image_shape: list[int]
    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = True
    no_mix_test_set: bool = True
    load_depth: bool = False
    min_views: int = 0
    max_views: int = 0
    highres: bool = False
    sort_target_index: Optional[bool] = False
    overfit_max_views: Optional[int] = None
    sort_context_index: Optional[bool] = False
    use_index_to_load_chunk: Optional[bool] = False
    error_data_path: Optional[str] = None
    skip_error_data: bool = True
    test_stage_roots: Optional[list[Path]] = None
    target_image_shape: Optional[list[int]] = None
    resolution_context_schedule: Optional[
        list[ResolutionContextScheduleStageCfg]
    ] = None
    distortion_metadata_path: Optional[Path] = None
    require_undistorted_pinhole: bool = False
    distortion_intrinsics_tolerance: float = 1e-5
    #: Report 20.284.3's C-3.  A context view sharing no more than this fraction
    #: of its field of view with any other context view is an "island": nothing
    #: in the set can be fused with it, which is the mechanism 20.284.4 measured
    #: behind matched-v1's ctx2 collapse.  Zero disables the rule entirely and
    #: is the default, so every recipe sealed before this field existed keeps
    #: drawing exactly the samples it drew (17.8.8) and an arm that wants the
    #: rule has to say so in its own yaml.
    min_context_overlap: float = 0.0

    #: How many extra draws C-3 may ask the sampler for before it gives up on a
    #: scene.  Zero reproduces the original behaviour exactly: one draw, and a
    #: marked draw is discarded, which sends the cursor to its bounded bad-scene
    #: fallback.  Report 20.286.5 is why that is not enough on its own --- at two
    #: context views the rule marks 88% of draws at the operating threshold, and
    #: a rule that discards 88% of draws exhausts a 64-slot fallback often
    #: enough to abort training.  Re-drawing keeps the scene and asks for another
    #: pair of views inside it, which is the intervention the rule is supposed to
    #: be.
    min_context_overlap_redraws: int = 0


class DatasetDL3DV(IterableDataset):
    cfg: DatasetDL3DVCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 1000.0
    training_cursor_max_candidates: int = 64

    @staticmethod
    def normalize_scene_key(scene: str) -> str:
        scene = scene.split("/")[-1]
        return scene if scene.startswith("dl3dv_") else f"dl3dv_{scene}"

    def __init__(
        self,
        cfg: DatasetDL3DVCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.distributed_rank = 0
        self.distributed_world_size = 1
        self._training_cursor_enabled = False
        self._training_seed = 0
        self._training_batch_size = 1
        self._training_accumulate_grad_batches = 1
        self._training_slots_cache: dict[
            int, list[tuple[Path, str]]
        ] = {}
        self._training_chunk_cache_path: Path | None = None
        self._training_chunk_cache: dict[str, dict] = {}
        self.to_tensor = tf.ToTensor()
        self._validate_resolution_context_schedule()
        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        # Collect chunks.
        self.chunks = []
        for root in self.stage_directories(self.data_stage):
            if not root.is_dir():
                raise FileNotFoundError(
                    f"DL3DV {self.data_stage} directory does not exist: {root}"
                )
            if self.cfg.use_index_to_load_chunk:
                with open(root / "index.json", "r") as f:
                    json_dict = json.load(f)
                root_chunks = sorted({root / value for value in json_dict.values()})
            else:
                root_chunks = sorted(
                    [path for path in root.iterdir() if path.suffix == ".torch"]
                )

            self.chunks.extend(root_chunks)
        if self.cfg.overfit_to_scene is not None:
            chunk_path = self.index[self.cfg.overfit_to_scene]
            self.chunks = [chunk_path] * len(self.chunks)
        if self.stage == "test":
            # fast testing
            if cfg.test_chunk_interval < 1:
                raise ValueError("test_chunk_interval must be at least 1")
            self.chunks = self.chunks[:: cfg.test_chunk_interval]

        self.error_map: set[str] = set()
        if self.cfg.error_data_path is not None and self.cfg.skip_error_data:
            if os.path.exists(self.cfg.error_data_path):
                with open(self.cfg.error_data_path) as handle:
                    error_scene_paths = handle.readlines()
                self.error_map = {
                    self.normalize_scene_key(path.strip())
                    for path in error_scene_paths
                    if path.strip()
                }

        self._scene_geometry: dict[str, DL3DVSceneGeometry] = {}
        if self.cfg.distortion_intrinsics_tolerance < 0:
            raise ValueError("distortion_intrinsics_tolerance must be non-negative")
        if self.cfg.distortion_metadata_path is not None:
            self._scene_geometry = load_dl3dv_geometry_sidecar(
                Path(self.cfg.distortion_metadata_path),
                expected_image_shape=tuple(self.cfg.ori_image_shape),
            )
        if self.cfg.require_undistorted_pinhole:
            if not self._scene_geometry:
                raise ValueError(
                    "require_undistorted_pinhole needs a non-empty "
                    "distortion_metadata_path"
                )
            required_scenes = (
                {self.normalize_scene_key(self.cfg.overfit_to_scene)}
                if self.cfg.overfit_to_scene is not None
                else set(self.index) - self.error_map
            )
            missing_scenes = sorted(required_scenes - set(self._scene_geometry))
            if missing_scenes:
                preview = ", ".join(missing_scenes[:3])
                raise ValueError(
                    f"DL3DV geometry sidecar is missing {len(missing_scenes)} "
                    f"configured scenes; first missing: {preview}"
                )

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def set_distributed_shard(self, rank: int, world_size: int) -> None:
        if rank < 0 or world_size < 1 or rank >= world_size:
            raise ValueError(
                f"Invalid dataset shard rank/world_size: {rank}/{world_size}"
            )
        self.distributed_rank = rank
        self.distributed_world_size = world_size
        if hasattr(self, "_training_slots_cache"):
            self._training_slots_cache.clear()
        self.__dict__.pop("_training_scenes_by_chunk", None)

    def set_training_cursor_protocol(
        self,
        seed: int | None,
        batch_size: int,
        accumulate_grad_batches: int,
    ) -> None:
        if self.stage != "train":
            raise RuntimeError("training cursor protocol is only valid for train data")
        if batch_size < 1 or accumulate_grad_batches < 1:
            raise ValueError(
                "batch_size and accumulate_grad_batches must both be positive"
            )
        self._training_cursor_enabled = True
        self._training_seed = 0 if seed is None else int(seed)
        self._training_batch_size = batch_size
        self._training_accumulate_grad_batches = accumulate_grad_batches
        self._training_slots_cache.clear()

    def set_dynamic_view_budget_batching(
        self,
        enabled: bool,
        max_ctx_b4: int = 8,
        max_ctx_b3: int = 16,
        max_ctx_b2: int = 28,
    ) -> None:
        self._dynamic_view_budget_batching = bool(enabled)
        self._dynamic_batch_max_ctx_b4 = int(max_ctx_b4)
        self._dynamic_batch_max_ctx_b3 = int(max_ctx_b3)
        self._dynamic_batch_max_ctx_b2 = int(max_ctx_b2)

    def _dynamic_batch_size_for_ctx(self, ctx: int) -> int:
        if ctx <= getattr(self, "_dynamic_batch_max_ctx_b4", 8):
            return 4
        if ctx <= getattr(self, "_dynamic_batch_max_ctx_b3", 16):
            return 3
        if ctx <= getattr(self, "_dynamic_batch_max_ctx_b2", 28):
            return 2
        return 1

    def __iter__(self):
        if self.stage == "train" and getattr(
            self, "_training_cursor_enabled", False
        ):
            if getattr(self, "_dynamic_view_budget_batching", False):
                yield from self._iter_training_cursors_dynamic_batch()
            else:
                yield from self._iter_training_cursors()
            return
        if not self.local_chunks():
            return
        while True:
            yield from self._iter_once()
            if self.stage != "train":
                return

    def local_chunks(self) -> list[Path]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        rank_chunks = self.chunks[
            self.distributed_rank :: self.distributed_world_size
        ]
        return list(rank_chunks[worker_id::num_workers])

    @staticmethod
    def _stable_seed(*parts: object) -> int:
        digest = blake2b(digest_size=8, person=b"dl3dv-v1")
        for part in parts:
            digest.update(str(part).encode("utf-8"))
            digest.update(b"\0")
        return int.from_bytes(digest.digest(), "little", signed=False)

    @contextmanager
    def _sample_rng(self, cursor: int, fallback_attempt: int = 0):
        """Isolate all stochastic sample decisions from worker RNG history."""
        seed = self._stable_seed(
            self._training_seed,
            self.distributed_rank,
            cursor,
            fallback_attempt,
        )
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)

    def _rank_chunks(self) -> list[Path]:
        return list(
            self.chunks[
                self.distributed_rank :: self.distributed_world_size
            ]
        )

    @cached_property
    def _training_scenes_by_chunk(self) -> dict[Path, list[str]]:
        rank_chunks = set(self._rank_chunks())
        scenes: dict[Path, list[str]] = {path: [] for path in rank_chunks}
        overfit_scene = (
            None
            if self.cfg.overfit_to_scene is None
            else self.normalize_scene_key(self.cfg.overfit_to_scene)
        )
        for scene, chunk_path in self.index.items():
            if chunk_path not in rank_chunks:
                continue
            scene = self.normalize_scene_key(scene)
            if self.cfg.skip_error_data and scene in self.error_map:
                continue
            if overfit_scene is None or scene == overfit_scene:
                scenes[chunk_path].append(scene)
        for chunk_path in scenes:
            scenes[chunk_path].sort()
            if overfit_scene is not None and scenes[chunk_path]:
                repeat_count = max(
                    1, self.scene_count_by_chunk.get(chunk_path, 1)
                )
                scenes[chunk_path] = [overfit_scene] * repeat_count
        return scenes

    def _training_slots(self, epoch: int) -> list[tuple[Path, str]]:
        cached = self._training_slots_cache.get(epoch)
        if cached is not None:
            return cached

        chunks = self._rank_chunks()
        if not chunks:
            return []
        chunk_generator = torch.Generator().manual_seed(
            self._stable_seed(
                self._training_seed,
                self.distributed_rank,
                "chunks",
                epoch,
            )
        )
        chunk_order = torch.randperm(
            len(chunks), generator=chunk_generator
        ).tolist()
        slots: list[tuple[Path, str]] = []
        for occurrence, chunk_index in enumerate(chunk_order):
            chunk_path = chunks[chunk_index]
            scenes = self._training_scenes_by_chunk.get(chunk_path, [])
            if not scenes:
                continue
            scene_generator = torch.Generator().manual_seed(
                self._stable_seed(
                    self._training_seed,
                    self.distributed_rank,
                    "scenes",
                    epoch,
                    chunk_path,
                    occurrence,
                )
            )
            scene_order = torch.randperm(
                len(scenes), generator=scene_generator
            ).tolist()
            for scene_index in scene_order:
                slots.extend(
                    [(chunk_path, scenes[scene_index])]
                    * int(self.cfg.train_times_per_scene)
                )

        # Workers only need the current and adjacent epochs. Bounding the cache
        # avoids growth during long, persistent-worker runs.
        first_epoch = self._training_slots_cache.get(0)
        self._training_slots_cache = {epoch: slots}
        if epoch != 0 and first_epoch is not None:
            self._training_slots_cache[0] = first_epoch
        return slots

    def _training_slot(self, cursor: int) -> tuple[Path, str]:
        first_epoch = self._training_slots(0)
        if not first_epoch:
            raise RuntimeError(
                f"DL3DV rank {self.distributed_rank} has no indexed training scenes"
            )
        epoch, offset = divmod(cursor, len(first_epoch))
        slots = first_epoch if epoch == 0 else self._training_slots(epoch)
        if len(slots) != len(first_epoch):
            raise RuntimeError("DL3DV deterministic epoch size changed")
        return slots[offset]

    def _load_training_example(self, chunk_path: Path, scene: str) -> dict:
        if self._training_chunk_cache_path != chunk_path:
            try:
                chunk = torch.load(chunk_path)
            except (KeyError, EOFError, RuntimeError) as error:
                raise RuntimeError(
                    f"Cannot load deterministic DL3DV chunk {chunk_path}"
                ) from error
            self._training_chunk_cache_path = chunk_path
            self._training_chunk_cache = {
                self.normalize_scene_key(example["key"]): example
                for example in chunk
            }
        try:
            return self._training_chunk_cache[scene]
        except KeyError as error:
            raise RuntimeError(
                f"Indexed DL3DV scene {scene!r} is missing from {chunk_path}"
            ) from error

    def _training_candidate_cursors(self, cursor: int):
        """Yield deterministic source slots for a bounded bad-scene fallback."""
        epoch_size = len(self._training_slots(0))
        if epoch_size == 0:
            return
        epoch, primary_offset = divmod(cursor, epoch_size)
        yield cursor
        for attempt in range(1, self.training_cursor_max_candidates):
            candidate_offset = self._stable_seed(
                self._training_seed,
                self.distributed_rank,
                cursor,
                "fallback",
                attempt,
            ) % epoch_size
            if candidate_offset == primary_offset:
                continue
            yield epoch * epoch_size + candidate_offset

    def _iter_training_cursors(self):
        rank_chunks = self._rank_chunks()
        if not rank_chunks:
            return
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        if self.view_sampler.step_tracker is None:
            base_cursor = 0
        else:
            base_cursor = self.view_sampler.step_tracker.get_training_sample_cursor(
                self._training_batch_size,
                self._training_accumulate_grad_batches,
            )
        samples_per_step = (
            self._training_batch_size
            * self._training_accumulate_grad_batches
        )
        local_index = 0
        while True:
            batch_round, within_batch = divmod(
                local_index, self._training_batch_size
            )
            cursor = (
                base_cursor
                + batch_round * num_workers * self._training_batch_size
                + worker_id * self._training_batch_size
                + within_batch
            )
            schedule_step = cursor // samples_per_step
            samples = []
            selected_source_cursor = None
            fallback_attempt = None
            seen_scenes: set[str] = set()
            failed_chunks: set[Path] = set()
            failures: list[str] = []
            for attempt, source_cursor in enumerate(
                self._training_candidate_cursors(cursor)
            ):
                chunk_path, scene = self._training_slot(source_cursor)
                if scene in seen_scenes or chunk_path in failed_chunks:
                    continue
                seen_scenes.add(scene)
                try:
                    example = self._load_training_example(chunk_path, scene)
                except RuntimeError as error:
                    failed_chunks.add(chunk_path)
                    failures.append(f"{scene}: {error}")
                    continue
                with self._sample_rng(cursor, attempt):
                    samples = self._example_samples(example, schedule_step)
                if len(samples) == 1:
                    selected_source_cursor = source_cursor
                    fallback_attempt = attempt
                    break
                failures.append(f"{scene}: produced {len(samples)} samples")
            if len(samples) != 1:
                failure_summary = "; ".join(failures[-4:])
                raise RuntimeError(
                    "DL3DV deterministic cursor exhausted its bounded fallback "
                    f"set; cursor={cursor}, unique_scenes={len(seen_scenes)}, "
                    f"failed_chunks={len(failed_chunks)}, last_failures="
                    f"{failure_summary!r}"
                )
            yield {
                **samples[0],
                "training_cursor": torch.tensor(cursor, dtype=torch.int64),
                "schedule_step": torch.tensor(schedule_step, dtype=torch.int64),
                "training_source_cursor": torch.tensor(
                    selected_source_cursor, dtype=torch.int64
                ),
                "training_cursor_fallback_attempt": torch.tensor(
                    fallback_attempt, dtype=torch.int64
                ),
            }
            local_index += 1

    def _iter_training_cursors_dynamic_batch(self):
        from torch.utils.data import default_collate

        rank_chunks = self._rank_chunks()
        if not rank_chunks:
            return
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        num_workers = 1 if worker_info is None else worker_info.num_workers
        if self.view_sampler.step_tracker is None:
            base_step = 0
        else:
            base_step = int(self.view_sampler.step_tracker.get_step())
        batch_round = 0
        while True:
            schedule_step = base_step + batch_round * num_workers + worker_id
            cap = None
            if self.cfg.resolution_context_schedule is not None:
                cap = self.resolution_context_stage(schedule_step).max_context_views
            if hasattr(self.view_sampler, "planned_context_views"):
                planned_ctx = self.view_sampler.planned_context_views(
                    schedule_step=schedule_step,
                    context_view_cap=cap,
                )
            else:
                planned_ctx = int(self.cfg.view_sampler.num_context_views)
            dyn_bs = self._dynamic_batch_size_for_ctx(planned_ctx)

            batch_items = []
            for within_batch in range(dyn_bs):
                cursor = schedule_step * 4 + within_batch
                samples = []
                selected_source_cursor = None
                fallback_attempt = None
                seen_scenes: set[str] = set()
                failed_chunks: set[Path] = set()
                failures: list[str] = []
                for attempt, source_cursor in enumerate(
                    self._training_candidate_cursors(cursor)
                ):
                    chunk_path, scene = self._training_slot(source_cursor)
                    if scene in seen_scenes or chunk_path in failed_chunks:
                        continue
                    seen_scenes.add(scene)
                    try:
                        example = self._load_training_example(chunk_path, scene)
                    except RuntimeError as error:
                        failed_chunks.add(chunk_path)
                        failures.append(f"{scene}: {error}")
                        continue
                    with self._sample_rng(cursor, attempt):
                        samples = self._example_samples(
                            example,
                            schedule_step,
                            forced_context_views=planned_ctx,
                        )
                    if len(samples) == 1:
                        selected_source_cursor = source_cursor
                        fallback_attempt = attempt
                        break
                    failures.append(f"{scene}: produced {len(samples)} samples")
                if len(samples) != 1:
                    failure_summary = "; ".join(failures[-4:])
                    raise RuntimeError(
                        "DL3DV dynamic-batch cursor exhausted its bounded fallback "
                        f"set; cursor={cursor}, planned_ctx={planned_ctx}, "
                        f"last_failures={failure_summary!r}"
                    )
                batch_items.append(
                    {
                        **samples[0],
                        "training_cursor": torch.tensor(cursor, dtype=torch.int64),
                        "schedule_step": torch.tensor(schedule_step, dtype=torch.int64),
                        "training_source_cursor": torch.tensor(
                            selected_source_cursor, dtype=torch.int64
                        ),
                        "training_cursor_fallback_attempt": torch.tensor(
                            fallback_attempt, dtype=torch.int64
                        ),
                    }
                )
            yield default_collate(batch_items)
            batch_round += 1

    def _iter_once(self):
        # Split before shuffling so DDP ranks and workers never load the same chunk.
        chunks = self.local_chunks()

        if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train",)):
            chunks = self.shuffle(chunks)

        for chunk_path in chunks:
            # Load the chunk.
            try:
                chunk = torch.load(chunk_path)
            except (KeyError, EOFError, RuntimeError) as error:
                print(f"Warning: Skipping corrupted chunk file {chunk_path}: {error}")
                continue

            if self.cfg.overfit_to_scene is not None:
                item = [
                    x
                    for x in chunk
                    if self.normalize_scene_key(x["key"])
                    == self.normalize_scene_key(self.cfg.overfit_to_scene)
                ]
                assert len(item) == 1
                if self.stage == "test":
                    chunk = item
                else:
                    chunk = item * len(chunk)

            if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train",)):
                chunk = self.shuffle(chunk)

            times_per_scene = (
                self.cfg.test_times_per_scene
                if self.stage == "test"
                else self.cfg.train_times_per_scene
            )
            # Iterate through current chunk to generate samples
            for run_idx in range(int(times_per_scene * len(chunk))):
                example = chunk[run_idx // times_per_scene]
                yield from self._example_samples(example)

    def _context_image_shape(self, num_context_views: int) -> tuple[int, int]:
        """The shape this draw's context images will be handed to the model at."""

        if self.stage != "test" and self.cfg.resolution_context_schedule is not None:
            return tuple(self.resolution_context_bucket(num_context_views).image_shape)
        return tuple(self.cfg.image_shape)

    def _draw_has_island(self, extrinsics, intrinsics, context_indices) -> bool:
        """Does C-3 mark anything in this draw's context set.

        On the CPU, deliberately.  This runs inside dataloader workers, which
        are forked and must not initialise CUDA; the batched overlap is a few
        milliseconds even at 32 context views, which is far below the cost of
        decoding the images the draw would otherwise load.

        The intrinsics are put through the crop shim first.  The sidecar values
        describe the stored 540x960 frame; the model is shown a 1.875 bucket, and
        `center_crop` narrows the vertical field by 540/512 on the way.  Judging
        the stored frame would admit draws that fall under the threshold once
        cropped --- report 20.288.1 measures that gap at 0.0076 in the worst of
        1400 draws, small but real, and a rule stated as 0.70 should hold on the
        images the rule exists to protect.
        """

        if self.cfg.min_context_overlap <= 0.0:
            return False
        selected = intrinsics[context_indices]
        return bool(
            island_views(
                extrinsics[context_indices],
                crop_adjusted_intrinsics(
                    selected,
                    tuple(self.cfg.ori_image_shape),
                    self._context_image_shape(len(context_indices)),
                ),
                threshold=self.cfg.min_context_overlap,
            )
        )

    def _example_samples(
        self,
        example: dict,
        schedule_step: int | None = None,
        forced_context_views: int | None = None,
    ) -> list[dict]:
        extrinsics, intrinsics = self.convert_poses(example["cameras"])
        scene = self.normalize_scene_key(example["key"])
        if self.cfg.skip_error_data and scene in self.error_map:
            return []
        scene_geometry = self._scene_geometry.get(scene)
        if self.cfg.require_undistorted_pinhole and scene_geometry is None:
            raise RuntimeError(
                f"required DL3DV pinhole geometry is unavailable for {scene}"
            )
        if scene_geometry is not None:
            validate_scene_intrinsics(
                scene,
                example["cameras"],
                scene_geometry,
                tolerance=self.cfg.distortion_intrinsics_tolerance,
            )
            fx, fy, cx, cy = scene_geometry.output_normalized_intrinsics
            source_height, source_width = scene_geometry.image_shape
            intrinsics = intrinsics.clone()
            intrinsics[:, 0, 0] = fx
            intrinsics[:, 1, 1] = fy
            # OpenCV indexes pixel centers at integer coordinates. VolSplat and
            # gsplat use edge coordinates, where those centers lie at x/y + 0.5.
            # Keep the sidecar values unchanged for cv2.remap and convert only
            # the intrinsics exposed to the model.
            intrinsics[:, 0, 2] = cx + 0.5 / source_width
            intrinsics[:, 1, 2] = cy + 0.5 / source_height

        try:
            extra_kwargs = {}
            context_shape = tuple(self.cfg.image_shape)
            target_shape = tuple(
                self.cfg.target_image_shape or self.cfg.image_shape
            )
            if (
                self.stage != "test"
                and getattr(self.cfg.view_sampler, "name", None) == "boundedv2"
            ):
                effective_step = (
                    getattr(self.view_sampler, "global_step", 0)
                    if schedule_step is None
                    else schedule_step
                )
                extra_kwargs["schedule_step"] = effective_step
                if forced_context_views is not None:
                    extra_kwargs["forced_context_views"] = int(forced_context_views)
                if self.cfg.resolution_context_schedule is not None:
                    schedule_stage = self.resolution_context_stage(effective_step)
                    extra_kwargs["context_view_cap"] = (
                        schedule_stage.max_context_views
                    )
            if self.cfg.overfit_to_scene is not None and self.stage != "test":
                extra_kwargs["max_num_views"] = (
                    148
                    if self.cfg.overfit_max_views is None
                    else self.cfg.overfit_max_views
                )
            redraws = (
                self.cfg.min_context_overlap_redraws
                if self.cfg.min_context_overlap > 0.0 and self.stage == "train"
                else 0
            )
            for attempt in range(redraws + 1):
                out_data = self.view_sampler.sample(
                    scene,
                    extrinsics,
                    intrinsics,
                    **extra_kwargs,
                )
                if isinstance(out_data, tuple):
                    context_indices, target_indices = out_data[:2]
                    c_list = [
                        context_indices.sort()[0]
                        if self.cfg.sort_context_index
                        else context_indices
                    ]
                    t_list = [
                        target_indices.sort()[0]
                        if self.cfg.sort_target_index
                        else target_indices
                    ]
                elif isinstance(out_data, list):
                    c_list = [
                        item.context.sort()[0]
                        if self.cfg.sort_context_index
                        else item.context
                        for item in out_data
                    ]
                    t_list = [
                        item.target.sort()[0]
                        if self.cfg.sort_target_index
                        else item.target
                        for item in out_data
                    ]
                else:
                    raise TypeError(
                        f"Unsupported view sampler output {type(out_data).__name__}"
                    )
                if attempt == redraws or not any(
                    self._draw_has_island(extrinsics, intrinsics, indices)
                    for indices in c_list
                ):
                    break
        except ValueError:
            return []

        if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
            return []

        samples = []
        for context_indices, target_indices in zip(c_list, t_list):
            if self._draw_has_island(extrinsics, intrinsics, context_indices):
                # C-3, and it refuses the whole draw rather than deleting the
                # island from it.  Deleting would leave this sample with fewer
                # context views than its neighbours in the batch, and the
                # collator stacks them; at ctx2 it is the same thing anyway,
                # because an island there means both views are islands and the
                # floor of two inputs is already breached.  Reaching here means
                # `min_context_overlap_redraws` re-draws inside this scene all
                # came back marked, so the scene itself is refused and the
                # cursor's bad-scene fallback picks another one.
                continue
            sample_context_shape = context_shape
            sample_target_shape = target_shape
            if (
                self.stage != "test"
                and self.cfg.resolution_context_schedule is not None
            ):
                resolution_bucket = self.resolution_context_bucket(
                    len(context_indices)
                )
                sample_context_shape = tuple(resolution_bucket.image_shape)
                sample_target_shape = tuple(
                    self.cfg.target_image_shape or resolution_bucket.image_shape
                )

            try:
                context_encoded = [
                    example["images"][index.item()] for index in context_indices
                ]
                target_encoded = [
                    example["images"][index.item()] for index in target_indices
                ]
                decoded_images = self.convert_images(
                    context_encoded + target_encoded,
                    geometry=scene_geometry,
                )
                context_images = decoded_images[: len(context_encoded)]
                target_images = decoded_images[len(context_encoded) :]
            except OSError:
                continue

            expected_shape = (3, *self.cfg.ori_image_shape)
            if self.cfg.skip_bad_shape and (
                context_images.shape[1:] != expected_shape
                or target_images.shape[1:] != expected_shape
            ):
                continue

            context_rotations = extrinsics[context_indices][:, :3, :3]
            target_rotations = extrinsics[target_indices][:, :3, :3]
            if (
                torch.isnan(torch.det(context_rotations)).any()
                or torch.isnan(torch.det(target_rotations)).any()
                or (extrinsics[context_indices][:, :3, 3] > 1e3).any()
                or (extrinsics[target_indices][:, :3, 3] > 1e3).any()
                or not torch.allclose(
                    torch.det(context_rotations),
                    torch.ones_like(torch.det(context_rotations)),
                )
                or not torch.allclose(
                    torch.det(target_rotations),
                    torch.ones_like(torch.det(target_rotations)),
                )
            ):
                continue

            example_out = {
                "context": {
                    "extrinsics": extrinsics[context_indices],
                    "intrinsics": intrinsics[context_indices],
                    "image": context_images,
                    "near": self.get_bound("near", len(context_indices)),
                    "far": self.get_bound("far", len(context_indices)),
                    "index": context_indices,
                },
                "target": {
                    "extrinsics": extrinsics[target_indices],
                    "intrinsics": intrinsics[target_indices],
                    "image": target_images,
                    "near": self.get_bound("near", len(target_indices)),
                    "far": self.get_bound("far", len(target_indices)),
                    "index": target_indices,
                },
                "scene": scene,
            }
            if scene_geometry is not None:
                example_out["image_geometry"] = UNDISTORTED_PINHOLE_GEOMETRY
            if self.stage == "train" and self.cfg.augment:
                example_out = apply_augmentation_shim(example_out)

            context = example_out["context"]
            target = example_out["target"]
            from .shims.crop_shim import center_crop as _fast_center_crop
            for _k_name, _v_dict, _shp in (("context", context, sample_context_shape), ("target", target, sample_target_shape)):
                _cur = tuple(_v_dict["image"].shape[-2:])
                if _cur != _shp:
                    if self.stage == "train" and _cur[0] >= _shp[0] and _cur[1] >= _shp[1] and (_cur[0] == _shp[0] or _cur[1] == _shp[1]):
                        _ni, _nk = _fast_center_crop(_v_dict["image"], _v_dict["intrinsics"], _shp, None)
                        _v_dict = {**_v_dict, "image": _ni, "intrinsics": _nk}
                    else:
                        _v_dict = apply_crop_shim_to_views(_v_dict, _shp)
                    if _k_name == "context": context = _v_dict
                    else: target = _v_dict
            samples.append(
                {
                    **example_out,
                    "context": context,
                    "target": target,
                }
            )
        return samples

    def _validate_resolution_context_schedule(self) -> None:
        schedule = self.cfg.resolution_context_schedule
        if schedule is None:
            return
        if not schedule:
            raise ValueError("resolution_context_schedule must not be empty")
        if getattr(self.cfg.view_sampler, "name", None) != "boundedv2":
            raise ValueError(
                "resolution/context scheduling requires the boundedv2 view sampler"
            )
        context_min, context_max = self.view_sampler.context_view_bounds

        previous_step = -1
        previous_shape = None
        previous_max_context = context_min
        original_height, original_width = self.cfg.ori_image_shape
        for index, stage in enumerate(schedule):
            if stage.start_step < 0 or stage.start_step <= previous_step:
                raise ValueError(
                    "resolution_context_schedule start_step values must be "
                    "strictly increasing and non-negative"
                )
            if index == 0 and stage.start_step != 0:
                raise ValueError(
                    "resolution_context_schedule must start at step 0"
                )
            if len(stage.image_shape) != 2:
                raise ValueError("scheduled image_shape must contain [height, width]")
            height, width = stage.image_shape
            if height <= 0 or width <= 0 or height % 16 or width % 16:
                raise ValueError(
                    "scheduled image dimensions must be positive multiples of 16, "
                    f"got {stage.image_shape}"
                )
            if height > original_height or width > original_width:
                raise ValueError(
                    f"scheduled image_shape {stage.image_shape} exceeds source "
                    f"shape {self.cfg.ori_image_shape}"
                )
            if previous_shape is not None and (
                height > previous_shape[0] or width > previous_shape[1]
            ):
                raise ValueError(
                    "scheduled image dimensions must be non-increasing"
                )
            if stage.max_context_views < previous_max_context:
                raise ValueError(
                    "scheduled max_context_views must be non-decreasing and no "
                    "smaller than the configured context minimum"
                )
            if stage.max_context_views > context_max:
                raise ValueError(
                    "scheduled max_context_views must not exceed the configured "
                    f"context maximum {context_max}"
                )
            previous_step = stage.start_step
            previous_shape = (height, width)
            previous_max_context = stage.max_context_views

        if list(schedule[0].image_shape) != list(self.cfg.image_shape):
            raise ValueError(
                "dataset.image_shape must match the first resolution/context stage"
            )
        if schedule[-1].max_context_views != context_max:
            raise ValueError(
                "The final scheduled context upper bound must match "
                "view_sampler.num_context_views maximum"
            )

    def resolution_context_stage(
        self,
        step: int,
    ) -> ResolutionContextScheduleStageCfg:
        schedule = self.cfg.resolution_context_schedule
        if schedule is None:
            raise RuntimeError("resolution_context_schedule is not enabled")
        if step < 0:
            raise ValueError(f"training step must be non-negative, got {step}")
        active = schedule[0]
        for stage in schedule[1:]:
            if step < stage.start_step:
                break
            active = stage
        return active

    def resolution_context_bucket(
        self,
        num_context_views: int,
    ) -> ResolutionContextScheduleStageCfg:
        schedule = self.cfg.resolution_context_schedule
        if schedule is None:
            raise RuntimeError("resolution_context_schedule is not enabled")
        context_min, _ = self.view_sampler.context_view_bounds
        if num_context_views < context_min:
            raise ValueError(
                f"num_context_views must be at least {context_min}, got "
                f"{num_context_views}"
            )
        for stage in schedule:
            if num_context_views <= stage.max_context_views:
                return stage
        raise ValueError(
            f"No resolution bucket supports {num_context_views} context views"
        )

    def convert_poses(
        self,
        poses: Float[Tensor, "batch 18"],
    ) -> tuple[
        Float[Tensor, "batch 4 4"],  # extrinsics
        Float[Tensor, "batch 3 3"],  # intrinsics
    ]:
        b, _ = poses.shape

        # Convert the intrinsics to a 3x3 normalized K matrix.
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy

        # Convert the extrinsics to a 4x4 OpenCV-style C2W matrix.
        w2c = repeat(torch.eye(4, dtype=torch.float32),
                     "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intrinsics

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
        *,
        geometry: DL3DVSceneGeometry | None = None,
    ) -> Float[Tensor, "batch 3 height width"]:
        return decode_dl3dv_images(images, geometry=geometry)

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    def stage_directories(self, data_stage: Stage) -> list[Path]:
        if data_stage == "test" and self.cfg.test_stage_roots is not None:
            return list(self.cfg.test_stage_roots)
        return [root / data_stage for root in self.cfg.roots]

    @cached_property
    def index(self) -> dict[str, Path]:
        merged_index = {}
        data_stages = [self.data_stage]
        if self.cfg.overfit_to_scene is not None:
            data_stages = ("test", "train")
        for data_stage in data_stages:
            for root in self.stage_directories(data_stage):
                if not root.is_dir():
                    continue

                # Load the root's index.
                with (root / "index.json").open("r") as f:
                    index = json.load(f)
                index = {
                    self.normalize_scene_key(k): root / v
                    for k, v in index.items()
                }

                # The constituent datasets should have unique keys.
                assert not (set(merged_index.keys()) & set(index.keys()))

                # Merge the root's index into the main index.
                merged_index = {**merged_index, **index}
        return merged_index

    @cached_property
    def scene_count_by_chunk(self) -> dict[Path, int]:
        counts: dict[Path, int] = {}
        for chunk_path in self.index.values():
            counts[chunk_path] = counts.get(chunk_path, 0) + 1
        return counts

    def distributed_shard_lengths(self) -> tuple[int, ...]:
        return tuple(
            sum(
                self.scene_count_by_chunk.get(chunk_path, 0)
                for chunk_path in self.chunks[rank :: self.distributed_world_size]
            )
            for rank in range(self.distributed_world_size)
        )

    def __len__(self) -> int:
        shard_lengths = self.distributed_shard_lengths()
        if self.stage == "train":
            # All ranks use the same length so gradient accumulation boundaries align.
            length = max(shard_lengths, default=0) * self.cfg.train_times_per_scene
        else:
            length = shard_lengths[self.distributed_rank]
            times_per_scene = (
                self.cfg.test_times_per_scene
                if self.stage == "test"
                else self.cfg.train_times_per_scene
            )
            length *= times_per_scene
        if self.stage == "test" and self.cfg.test_len > 0:
            length = min(length, self.cfg.test_len)
        return int(length)
