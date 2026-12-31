"""Generate and validate fixed DL3DV context-view evaluation protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.dataset.dataset_dl3dv import DatasetDL3DV
from src.dataset.view_sampler.view_sampler_evaluation import (
    ViewSamplerEvaluation,
    ViewSamplerEvaluationCfg,
)
from src.geometry.projection import get_fov


DEFAULT_DATASET_ROOT = Path(
    "datasets/dl3dv_bench_torch_960"
)
DEFAULT_OUTPUT_PATH = Path(
    "assets/dl3dv_evaluation/dl3dv_ctx_8v_gap179_tgt_32v_h180_scenes50.json"
)
SOURCE_IMAGE_SIZE = (960, 540)  # PIL uses (width, height).
MAX_FOV_DEGREES = 100.0
DEFAULT_NUM_SCENES = 50
DEFAULT_HORIZON = 180
DEFAULT_CONTEXT_VIEWS = 8
DEFAULT_TARGET_VIEWS = 32

SWEEP_CONTEXT_VIEWS = (2, 4, 8, 16, 32)
SWEEP_TARGET_VIEWS = 4
SWEEP_IMAGE_SHAPES = {
    2: (512, 960),
    4: (512, 960),
    8: (384, 688),
    16: (320, 576),
    32: (256, 480),
}
DEFAULT_SWEEP_OUTPUT_PATHS = {
    context_views: Path(
        "assets/dl3dv_evaluation/"
        f"dl3dv_ctx_{context_views}v_gap179_tgt_4v_h180_scenes50.json"
    )
    for context_views in SWEEP_CONTEXT_VIEWS
}

FixedIndex = dict[str, dict[str, list[int]]]


def normalize_scene_key(scene: str) -> str:
    scene = scene.split("/")[-1]
    return scene if scene.startswith("dl3dv_") else f"dl3dv_{scene}"


def _load_chunk(path: Path) -> list[dict[str, Any]]:
    try:
        chunk = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        chunk = torch.load(path, map_location="cpu")
    if not isinstance(chunk, list):
        raise ValueError(f"DL3DV chunk must contain a list: {path}")
    return chunk


def _load_chunk_index(dataset_root: Path) -> dict[str, str]:
    index_path = dataset_root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing DL3DV benchmark index: {index_path}")
    raw_index = json.loads(index_path.read_text())
    if not isinstance(raw_index, dict):
        raise ValueError(f"DL3DV benchmark index is not an object: {index_path}")
    normalized: dict[str, str] = {}
    for scene, chunk_name in raw_index.items():
        scene = normalize_scene_key(str(scene))
        if scene in normalized:
            raise ValueError(f"Duplicate normalized DL3DV scene key: {scene}")
        normalized[scene] = str(chunk_name)
    return normalized


def _load_indexed_example(
    dataset_root: Path,
    scene: str,
    chunk_name: str,
) -> dict[str, Any]:
    chunk_path = dataset_root / chunk_name
    if not chunk_path.is_file():
        raise FileNotFoundError(f"Missing indexed DL3DV chunk: {chunk_path}")
    matches = [
        example
        for example in _load_chunk(chunk_path)
        if normalize_scene_key(str(example.get("key"))) == scene
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Scene {scene} occurs {len(matches)} times in indexed chunk {chunk_path}"
        )
    return matches[0]


def evenly_spaced_subset(candidates: list[int], count: int) -> list[int]:
    if count <= 0:
        raise ValueError("Target-view count must be positive")
    if len(candidates) < count:
        raise ValueError(
            f"Cannot select {count} unique targets from {len(candidates)} candidates"
        )
    if count == 1:
        return [candidates[len(candidates) // 2]]
    positions = [
        index * (len(candidates) - 1) // (count - 1)
        for index in range(count)
    ]
    if len(set(positions)) != count:
        raise AssertionError(f"Even target selection produced duplicates: {positions}")
    return [candidates[position] for position in positions]


def seeded_farthest_context_indices(
    centers: torch.Tensor,
    count: int,
) -> list[int]:
    """Run deterministic FPS while guaranteeing the temporal endpoints."""
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError(f"Expected camera centers [views,3], got {centers.shape}")
    num_views = int(centers.shape[0])
    if count < 2 or count > num_views:
        raise ValueError(f"Cannot select {count} context views from {num_views}")
    selected = [0, num_views - 1]
    min_distance = torch.minimum(
        ((centers - centers[0]) ** 2).sum(dim=-1),
        ((centers - centers[-1]) ** 2).sum(dim=-1),
    )
    min_distance[selected] = -1
    while len(selected) < count:
        next_index = int(min_distance.argmax().item())
        selected.append(next_index)
        distance = ((centers - centers[next_index]) ** 2).sum(dim=-1)
        min_distance = torch.minimum(min_distance, distance)
        min_distance[selected] = -1
    return sorted(selected)


def select_protocol(
    extrinsics: torch.Tensor,
    *,
    horizon: int = DEFAULT_HORIZON,
    num_context_views: int = DEFAULT_CONTEXT_VIEWS,
    num_target_views: int = DEFAULT_TARGET_VIEWS,
) -> tuple[list[int], list[int]]:
    if extrinsics.ndim != 3 or tuple(extrinsics.shape[-2:]) != (4, 4):
        raise ValueError(
            f"Expected extrinsics with shape [views,4,4], got {tuple(extrinsics.shape)}"
        )
    if int(extrinsics.shape[0]) < horizon:
        raise ValueError(
            f"Scene has only {extrinsics.shape[0]} views; protocol needs {horizon}"
        )
    if horizon < num_context_views + num_target_views:
        raise ValueError(
            f"The {horizon}-view horizon cannot provide {num_context_views} context "
            f"and {num_target_views} disjoint target views"
        )
    context = seeded_farthest_context_indices(
        extrinsics[:horizon, :3, 3],
        num_context_views,
    )
    target_candidates = [index for index in range(horizon) if index not in context]
    target = evenly_spaced_subset(target_candidates, num_target_views)
    return context, target


def select_sweep_protocols(
    extrinsics: torch.Tensor,
    *,
    horizon: int = DEFAULT_HORIZON,
    context_view_counts: tuple[int, ...] = SWEEP_CONTEXT_VIEWS,
    num_target_views: int = SWEEP_TARGET_VIEWS,
) -> dict[int, tuple[list[int], list[int]]]:
    """Select nested FPS contexts and one shared, disjoint target set."""
    if not context_view_counts:
        raise ValueError("Context sweep must contain at least one view count")
    if len(set(context_view_counts)) != len(context_view_counts):
        raise ValueError("Context sweep view counts must be unique")
    if tuple(sorted(context_view_counts)) != context_view_counts:
        raise ValueError("Context sweep view counts must be strictly increasing")
    max_context_views = context_view_counts[-1]
    if horizon < max_context_views + num_target_views:
        raise ValueError(
            f"The {horizon}-view horizon cannot provide {max_context_views} context "
            f"and {num_target_views} disjoint target views"
        )
    if int(extrinsics.shape[0]) < horizon:
        raise ValueError(
            f"Scene has only {extrinsics.shape[0]} views; protocol needs {horizon}"
        )

    centers = extrinsics[:horizon, :3, 3]
    contexts = {
        count: seeded_farthest_context_indices(centers, count)
        for count in context_view_counts
    }
    max_context = contexts[max_context_views]
    target_candidates = [
        index for index in range(horizon) if index not in set(max_context)
    ]
    target = evenly_spaced_subset(target_candidates, num_target_views)

    previous_context: set[int] = set()
    protocols: dict[int, tuple[list[int], list[int]]] = {}
    for count in context_view_counts:
        context = contexts[count]
        context_set = set(context)
        if not previous_context.issubset(context_set):
            raise AssertionError("Seeded FPS context sweep is not nested")
        if context_set.intersection(target):
            raise AssertionError("Context sweep overlaps its shared target views")
        protocols[count] = (context, list(target))
        previous_context = context_set
    return protocols


def _validate_sweep_protocol_source(
    scene: str,
    example: dict[str, Any],
    *,
    horizon: int,
    context_view_counts: tuple[int, ...],
    num_target_views: int,
) -> dict[int, tuple[list[int], list[int]]]:
    # The maximum-context protocol covers every image used by the nested sweep.
    max_context, target = _validate_protocol_source(
        scene,
        example,
        horizon=horizon,
        num_context_views=context_view_counts[-1],
        num_target_views=num_target_views,
    )
    cameras = example["cameras"].to(dtype=torch.float32)
    extrinsics, _ = DatasetDL3DV.convert_poses(None, cameras)
    protocols = select_sweep_protocols(
        extrinsics,
        horizon=horizon,
        context_view_counts=context_view_counts,
        num_target_views=num_target_views,
    )
    if protocols[context_view_counts[-1]] != (max_context, target):
        raise AssertionError("Single and sweep protocol selection disagree")
    return protocols


def _validate_protocol_source(
    scene: str,
    example: dict[str, Any],
    *,
    horizon: int,
    num_context_views: int,
    num_target_views: int,
) -> tuple[list[int], list[int]]:
    images = example.get("images")
    cameras = example.get("cameras")
    if not isinstance(images, (list, tuple)):
        raise ValueError(f"Scene {scene} images are not a list or tuple")
    if not isinstance(cameras, torch.Tensor) or cameras.ndim != 2:
        raise ValueError(f"Scene {scene} cameras are not a rank-2 tensor")
    if cameras.shape[1] != 18 or len(images) != cameras.shape[0]:
        raise ValueError(
            f"Scene {scene} has {len(images)} images and camera shape "
            f"{tuple(cameras.shape)}"
        )
    if len(images) < horizon:
        raise ValueError(
            f"Scene {scene} has only {len(images)} views; protocol needs {horizon}"
        )
    cameras = cameras.to(dtype=torch.float32)
    if not torch.isfinite(cameras).all():
        raise ValueError(f"Scene {scene} cameras contain NaN or Inf")
    extrinsics, intrinsics = DatasetDL3DV.convert_poses(None, cameras)
    if not torch.isfinite(extrinsics).all() or not torch.isfinite(intrinsics).all():
        raise ValueError(f"Scene {scene} converted cameras contain NaN or Inf")
    fov = get_fov(intrinsics[:horizon]).rad2deg()
    if not torch.isfinite(fov).all() or float(fov.max()) > MAX_FOV_DEGREES:
        raise ValueError(f"Scene {scene} has invalid or excessive field of view")

    context, target = select_protocol(
        extrinsics,
        horizon=horizon,
        num_context_views=num_context_views,
        num_target_views=num_target_views,
    )
    for index in sorted(set(context + target)):
        encoded = images[index]
        if not isinstance(encoded, torch.Tensor):
            raise ValueError(f"Scene {scene} image {index} is not a tensor")
        try:
            raw = encoded.detach().cpu().contiguous().numpy().tobytes()
            with Image.open(BytesIO(raw)) as image:
                image.load()
                size = image.size
                mode = image.mode
        except Exception as exc:
            raise ValueError(
                f"Scene {scene} image {index} cannot be decoded: {exc}"
            ) from exc
        if size != SOURCE_IMAGE_SIZE or mode != "RGB":
            raise ValueError(
                f"Scene {scene} image {index} is {size}/{mode}, expected "
                f"{SOURCE_IMAGE_SIZE}/RGB"
            )
    return context, target


def build_fixed_index(
    dataset_root: Path,
    *,
    num_scenes: int = DEFAULT_NUM_SCENES,
    horizon: int = DEFAULT_HORIZON,
    num_context_views: int = DEFAULT_CONTEXT_VIEWS,
    num_target_views: int = DEFAULT_TARGET_VIEWS,
) -> FixedIndex:
    if num_scenes <= 0:
        raise ValueError("Scene count must be positive")
    chunk_index = _load_chunk_index(dataset_root)
    fixed_index: FixedIndex = {}
    rejected: Counter[str] = Counter()
    for scene, chunk_name in sorted(chunk_index.items()):
        try:
            example = _load_indexed_example(dataset_root, scene, chunk_name)
            context, target = _validate_protocol_source(
                scene,
                example,
                horizon=horizon,
                num_context_views=num_context_views,
                num_target_views=num_target_views,
            )
        except (FileNotFoundError, ValueError) as exc:
            rejected[str(exc)] += 1
            continue
        fixed_index[scene] = {"context": context, "target": target}
        if len(fixed_index) == num_scenes:
            break
    if len(fixed_index) != num_scenes:
        summary = "; ".join(
            f"{count}x {reason}" for reason, count in rejected.most_common(5)
        )
        raise ValueError(
            f"Found only {len(fixed_index)} valid DL3DV scenes; need {num_scenes}"
            + (f"; rejected: {summary}" if summary else "")
        )
    return fixed_index


def build_fixed_sweep(
    dataset_root: Path,
    *,
    num_scenes: int = DEFAULT_NUM_SCENES,
    horizon: int = DEFAULT_HORIZON,
    context_view_counts: tuple[int, ...] = SWEEP_CONTEXT_VIEWS,
    num_target_views: int = SWEEP_TARGET_VIEWS,
) -> dict[int, FixedIndex]:
    """Build all sweep protocols together so their scene sets are identical."""
    if num_scenes <= 0:
        raise ValueError("Scene count must be positive")
    chunk_index = _load_chunk_index(dataset_root)
    fixed_sweep: dict[int, FixedIndex] = {
        count: {} for count in context_view_counts
    }
    rejected: Counter[str] = Counter()
    accepted = 0
    for scene, chunk_name in sorted(chunk_index.items()):
        try:
            example = _load_indexed_example(dataset_root, scene, chunk_name)
            protocols = _validate_sweep_protocol_source(
                scene,
                example,
                horizon=horizon,
                context_view_counts=context_view_counts,
                num_target_views=num_target_views,
            )
        except (FileNotFoundError, ValueError) as exc:
            rejected[str(exc)] += 1
            continue
        for count, (context, target) in protocols.items():
            fixed_sweep[count][scene] = {"context": context, "target": target}
        accepted += 1
        if accepted == num_scenes:
            break
    if accepted != num_scenes:
        summary = "; ".join(
            f"{count}x {reason}" for reason, count in rejected.most_common(5)
        )
        raise ValueError(
            f"Found only {accepted} valid DL3DV sweep scenes; need {num_scenes}"
            + (f"; rejected: {summary}" if summary else "")
        )
    return fixed_sweep


def validate_fixed_index(
    fixed_index: FixedIndex,
    *,
    expected_num_scenes: int = DEFAULT_NUM_SCENES,
    horizon: int = DEFAULT_HORIZON,
    num_context_views: int = DEFAULT_CONTEXT_VIEWS,
    num_target_views: int = DEFAULT_TARGET_VIEWS,
    dataset_root: Path | None = None,
) -> None:
    if len(fixed_index) != expected_num_scenes:
        raise ValueError(
            f"Expected {expected_num_scenes} scenes, found {len(fixed_index)}"
        )
    if list(fixed_index) != sorted(fixed_index):
        raise ValueError("DL3DV fixed-index scene keys must be sorted")

    sampler_path = Path("/tmp/dl3dv-fixed-index-validation.json")
    sampler_cfg = ViewSamplerEvaluationCfg(
        name="evaluation",
        index_path=sampler_path,
        num_context_views=num_context_views,
        enforce_strict_protocol=True,
        num_target_views=num_target_views,
    )
    for scene, entry in fixed_index.items():
        if set(entry) != {"context", "target"}:
            raise ValueError(f"Scene {scene} has invalid fields: {sorted(entry)}")
        context = entry["context"]
        target = entry["target"]
        if len(context) != num_context_views or len(set(context)) != len(context):
            raise ValueError(f"Scene {scene} has an invalid context protocol")
        if len(target) != num_target_views or len(set(target)) != len(target):
            raise ValueError(f"Scene {scene} has an invalid target protocol")
        if set(context).intersection(target):
            raise ValueError(f"Scene {scene} has overlapping context and targets")
        if min(context + target) < 0 or max(context + target) >= horizon:
            raise ValueError(f"Scene {scene} contains an out-of-horizon index")
        if context[0] != 0 or context[-1] != horizon - 1:
            raise ValueError(
                f"Scene {scene} must span context indices 0..{horizon - 1}"
            )

        # Reuse the runtime sampler's structural checks without writing a temp file.
        sampler = object.__new__(ViewSamplerEvaluation)
        sampler.cfg = sampler_cfg
        from src.evaluation.evaluation_index_generator import IndexEntry

        sampler._validate_entry(
            scene,
            IndexEntry(context=tuple(context), target=tuple(target)),
        )

    if dataset_root is None:
        return
    chunk_index = _load_chunk_index(dataset_root)
    for scene, entry in fixed_index.items():
        if scene not in chunk_index:
            raise ValueError(f"Fixed-index scene is absent from benchmark: {scene}")
        example = _load_indexed_example(dataset_root, scene, chunk_index[scene])
        expected_context, expected_target = _validate_protocol_source(
            scene,
            example,
            horizon=horizon,
            num_context_views=num_context_views,
            num_target_views=num_target_views,
        )
        if entry["context"] != expected_context or entry["target"] != expected_target:
            raise ValueError(f"Scene {scene} does not match its camera-derived protocol")


def validate_fixed_sweep(
    fixed_sweep: dict[int, FixedIndex],
    *,
    expected_num_scenes: int = DEFAULT_NUM_SCENES,
    horizon: int = DEFAULT_HORIZON,
    context_view_counts: tuple[int, ...] = SWEEP_CONTEXT_VIEWS,
    num_target_views: int = SWEEP_TARGET_VIEWS,
    dataset_root: Path | None = None,
) -> None:
    if tuple(sorted(fixed_sweep)) != context_view_counts:
        raise ValueError(
            f"Expected context sweep {context_view_counts}, got {tuple(sorted(fixed_sweep))}"
        )
    reference_scenes: list[str] | None = None
    for count in context_view_counts:
        fixed_index = fixed_sweep[count]
        validate_fixed_index(
            fixed_index,
            expected_num_scenes=expected_num_scenes,
            horizon=horizon,
            num_context_views=count,
            num_target_views=num_target_views,
        )
        scenes = list(fixed_index)
        if reference_scenes is None:
            reference_scenes = scenes
        elif scenes != reference_scenes:
            raise ValueError("Every context protocol must use the same ordered scenes")

    assert reference_scenes is not None
    for scene in reference_scenes:
        shared_target = fixed_sweep[context_view_counts[0]][scene]["target"]
        previous_context: set[int] = set()
        for count in context_view_counts:
            entry = fixed_sweep[count][scene]
            if entry["target"] != shared_target:
                raise ValueError(f"Scene {scene} does not use shared sweep targets")
            context = set(entry["context"])
            if not previous_context.issubset(context):
                raise ValueError(f"Scene {scene} context protocols are not nested")
            previous_context = context

    if dataset_root is None:
        return
    chunk_index = _load_chunk_index(dataset_root)
    for scene in reference_scenes:
        if scene not in chunk_index:
            raise ValueError(f"Fixed-index scene is absent from benchmark: {scene}")
        example = _load_indexed_example(dataset_root, scene, chunk_index[scene])
        expected = _validate_sweep_protocol_source(
            scene,
            example,
            horizon=horizon,
            context_view_counts=context_view_counts,
            num_target_views=num_target_views,
        )
        for count, (context, target) in expected.items():
            if fixed_sweep[count][scene] != {"context": context, "target": target}:
                raise ValueError(
                    f"Scene {scene} does not match camera-derived ctx{count} protocol"
                )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--num-scenes", type=int, default=DEFAULT_NUM_SCENES)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--num-context-views", type=int, default=DEFAULT_CONTEXT_VIEWS)
    parser.add_argument("--num-target-views", type=int, default=DEFAULT_TARGET_VIEWS)
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Generate the standard nested 2/4/8/16/32-context, 4-target sweep",
    )
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sweep:
        if args.validate_only:
            fixed_sweep = {
                count: json.loads(path.read_text())
                for count, path in DEFAULT_SWEEP_OUTPUT_PATHS.items()
            }
        else:
            fixed_sweep = build_fixed_sweep(
                args.dataset_root,
                num_scenes=args.num_scenes,
                horizon=args.horizon,
            )
        validate_fixed_sweep(
            fixed_sweep,
            expected_num_scenes=args.num_scenes,
            horizon=args.horizon,
            dataset_root=args.dataset_root if args.validate_only else None,
        )
        for count, fixed_index in fixed_sweep.items():
            output_path = DEFAULT_SWEEP_OUTPUT_PATHS[count]
            if not args.validate_only:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(fixed_index, indent=2) + "\n")
            print(
                f"Validated {len(fixed_index)} DL3DV ctx{count} scenes at "
                f"{output_path}; sha256={_sha256(output_path)}"
            )
        return

    if args.validate_only:
        fixed_index = json.loads(args.output_path.read_text())
    else:
        fixed_index = build_fixed_index(
            args.dataset_root,
            num_scenes=args.num_scenes,
            horizon=args.horizon,
            num_context_views=args.num_context_views,
            num_target_views=args.num_target_views,
        )
    validate_fixed_index(
        fixed_index,
        expected_num_scenes=args.num_scenes,
        horizon=args.horizon,
        num_context_views=args.num_context_views,
        num_target_views=args.num_target_views,
        dataset_root=args.dataset_root if args.validate_only else None,
    )
    if not args.validate_only:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        args.output_path.write_text(json.dumps(fixed_index, indent=2) + "\n")
    print(
        f"Validated {len(fixed_index)} DL3DV scenes at "
        f"{args.output_path}; sha256={_sha256(args.output_path)}"
    )


if __name__ == "__main__":
    main()
