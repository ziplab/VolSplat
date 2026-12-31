"""Generate and strictly validate deterministic RE10K large-context indices."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.dataset.dataset_re10k import DatasetRE10k, DatasetRE10kCfg
from src.dataset.view_sampler.view_sampler_evaluation import (
    ViewSamplerEvaluation,
    ViewSamplerEvaluationCfg,
)
from src.geometry.projection import get_fov


EXPECTED_NUM_FRAMES = 279
EXPECTED_IMAGE_SIZE = (640, 360)  # PIL uses (width, height).
MAX_FOV_DEGREES = 100.0
SUPPORTED_CONTEXT_VIEW_COUNTS = (8, 12, 16, 20)
TARGET_INDICES = (17, 52, 87, 122, 156, 191, 226, 261)

# This scene has 640x342 JPEGs despite having 279 images and cameras. It was the
# reason the old fixed50 index silently yielded only 49 DatasetRE10k examples.
KNOWN_BAD_SCENES = frozenset({"c4cf436abcaaa289"})

FixedIndex = dict[str, dict[str, list[int]]]


def context_indices(num_context_views: int) -> tuple[int, ...]:
    """Evenly place context views over the full physical frame gap of 278."""
    if num_context_views not in SUPPORTED_CONTEXT_VIEW_COUNTS:
        raise ValueError(
            f"num_context_views must be one of {SUPPORTED_CONTEXT_VIEW_COUNTS}, "
            f"got {num_context_views}"
        )
    indices = tuple(
        round(i * (EXPECTED_NUM_FRAMES - 1) / (num_context_views - 1))
        for i in range(num_context_views)
    )
    if len(set(indices)) != num_context_views:
        raise AssertionError(f"Context rounding produced duplicate indices: {indices}")
    if indices[0] != 0 or indices[-1] != EXPECTED_NUM_FRAMES - 1:
        raise AssertionError(f"Context indices do not span [0, 278]: {indices}")
    if set(indices) & set(TARGET_INDICES):
        raise AssertionError(
            f"Context indices overlap the fixed targets: {indices}, {TARGET_INDICES}"
        )
    return indices


# Backward-compatible name for the original 8-view protocol.
CONTEXT_INDICES = context_indices(8)


def standard_output_path(output_dir: Path, num_context_views: int) -> Path:
    return output_dir / (
        f"re10k_ctx_{num_context_views}v_gap278_tgt_8v_n50.json"
    )


def _load_chunk(path: Path) -> list[dict[str, Any]]:
    try:
        chunk = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        chunk = torch.load(path, map_location="cpu")
    if not isinstance(chunk, list):
        raise ValueError(f"RE10K chunk must contain a list: {path}")
    return chunk


def _load_chunk_index(dataset_root: Path) -> dict[str, str]:
    index_path = dataset_root / "test" / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing RE10K test index: {index_path}")
    index = json.loads(index_path.read_text())
    if not isinstance(index, dict):
        raise ValueError(f"RE10K test index is not a JSON object: {index_path}")
    return {str(scene): str(chunk) for scene, chunk in index.items()}


def _validate_camera_geometry(scene: str, cameras: Any) -> None:
    if not isinstance(cameras, torch.Tensor):
        raise ValueError(f"Scene {scene} cameras are not a tensor")
    if tuple(cameras.shape) != (EXPECTED_NUM_FRAMES, 18):
        raise ValueError(
            f"Scene {scene} cameras have shape {tuple(cameras.shape)}, expected "
            f"({EXPECTED_NUM_FRAMES}, 18)"
        )
    cameras = cameras.to(dtype=torch.float32)
    if not torch.isfinite(cameras).all():
        raise ValueError(f"Scene {scene} cameras contain NaN or Inf")

    try:
        extrinsics, intrinsics = DatasetRE10k.convert_poses(None, cameras)
        fov_degrees = get_fov(intrinsics).rad2deg()
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Scene {scene} camera conversion failed: {exc}") from exc

    if not torch.isfinite(extrinsics).all() or not torch.isfinite(intrinsics).all():
        raise ValueError(f"Scene {scene} converted cameras contain NaN or Inf")
    if not torch.isfinite(fov_degrees).all():
        raise ValueError(f"Scene {scene} FOV contains NaN or Inf")
    max_fov = float(fov_degrees.max().item())
    if max_fov > MAX_FOV_DEGREES:
        raise ValueError(
            f"Scene {scene} FOV {max_fov:.6f} exceeds {MAX_FOV_DEGREES} degrees"
        )


def _validate_protocol_images(
    scene: str,
    images: Any,
    protocol_indices: tuple[int, ...],
) -> None:
    if not isinstance(images, (list, tuple)):
        raise ValueError(f"Scene {scene} images are not a list or tuple")
    if len(images) != EXPECTED_NUM_FRAMES:
        raise ValueError(
            f"Scene {scene} has {len(images)} images, expected {EXPECTED_NUM_FRAMES}"
        )

    for index in protocol_indices:
        encoded = images[index]
        if not isinstance(encoded, torch.Tensor):
            raise ValueError(f"Scene {scene} image {index} is not a tensor")
        try:
            raw = encoded.detach().cpu().contiguous().numpy().tobytes()
            with Image.open(BytesIO(raw)) as image:
                image.load()
                size = image.size
                channels = len(image.getbands())
        except Exception as exc:
            raise ValueError(
                f"Scene {scene} image {index} cannot be decoded by PIL: {exc}"
            ) from exc
        if size != EXPECTED_IMAGE_SIZE:
            raise ValueError(
                f"Scene {scene} image {index} is {size[0]}x{size[1]}, expected "
                f"{EXPECTED_IMAGE_SIZE[0]}x{EXPECTED_IMAGE_SIZE[1]}"
            )
        if channels != 3:
            raise ValueError(
                f"Scene {scene} image {index} has {channels} channels, expected 3"
            )


def _validate_example(
    example: dict[str, Any],
    protocol_indices: tuple[int, ...],
) -> None:
    scene = str(example.get("key"))
    if scene in KNOWN_BAD_SCENES:
        raise ValueError(f"Scene {scene} is on the known-bad exclusion list")
    if "images" not in example or "cameras" not in example:
        raise ValueError(f"Scene {scene} is missing images or cameras")
    if len(example["images"]) != EXPECTED_NUM_FRAMES:
        raise ValueError(
            f"Scene {scene} has {len(example['images'])} images, expected "
            f"{EXPECTED_NUM_FRAMES}"
        )
    _validate_camera_geometry(scene, example["cameras"])
    _validate_protocol_images(scene, example["images"], protocol_indices)


def discover_exact_length_scenes(dataset_root: Path) -> dict[str, Path]:
    """Return all 279-frame scenes in stable chunk and in-chunk traversal order."""
    test_root = dataset_root / "test"
    chunk_paths = sorted(test_root.glob("*.torch"))
    if not chunk_paths:
        raise FileNotFoundError(f"No RE10K test chunks found under {test_root}")

    candidates: dict[str, Path] = {}
    for chunk_path in chunk_paths:
        for example in _load_chunk(chunk_path):
            scene = str(example["key"])
            num_images = len(example["images"])
            cameras = example["cameras"]
            num_cameras = int(cameras.shape[0]) if hasattr(cameras, "shape") else -1
            if num_images != num_cameras:
                raise ValueError(
                    f"Scene {scene} has {num_images} images but {num_cameras} cameras"
                )
            if num_images != EXPECTED_NUM_FRAMES:
                continue
            if scene in candidates:
                raise ValueError(f"Duplicate RE10K test scene key: {scene}")
            candidates[scene] = chunk_path
    return candidates


def discover_valid_scenes(
    dataset_root: Path,
    num_scenes: int,
) -> dict[str, Path]:
    """Find stable scenes valid for every supported large-context protocol."""
    if num_scenes <= 0:
        raise ValueError("num_scenes must be positive")
    test_root = dataset_root / "test"
    chunk_paths = sorted(test_root.glob("*.torch"))
    if not chunk_paths:
        raise FileNotFoundError(f"No RE10K test chunks found under {test_root}")
    chunk_index = _load_chunk_index(dataset_root)
    all_protocol_indices = tuple(
        sorted(
            set(TARGET_INDICES).union(
                *(
                    set(context_indices(count))
                    for count in SUPPORTED_CONTEXT_VIEW_COUNTS
                )
            )
        )
    )

    valid: dict[str, Path] = {}
    seen: set[str] = set()
    rejected: Counter[str] = Counter()
    for chunk_path in chunk_paths:
        for example in _load_chunk(chunk_path):
            scene = str(example.get("key"))
            if scene in seen:
                raise ValueError(f"Duplicate RE10K test scene key: {scene}")
            seen.add(scene)
            if chunk_index.get(scene) != chunk_path.name:
                raise ValueError(
                    f"Scene {scene} is stored in {chunk_path.name}, but index.json "
                    f"points to {chunk_index.get(scene)!r}"
                )
            try:
                _validate_example(example, all_protocol_indices)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            valid[scene] = chunk_path
            if len(valid) == num_scenes:
                summary = "; ".join(
                    f"{count}x {reason}" for reason, count in rejected.most_common(5)
                )
                print(
                    f"Selected {num_scenes} strict scenes after scanning "
                    f"{len(seen)} scenes"
                    + (f"; rejected: {summary}" if summary else "")
                )
                return valid

    raise ValueError(
        f"Only found {len(valid)} strict scenes after scanning {len(seen)} scenes; "
        f"need {num_scenes}"
    )


def build_fixed_index(
    candidates: dict[str, Path],
    num_scenes: int = 50,
    num_context_views: int = 8,
) -> FixedIndex:
    if num_scenes <= 0:
        raise ValueError("num_scenes must be positive")
    if len(candidates) < num_scenes:
        raise ValueError(f"Only found {len(candidates)} scenes; need {num_scenes}")

    selected_scenes = list(candidates)[:num_scenes]
    contexts = list(context_indices(num_context_views))
    return {
        scene: {"context": contexts, "target": list(TARGET_INDICES)}
        for scene in sorted(selected_scenes)
    }


def _load_selected_examples(
    dataset_root: Path,
    scenes: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    chunk_index = _load_chunk_index(dataset_root)
    scenes_by_chunk: dict[str, set[str]] = {}
    for scene in scenes:
        try:
            chunk_name = chunk_index[scene]
        except KeyError as exc:
            raise ValueError(f"Scene {scene} is absent from test/index.json") from exc
        scenes_by_chunk.setdefault(chunk_name, set()).add(scene)

    selected: dict[str, dict[str, Any]] = {}
    selected_paths: dict[str, Path] = {}
    for chunk_name, expected_scenes in sorted(scenes_by_chunk.items()):
        chunk_path = dataset_root / "test" / chunk_name
        if not chunk_path.is_file():
            raise FileNotFoundError(f"Missing indexed RE10K chunk: {chunk_path}")
        for example in _load_chunk(chunk_path):
            scene = str(example["key"])
            if scene in expected_scenes:
                if scene in selected:
                    raise ValueError(f"Selected scene occurs more than once: {scene}")
                selected[scene] = example
                selected_paths[scene] = chunk_path

    missing = scenes - selected.keys()
    if missing:
        raise ValueError(f"Indexed scenes missing from chunks: {sorted(missing)}")
    return selected, selected_paths


def _validate_real_dataset_yield(
    index: FixedIndex,
    dataset_root: Path,
    selected_paths: dict[str, Path],
    num_context_views: int,
) -> None:
    """Run the real evaluation sampler and DatasetRE10k reader end to end."""
    with tempfile.TemporaryDirectory(prefix="re10k-large-context-") as temp_dir:
        index_path = Path(temp_dir) / "index.json"
        index_path.write_text(json.dumps(index))
        sampler_cfg = ViewSamplerEvaluationCfg(
            name="evaluation",
            index_path=index_path,
            num_context_views=num_context_views,
            enforce_strict_protocol=True,
        )
        sampler = ViewSamplerEvaluation(
            sampler_cfg,
            stage="test",
            is_overfitting=False,
            cameras_are_circular=False,
            step_tracker=None,
        )
        dataset_cfg = DatasetRE10kCfg(
            image_shape=[180, 320],
            background_color=[0.0, 0.0, 0.0],
            cameras_are_circular=False,
            overfit_to_scene=None,
            view_sampler=sampler_cfg,
            name="re10k",
            roots=[dataset_root],
            baseline_epsilon=1e-3,
            max_fov=MAX_FOV_DEGREES,
            make_baseline_1=False,
            augment=False,
            test_len=-1,
            test_chunk_interval=1,
            skip_bad_shape=True,
            near=-1.0,
            far=-1.0,
            baseline_scale_bounds=True,
            shuffle_val=False,
            train_times_per_scene=1,
            highres=False,
            use_index_to_load_chunk=False,
        )
        dataset = DatasetRE10k(dataset_cfg, "test", sampler)
        dataset.chunks = sorted(set(selected_paths.values()))

        yielded: dict[str, int] = {}
        for example in dataset:
            scene = example["scene"]
            yielded[scene] = yielded.get(scene, 0) + 1
            expected = index[scene]
            if example["context"]["index"].tolist() != expected["context"]:
                raise ValueError(f"DatasetRE10k changed context indices for {scene}")
            if example["target"]["index"].tolist() != expected["target"]:
                raise ValueError(f"DatasetRE10k changed target indices for {scene}")
            if tuple(example["context"]["image"].shape) != (
                num_context_views,
                3,
                180,
                320,
            ):
                raise ValueError(
                    f"DatasetRE10k produced invalid context shape for {scene}: "
                    f"{tuple(example['context']['image'].shape)}"
                )
            if tuple(example["target"]["image"].shape) != (8, 3, 180, 320):
                raise ValueError(
                    f"DatasetRE10k produced invalid target shape for {scene}: "
                    f"{tuple(example['target']['image'].shape)}"
                )
            for view_group in ("context", "target"):
                if not torch.isfinite(example[view_group]["extrinsics"]).all():
                    raise ValueError(
                        f"DatasetRE10k produced non-finite {view_group} poses"
                    )
                if not torch.isfinite(example[view_group]["intrinsics"]).all():
                    raise ValueError(
                        f"DatasetRE10k produced non-finite {view_group} intrinsics"
                    )

    if set(yielded) != set(index):
        missing = sorted(set(index) - set(yielded))
        unexpected = sorted(set(yielded) - set(index))
        raise ValueError(
            f"DatasetRE10k did not yield the exact fixed index; missing={missing}, "
            f"unexpected={unexpected}"
        )
    duplicates = {scene: count for scene, count in yielded.items() if count != 1}
    if duplicates:
        raise ValueError(f"DatasetRE10k yielded duplicate scenes: {duplicates}")
    if len(yielded) != len(index):
        raise ValueError(
            f"DatasetRE10k yielded {len(yielded)} scenes, expected {len(index)}"
        )
    print(
        f"DatasetRE10k/evaluation yielded exactly {len(yielded)} usable "
        f"{num_context_views}-context scenes"
    )


def validate_fixed_index(
    index: FixedIndex,
    dataset_root: Path,
    expected_num_scenes: int | None = 50,
    num_context_views: int | None = None,
) -> None:
    if expected_num_scenes is not None and len(index) != expected_num_scenes:
        raise ValueError(f"Expected {expected_num_scenes} scenes, found {len(index)}")
    if not index:
        raise ValueError("Fixed index is empty")
    if list(index) != sorted(index):
        raise ValueError("Scene keys must be sorted for deterministic serialization")

    inferred_context_views = len(next(iter(index.values()))["context"])
    if num_context_views is None:
        num_context_views = inferred_context_views
    if inferred_context_views != num_context_views:
        raise ValueError(
            f"Index has {inferred_context_views} context views, expected "
            f"{num_context_views}"
        )
    expected_context = list(context_indices(num_context_views))
    expected_target = list(TARGET_INDICES)
    for scene, entry in index.items():
        if set(entry) != {"context", "target"}:
            raise ValueError(f"Scene {scene} has invalid index fields: {sorted(entry)}")
        if entry["context"] != expected_context:
            raise ValueError(f"Scene {scene} does not use the fixed context protocol")
        if entry["target"] != expected_target:
            raise ValueError(f"Scene {scene} does not use the fixed target protocol")
        context = entry["context"]
        target = entry["target"]
        if len(context) != num_context_views or len(set(context)) != num_context_views:
            raise ValueError(
                f"Scene {scene} must have {num_context_views} unique context indices"
            )
        if len(target) != 8 or len(set(target)) != 8:
            raise ValueError(f"Scene {scene} must have 8 unique target indices")
        if set(context) & set(target):
            raise ValueError(
                f"Scene {scene} has overlapping context and target indices"
            )
        if context[0] != 0 or context[-1] != EXPECTED_NUM_FRAMES - 1:
            raise ValueError(f"Scene {scene} does not span physical gap 278")
        if min(context + target) < 0 or max(context + target) >= EXPECTED_NUM_FRAMES:
            raise ValueError(f"Scene {scene} contains an out-of-range index")

    examples, selected_paths = _load_selected_examples(dataset_root, set(index))
    protocol_indices = tuple(sorted(set(expected_context + expected_target)))
    for scene in sorted(examples):
        _validate_example(examples[scene], protocol_indices)
    _validate_real_dataset_yield(
        index,
        dataset_root,
        selected_paths,
        num_context_views,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_fixed_index(
    dataset_root: Path,
    output_path: Path,
    num_scenes: int = 50,
    num_context_views: int = 8,
) -> FixedIndex:
    candidates = discover_valid_scenes(dataset_root, num_scenes)
    index = build_fixed_index(candidates, num_scenes, num_context_views)
    validate_fixed_index(
        index,
        dataset_root,
        expected_num_scenes=num_scenes,
        num_context_views=num_context_views,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(index, indent=2) + "\n")
    print(f"Wrote {len(index)} scenes to {output_path}; sha256={_sha256(output_path)}")
    return index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("datasets/re10k"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("assets/re10k_evaluation"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        help="Override the output path; only valid for one context-view count.",
    )
    parser.add_argument(
        "--num-context-views",
        type=int,
        nargs="+",
        choices=SUPPORTED_CONTEXT_VIEW_COUNTS,
        default=list(SUPPORTED_CONTEXT_VIEW_COUNTS),
    )
    parser.add_argument("--num-scenes", type=int, default=50)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Strictly validate existing indices without modifying them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context_counts = tuple(dict.fromkeys(args.num_context_views))
    if args.output_path is not None and len(context_counts) != 1:
        raise ValueError("--output-path requires exactly one --num-context-views value")

    output_paths = {
        count: (
            args.output_path
            if args.output_path is not None
            else standard_output_path(args.output_dir, count)
        )
        for count in context_counts
    }
    if args.validate_only:
        for count, output_path in output_paths.items():
            before_hash = _sha256(output_path)
            index = json.loads(output_path.read_text())
            validate_fixed_index(
                index,
                args.dataset_root,
                expected_num_scenes=args.num_scenes,
                num_context_views=count,
            )
            after_hash = _sha256(output_path)
            if before_hash != after_hash:
                raise RuntimeError(f"Validate-only modified {output_path}")
            print(
                f"Validated {len(index)} scenes in {output_path}; "
                f"sha256={after_hash}; unchanged=true"
            )
        return

    candidates = discover_valid_scenes(args.dataset_root, args.num_scenes)
    pending: dict[int, FixedIndex] = {}
    for count in context_counts:
        index = build_fixed_index(candidates, args.num_scenes, count)
        validate_fixed_index(
            index,
            args.dataset_root,
            expected_num_scenes=args.num_scenes,
            num_context_views=count,
        )
        pending[count] = index

    for count, index in pending.items():
        output_path = output_paths[count]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(index, indent=2) + "\n")
        print(
            f"Wrote {len(index)} scenes to {output_path}; "
            f"sha256={_sha256(output_path)}"
        )


if __name__ == "__main__":
    main()
