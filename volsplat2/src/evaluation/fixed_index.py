import copy
import re
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence


DEFAULT_FIXED_EVAL_INDEX_PATHS = {
    "re10k": "assets/re10k_evaluation/re10k_ctx_6v_tgt_8v_n50.json",
    "dl3dv": "assets/dl3dv_evaluation/dl3dv_ctx_6v_tgt_8v_n50.json",
    "acid": "assets/acid_evaluation/acid_ctx_6v_tgt_8v_n50.json",
    "scannet": "assets/scannet_evaluation/scannet_index.json",
}


def resolve_fixed_eval_index_path(
    dataset_name: str,
    override: str | Path | None,
) -> str:
    """Resolve the fixed-evaluation index while preserving legacy defaults."""
    if override is not None:
        return str(override)

    try:
        return DEFAULT_FIXED_EVAL_INDEX_PATHS[dataset_name]
    except KeyError as exc:
        raise ValueError(
            f"No fixed evaluation index is configured for {dataset_name!r}"
        ) from exc


def configure_fixed_eval_dataset(
    eval_cfg: MutableMapping[str, Any],
    index_path: str | Path,
    enforce_strict_protocol: bool,
    image_shape: Sequence[int] | None = None,
    num_target_views: int | None = None,
    num_context_views: int | None = None,
) -> None:
    """Configure a fixed evaluation copy without changing the training dataset."""
    dataset_cfg = eval_cfg["dataset"]
    training_sampler_cfg = dataset_cfg["view_sampler"]
    if num_context_views is None:
        num_context_views = int(training_sampler_cfg["num_context_views"])
    else:
        num_context_views = int(num_context_views)
    if num_context_views <= 0:
        raise ValueError("Fixed evaluation requires a positive context-view count")

    sampler_cfg: dict[str, Any] = {
        "name": "evaluation",
        "index_path": str(index_path),
        "num_context_views": num_context_views,
        "enforce_strict_protocol": bool(enforce_strict_protocol),
    }
    if num_target_views is not None:
        if num_target_views <= 0:
            raise ValueError("Fixed evaluation target-view count must be positive")
        sampler_cfg["num_target_views"] = int(num_target_views)
    dataset_cfg["view_sampler"] = sampler_cfg

    if image_shape is None:
        return
    shape = [int(value) for value in image_shape]
    if len(shape) != 2 or any(value <= 0 for value in shape):
        raise ValueError(
            f"Fixed evaluation image_shape must be [height, width], got {shape}"
        )
    dataset_cfg["image_shape"] = shape
    dataset_cfg["target_image_shape"] = shape
    # Runtime context/resolution scheduling is a training-only concern. Removing
    # it from this copied config also avoids the first-bucket shape constraint.
    if "resolution_context_schedule" in dataset_cfg:
        dataset_cfg["resolution_context_schedule"] = None


def configure_fixed_eval_sweep(
    cfg: MutableMapping[str, Any],
    protocols: Sequence[Mapping[str, Any]],
) -> list[tuple[str, MutableMapping[str, Any]]]:
    """Build independent fixed-evaluation configs from one training config.

    The returned configs are deep copies. This keeps the runtime training sampler and
    its random context curriculum untouched while allowing validation to use several
    deterministic protocols. The single-protocol helper above remains the legacy path.
    """
    configured: list[tuple[str, MutableMapping[str, Any]]] = []
    seen_tags: set[str] = set()
    for protocol in protocols:
        tag = str(protocol["tag"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError(
                "Fixed evaluation tags may contain only letters, digits, '_' and '-': "
                f"{tag!r}"
            )
        if tag in seen_tags:
            raise ValueError(f"Duplicate fixed evaluation tag: {tag!r}")
        seen_tags.add(tag)

        eval_cfg = copy.deepcopy(cfg)
        configure_fixed_eval_dataset(
            eval_cfg,
            protocol["index_path"],
            bool(protocol.get("enforce_strict_protocol", True)),
            protocol["image_shape"],
            int(protocol["num_target_views"]),
            int(protocol["num_context_views"]),
        )
        configured.append((tag, eval_cfg))

    if not configured:
        raise ValueError("fixed_eval_protocols must contain at least one protocol")
    return configured
