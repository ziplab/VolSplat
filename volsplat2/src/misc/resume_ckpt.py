import re
from pathlib import Path


_STEP_PATTERN = re.compile(r"(?:^|-)step_(\d+)(?:-v\d+)?\.ckpt$")


def extract_step(file_name: str) -> int:
    match = _STEP_PATTERN.search(file_name)
    if match is None:
        raise ValueError(f"Cannot parse training step from checkpoint {file_name!r}")
    return int(match.group(1))


def find_latest_ckpt(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    ckpt_files = [
        path
        for path in ckpt_dir.iterdir()
        if path.is_file() and _STEP_PATTERN.search(path.name)
    ]

    if not ckpt_files:
        raise ValueError(f"No .ckpt files found in {ckpt_dir}.")
    return max(
        ckpt_files,
        key=lambda path: (extract_step(path.name), path.stat().st_mtime_ns),
    )


def resolve_pinned_resume_ckpt(ckpt_dir, pinned_checkpoint: str | Path):
    """Resolve a supervisor-selected checkpoint without searching a second time."""

    ckpt_dir = Path(ckpt_dir).resolve(strict=True)
    pinned_checkpoint = Path(pinned_checkpoint)
    if not pinned_checkpoint.is_absolute():
        raise ValueError(
            "Pinned resume checkpoint must be an absolute path: "
            f"{pinned_checkpoint}"
        )
    resolved = pinned_checkpoint.resolve(strict=True)
    if resolved.parent != ckpt_dir:
        raise ValueError(
            "Pinned resume checkpoint must be directly inside the run checkpoint "
            f"directory {ckpt_dir}: {resolved}"
        )
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise ValueError(f"Pinned resume checkpoint is missing or empty: {resolved}")
    extract_step(resolved.name)
    return resolved
