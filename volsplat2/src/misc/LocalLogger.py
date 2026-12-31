import errno
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Optional

import numpy as np
import torch
from PIL import Image
from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only

LOG_PATH = Path("outputs/local")
LOGGER = logging.getLogger(__name__)


def _available_errnos(*names: str) -> frozenset[int]:
    return frozenset(
        value
        for name in names
        if (value := getattr(errno, name, None)) is not None
    )


# network filesystem can surface a temporarily unavailable namenode/datanode or stale file
# handle through any of these errno values.  Capacity and permission failures are
# deliberately excluded: retrying those only hides an actionable failure.
_TRANSIENT_IO_ERRNOS = _available_errnos(
    "EIO",
    "ESTALE",
    "EINTR",
    "ETIMEDOUT",
    "EBUSY",
    "EAGAIN",
    "EWOULDBLOCK",
    "ECONNABORTED",
    "ECONNRESET",
    "ENETDOWN",
    "ENETRESET",
    "ENETUNREACH",
    "EHOSTDOWN",
    "EHOSTUNREACH",
)


class LocalLoggerWriteError(RuntimeError):
    """Raised after a local logger record cannot be durably committed."""


@dataclass
class _AppendState:
    # The offset is captured once per logical record and retained across retries.
    # This is what makes recovery from an uncertain/partial append idempotent.
    start_offset: Optional[int] = None


class LocalLogger(Logger):
    def __init__(
        self,
        log_path: Path = LOG_PATH,
        *,
        step_override: Optional[int] = None,
        io_max_attempts: Optional[int] = None,
        io_retry_initial_delay_seconds: Optional[float] = None,
        io_retry_backoff_multiplier: Optional[float] = None,
        io_retry_max_delay_seconds: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.log_path = Path(log_path)
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.io_max_attempts = self._env_or_value(
            io_max_attempts,
            "LOCAL_LOGGER_IO_MAX_ATTEMPTS",
            60,
            int,
        )
        self.io_retry_initial_delay_seconds = self._env_or_value(
            io_retry_initial_delay_seconds,
            "LOCAL_LOGGER_IO_RETRY_INITIAL_DELAY_SECONDS",
            0.25,
            float,
        )
        self.io_retry_backoff_multiplier = self._env_or_value(
            io_retry_backoff_multiplier,
            "LOCAL_LOGGER_IO_RETRY_BACKOFF_MULTIPLIER",
            1.5,
            float,
        )
        self.io_retry_max_delay_seconds = self._env_or_value(
            io_retry_max_delay_seconds,
            "LOCAL_LOGGER_IO_RETRY_MAX_DELAY_SECONDS",
            5.0,
            float,
        )
        if self.io_max_attempts < 1:
            raise ValueError("io_max_attempts must be at least 1")
        if self.io_retry_initial_delay_seconds < 0:
            raise ValueError("io_retry_initial_delay_seconds must be non-negative")
        if self.io_retry_backoff_multiplier < 1:
            raise ValueError("io_retry_backoff_multiplier must be at least 1")
        if self.io_retry_max_delay_seconds < 0:
            raise ValueError("io_retry_max_delay_seconds must be non-negative")
        self.experiment = None
        # (key, step) -> how many artifacts of that key this step has written.
        self._artifact_counts: dict[tuple[str, int], int] = {}
        # WHAT `step_override` IS FOR, AND WHY IT IS NOT A CONVENIENCE.
        #
        # An offline visualisation pass (`mode=val`) restores a checkpoint's
        # weights and runs the validation loop.  Lightning restores the fit
        # loop's counters only for a fitting run, so `global_step` inside that
        # pass is 0 no matter which checkpoint was loaded, and every artifact
        # would be filed under `step_000000`.  A step-7000 checkpoint's renders
        # labelled step 0 is a wrong number written into a filename, which is
        # worse than no picture: it survives, gets looked at, and gets compared
        # against another arm's real step 0.
        #
        # So the caller that knows which step it is loading says so once, here,
        # rather than every writer guessing.  `None` is the training path and
        # keeps the module's own `global_step` exactly as before.
        self.step_override = None if step_override is None else int(step_override)

    @staticmethod
    def _env_or_value(value, env_name: str, default, value_type):
        if value is not None:
            return value_type(value)
        return value_type(os.environ.get(env_name, default))

    def _resolve_step(self, step: Any) -> int:
        """The step an artifact is filed under.

        With no override this is exactly the caller's step, so the training
        path is unchanged.  With one, the override wins over every caller
        unconditionally -- including a caller that passes a perfectly good
        looking 0 -- because under `mode=val` the 0 is the wrong number and the
        override is the only place the right one is known.
        """
        if self.step_override is not None:
            return self.step_override
        return int(step)

    @property
    def name(self):
        return "LocalLogger"

    @property
    def version(self):
        return 0

    @property
    def save_dir(self):
        return str(self.log_path)

    @property
    def log_dir(self):
        return str(self.log_path)

    @rank_zero_only
    def log_hyperparams(self, params):
        with (self.log_path / "hparams.json").open("w") as handle:
            json.dump(params, handle, indent=2, default=str)

    @rank_zero_only
    def log_metrics(self, metrics, step):
        payload = {"step": self._resolve_step(metrics.get("info/global_step", step))}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().item()
            elif isinstance(value, np.generic):
                value = value.item()
            payload[key] = value
        line = (json.dumps(payload, default=str) + "\n").encode("utf-8")
        self._append_jsonl(self.log_path / "metrics.jsonl", line)

    def _append_jsonl(self, path: Path, line: bytes) -> None:
        """Durably append one line, recovering partial/uncertain FUSE writes.

        The handle is unbuffered, so a failed close cannot flush a second copy.
        After any retryable failure we inspect bytes at the original EOF and
        either accept an already-complete line or append only its missing suffix.
        No truncation is used because truncate support varies across network filesystems.
        """
        if not line.endswith(b"\n") or b"\n" in line[:-1]:
            raise ValueError("JSONL payload must contain exactly one complete line")

        state = _AppendState()
        delay = min(
            self.io_retry_initial_delay_seconds,
            self.io_retry_max_delay_seconds,
        )
        last_error: Optional[OSError] = None

        for attempt in range(1, self.io_max_attempts + 1):
            try:
                self._append_jsonl_attempt(path, line, state)
                return
            except OSError as exc:
                last_error = exc
                retryable = exc.errno in _TRANSIENT_IO_ERRNOS
                if not retryable or attempt == self.io_max_attempts:
                    kind = "non-retryable" if not retryable else "persistent"
                    raise LocalLoggerWriteError(
                        f"{kind} I/O failure committing one JSONL record to "
                        f"{path} after {attempt} attempt(s): errno={exc.errno} "
                        f"({exc.strerror or exc})"
                    ) from exc

                if attempt == 1 or attempt % 10 == 0:
                    LOGGER.warning(
                        "Transient LocalLogger I/O failure for %s "
                        "(attempt %d/%d, errno=%s); retrying in %.3fs",
                        path,
                        attempt,
                        self.io_max_attempts,
                        exc.errno,
                        delay,
                    )
                time.sleep(delay)
                delay = min(
                    self.io_retry_max_delay_seconds,
                    delay * self.io_retry_backoff_multiplier,
                )

        # The bounded loop always returns or raises.  Keep an explicit guard so a
        # future refactor cannot silently lose a metric.
        raise LocalLoggerWriteError(
            f"failed committing one JSONL record to {path}: {last_error}"
        )

    def _append_jsonl_attempt(
        self,
        path: Path,
        line: bytes,
        state: _AppendState,
    ) -> None:
        if state.start_offset is None:
            with self._open_metric_file(path, "ab") as handle:
                state.start_offset = handle.seek(0, os.SEEK_END)
            suffix = b""
        else:
            suffix = self._read_metric_suffix(path, state.start_offset, len(line) + 1)

        # An earlier write/flush/fsync may have succeeded before reporting EIO.
        # Seeing the complete record at its transaction offset is a commit, even
        # if a later writer has appended more records after it.
        if suffix.startswith(line):
            with self._open_metric_file(path, "ab") as handle:
                self._flush_metric_file(handle)
                self._fsync_metric_file(handle)
            return

        if not line.startswith(suffix):
            raise LocalLoggerWriteError(
                "metrics.jsonl changed incompatibly while recovering an append "
                f"at byte offset {state.start_offset}; refusing to duplicate or "
                "truncate records"
            )

        expected_end = state.start_offset + len(suffix)
        with self._open_metric_file(path, "ab") as handle:
            actual_end = handle.seek(0, os.SEEK_END)
            if actual_end != expected_end:
                # A stale read or concurrent append can become consistent after
                # reopening.  EBUSY routes this through the bounded retry policy.
                raise OSError(
                    errno.EBUSY,
                    f"metrics.jsonl EOF changed from {expected_end} to {actual_end}",
                )

            remaining = memoryview(line)[len(suffix):]
            while remaining:
                written = self._write_metric_file(handle, remaining)
                if written is None:
                    # Raw FileIO normally returns an int, but wrappers are allowed
                    # to follow BufferedIOBase and return None on success.
                    written = len(remaining)
                if written <= 0:
                    raise OSError(errno.EIO, "zero-byte metrics.jsonl write")
                remaining = remaining[written:]
            self._flush_metric_file(handle)
            self._fsync_metric_file(handle)

    def _open_metric_file(self, path: Path, mode: str) -> BinaryIO:
        # buffering=0 prevents a failed close from replaying buffered payload.
        return path.open(mode, buffering=0)

    def _read_metric_suffix(self, path: Path, offset: int, limit: int) -> bytes:
        with self._open_metric_file(path, "rb") as handle:
            handle.seek(offset)
            chunks = []
            remaining = limit
            while remaining:
                chunk = handle.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)

    @staticmethod
    def _write_metric_file(handle: BinaryIO, payload: memoryview) -> Optional[int]:
        return handle.write(payload)

    @staticmethod
    def _flush_metric_file(handle: BinaryIO) -> None:
        handle.flush()

    @staticmethod
    def _fsync_metric_file(handle: BinaryIO) -> None:
        os.fsync(handle.fileno())

    @staticmethod
    def _caption_slug(caption: Any, index: int) -> str:
        """A filesystem-safe fragment of a caption, or "" if there is none.

        Captions are usually scene ids, which is exactly what makes one
        validation image tellable from another; a few call sites pass a legend
        instead, so this only keeps a bounded, sanitised prefix.
        """
        if isinstance(caption, (list, tuple)):
            caption = caption[index] if index < len(caption) else None
        if caption is None:
            return ""
        kept = [
            character if (character.isalnum() or character in "-_") else "_"
            for character in str(caption)
        ]
        return "".join(kept).strip("_")[:48]

    def _artifact_path(
        self,
        key: str,
        step: int,
        caption: Any,
        index: int,
        suffix: str,
    ) -> Path:
        """Where one logged artifact goes, without colliding with the others.

        The old name was `{key}/{index}_{step}.png`, and `index` was the
        position within a single call's list -- always 0.  So every validation
        batch at one step wrote the same file and only the last one survived,
        which made "look at the renders" mean "look at one scene".  The counter
        here is per key and per step, so a validation pass leaves one file per
        scene, ordered as the loader served them.
        """
        ordinal = self._artifact_counts.get((key, step), 0)
        self._artifact_counts[(key, step)] = ordinal + 1
        slug = self._caption_slug(caption, index)
        stem = f"{ordinal:0>2}" if not slug else f"{ordinal:0>2}_{slug}"
        path = self.log_path / key / f"step_{step:0>6}" / f"{stem}{suffix}"
        path.parent.mkdir(exist_ok=True, parents=True)
        return path

    @rank_zero_only
    def log_image(
        self,
        key: str,
        images: list[Any],
        step: Optional[int] = None,
        caption: Any = None,
        **kwargs,
    ):
        # The function signature is the same as the wandb logger's, but the step is
        # actually required.
        assert step is not None
        resolved = self._resolve_step(step)
        for index, image in enumerate(images):
            path = self._artifact_path(key, resolved, caption, index, ".png")
            if isinstance(image, torch.Tensor):
                Image.fromarray(image.permute(1, 2, 0).numpy().astype(np.uint8)).save(path)
            else:
                Image.fromarray(image).save(path)

    @rank_zero_only
    def log_video(
        self,
        key: str,
        videos: list[Any],
        step: Optional[int] = None,
        caption: Any = None,
        fps: int = 30,
        **kwargs,
    ):
        """Write one mp4 per video, next to the images of the same step.

        Every caller of this used to hand its frames to wandb, which is
        disabled here, so the videos were rendered and then dropped on the
        floor.  Frames arrive as uint8, either [frame, channel, h, w] or
        [frame, h, w, channel].
        """
        assert step is not None
        from .image_io import write_video_frames

        resolved = self._resolve_step(step)
        for index, video in enumerate(videos):
            if isinstance(video, torch.Tensor):
                video = video.detach().cpu().numpy()
            video = np.asarray(video)
            if video.ndim != 4:
                raise ValueError(
                    f"a video must be 4-dimensional, got shape {video.shape}"
                )
            if video.shape[1] in (1, 3, 4) and video.shape[-1] not in (1, 3, 4):
                video = np.transpose(video, (0, 2, 3, 1))
            if video.dtype != np.uint8:
                video = np.clip(video, 0, 255).astype(np.uint8)
            path = self._artifact_path(key, resolved, caption, index, ".mp4")
            write_video_frames(list(video), path, fps=fps)
