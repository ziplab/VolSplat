"""Where a training step's 2.4 seconds go, measured on the real launcher.

Report section 20.90.  The user asked for one training step to be profiled on a
card and then made faster.  The trap in that request is that the obvious way to
answer it -- a standalone script that rebuilds the model and times a forward --
measures a step this project never runs: no DDP, no dataloader, no checkpoint
writer, and whatever the rebuild got wrong about the recipe.  So this profiles
the launcher itself.  `scripts/run_vggt_omega_dl3dv_*.sh` is unchanged, the
config is unchanged to the byte, and the whole thing is inert unless
``VOLSPLAT_STEP_PROFILE_STEPS`` is set in the environment.  That last point is
not politeness: `config_resolved.yaml` is compared for identity against a
sealed run, so a profiling knob that lived in the config would make the
profiled run a different run.

WHAT IT SEPARATES, AND WHY THOSE BOUNDARIES.

  data          the host stall between one step ending and the next starting.
                This is the only phase measured on the clock rather than on the
                device, because it is the only one that is genuinely the host
                waiting.  `num_workers: 1` over an network filesystem mount, up to 32
                context plus 16 target images at 512x960 per sample, is the
                first suspect and this is the number that convicts or clears it.
  frontend      the frozen 1B VGGT-Omega, summed over its calls in the step.
                Summed, not timed once, because JP calls it a second time per
                step and that cost has to appear somewhere honest.
  encoder_rest  the encoder minus the frontend: voxelisation, the heads, the
                Gaussian adapter.  This is the only phase that contains
                trainable parameters, so it is also the only phase where a
                speed-up can change the arm.
  render        gsplat, summed over its calls (the intermediate-depth branch
                calls it with a doubled batch).
  loss          from the last render to the start of backward.
  backward      including DDP's gradient all-reduce, which overlaps with it and
                cannot be separated from rank 0 without breaking the overlap.
  optimizer     from the optimizer-step hook to the end of the batch, i.e. the
                step itself plus Lightning's own bookkeeping and the logging
                writes.

Six of the seven phases are device time from CUDA events, so they do not sum to
anything by construction: the remainder is host-bound time, and it is reported
as `unaccounted` rather than hidden by normalising the parts to 100%.

WHAT A PHASE IS A SHARE *OF*, AND WHY IT IS NOT `wall_ms`.  `data` is the gap
*between* two steps, so it lies outside the window `wall_ms` measures (batch
start to batch end).  The quantity every phase is a share of is therefore the
step-to-step period, `period_ms = data + wall_ms`, which is exactly the interval
between consecutive `on_train_batch_end` calls and so covers the clock with no
gap and no overlap.  Under that denominator section 20.90.2's own arithmetic
holds exactly -- the seven phases plus `unaccounted` sum to the period -- and
`unaccounted` is non-negative.

  This was wrong in the first run of this instrument (2026-08-13, report section
  20.140).  `unaccounted` was computed as `wall_ms - sum(phases)`, which
  subtracts `data` from a window `data` is not inside, so it was structurally
  negative by exactly `data` and the shares summed to well past 100%.  The
  archived JSONL keeps every raw part, so that run is recoverable term by term:
  `period_ms = data + wall_ms` and `unaccounted_fixed = unaccounted_recorded +
  data`.  Nothing else about that run changes.

WHAT IT IS NOT.  Not a benchmark of the arm and not a quality claim.  Nothing
here is admissible as a row under section 17.8.8.
"""

from __future__ import annotations

import functools
import json
import os
import statistics
import time
from pathlib import Path
from typing import Optional

import torch
from pytorch_lightning import Callback


STEPS_VARIABLE = "VOLSPLAT_STEP_PROFILE_STEPS"
WARMUP_VARIABLE = "VOLSPLAT_STEP_PROFILE_WARMUP"
PATH_VARIABLE = "VOLSPLAT_STEP_PROFILE_PATH"

# The phases, in the order a step visits them.  Written once here so the writer,
# the summary and the reader cannot drift apart.
PHASES = (
    "data",
    "frontend",
    "encoder_rest",
    "render",
    "loss",
    "backward",
    "optimizer",
)


class _Segment:
    """One start/end pair, on the device clock."""

    __slots__ = ("start", "end")

    def __init__(self) -> None:
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def milliseconds(self) -> float:
        return float(self.start.elapsed_time(self.end))


class StepPhaseProfiler(Callback):
    """Decompose each training step into `PHASES`, then write and summarise.

    Rank 0 only.  A straggler on another rank does not vanish -- it surfaces
    inside `backward` as all-reduce wait, which is where a reader should expect
    to find it and where a per-rank copy of this callback would have found it
    too, at the cost of eight writers on one FUSE mount.
    """

    def __init__(
        self,
        steps: int,
        warmup: int = 5,
        output_path: Optional[Path] = None,
    ) -> None:
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")
        if warmup < 0:
            raise ValueError(f"warmup must not be negative, got {warmup}")
        self.steps = steps
        self.warmup = warmup
        self.output_path = output_path
        self.records: list[dict] = []
        self._handles: list = []
        self._restore: list[tuple[object, str, object]] = []
        self._open: dict[str, _Segment] = {}
        self._closed: dict[str, list[_Segment]] = {}
        self._step_segment: Optional[_Segment] = None
        self._batch_start_host: Optional[float] = None
        self._previous_end_host: Optional[float] = None
        self._seen = 0
        self._active = False

    # -- instrumentation seams ---------------------------------------------

    def _begin(self, name: str) -> None:
        if not self._active:
            return
        segment = _Segment()
        segment.start.record()
        self._open[name] = segment

    def _finish(self, name: str) -> None:
        if not self._active:
            return
        segment = self._open.pop(name, None)
        if segment is None:
            return
        segment.end.record()
        self._closed.setdefault(name, []).append(segment)

    def _wrap_method(self, owner: object, name: str, phase: str) -> None:
        """Time a method that is called directly, so module hooks never fire.

        `training_step` calls `self.decoder.forward(...)`, not `self.decoder(...)`,
        and JP's joint pass calls `predict_cameras`, which is not `forward` at
        all.  Both would be invisible to `register_forward_hook`, and invisible
        is the one thing a profiler may not be.
        """

        original = getattr(owner, name, None)
        if original is None:
            return
        profiler = self

        @functools.wraps(original)
        def timed(*arguments, **keywords):
            profiler._begin(phase)
            try:
                return original(*arguments, **keywords)
            finally:
                profiler._finish(phase)

        setattr(owner, name, timed)
        self._restore.append((owner, name, original))

    def _attach(self, module: torch.nn.Module, phase: str) -> None:
        self._handles.append(
            module.register_forward_pre_hook(lambda *_: self._begin(phase))
        )
        self._handles.append(
            module.register_forward_hook(lambda *_: self._finish(phase))
        )

    def _detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for owner, name, original in reversed(self._restore):
            setattr(owner, name, original)
        self._restore.clear()

    # -- Lightning hooks ----------------------------------------------------

    def on_train_start(self, trainer, pl_module) -> None:
        if getattr(trainer, "global_rank", 0) != 0:
            return
        encoder = getattr(pl_module, "encoder", None)
        decoder = getattr(pl_module, "decoder", None)
        if encoder is None or decoder is None:
            raise RuntimeError(
                "the step profiler needs an encoder and a decoder on the module; "
                f"got {type(pl_module).__name__}"
            )
        self._attach(encoder, "encoder_total")
        # Loudly, not quietly.  A missing frontend attribute would leave
        # `frontend` at 0 ms and roll the whole 1B forward into
        # `encoder_rest` -- a plausible-looking table that says the frozen
        # frontend is free.  The one number this profile exists to produce is
        # not allowed to have a silent zero as a failure mode.
        frontend = getattr(encoder, "depth_predictor", None)
        if frontend is None:
            raise RuntimeError(
                "the step profiler could not find `encoder.depth_predictor`, so "
                "the frontend's time would be reported as zero; encoder is "
                f"{type(encoder).__name__}"
            )
        self._attach(frontend, "frontend")
        self._wrap_method(frontend, "predict_cameras", "frontend")
        self._wrap_method(decoder, "forward", "render")
        self._active = True
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_index) -> None:
        if not self._active:
            return
        self._open.clear()
        self._closed.clear()
        now = time.perf_counter()
        self._batch_start_host = now
        self._step_segment = _Segment()
        self._step_segment.start.record()

    def on_before_backward(self, trainer, pl_module, loss) -> None:
        if not self._active:
            return
        self._begin("backward")

    def on_after_backward(self, trainer, pl_module) -> None:
        self._finish("backward")

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        if not self._active:
            return
        self._begin("optimizer")

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_index
    ) -> None:
        if not self._active or self._step_segment is None:
            return
        self._finish("optimizer")
        self._step_segment.end.record()
        torch.cuda.synchronize()
        end_host = time.perf_counter()

        def total(name: str) -> float:
            return sum(segment.milliseconds() for segment in self._closed.get(name, ()))

        data = 0.0
        if self._previous_end_host is not None and self._batch_start_host is not None:
            data = (self._batch_start_host - self._previous_end_host) * 1000.0
        frontend = total("frontend")
        encoder_total = total("encoder_total")
        render = total("render")
        backward = total("backward")
        optimizer = total("optimizer")
        step = self._step_segment.milliseconds()
        wall = (end_host - (self._batch_start_host or end_host)) * 1000.0

        # Everything on the device between the end of the last render and the
        # start of backward: the losses, and the shims around them.
        loss = 0.0
        renders = self._closed.get("render", ())
        backwards = self._closed.get("backward", ())
        if renders and backwards:
            loss = max(0.0, float(renders[-1].end.elapsed_time(backwards[0].start)))

        record = {
            "step": int(getattr(trainer, "global_step", self._seen)),
            "batch_index": int(batch_index),
            "context_views": _context_views(batch),
            "target_views": _target_views(batch),
            "wall_ms": wall,
            "period_ms": data + wall,
            "step_gpu_ms": step,
            "data": data,
            "frontend": frontend,
            "encoder_rest": max(0.0, encoder_total - frontend),
            "render": render,
            "loss": loss,
            "backward": backward,
            "optimizer": optimizer,
            "frontend_calls": len(self._closed.get("frontend", ())),
            "render_calls": len(renders),
        }
        # Against the period, not the wall: `data` is not inside `wall_ms`.
        record["unaccounted"] = record["period_ms"] - sum(
            record[phase] for phase in PHASES
        )
        self._previous_end_host = end_host
        self._seen += 1
        if self._seen > self.warmup:
            self.records.append(record)
            if self.output_path is not None:
                with self.output_path.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
        if len(self.records) >= self.steps:
            self.summarise()
            self._detach()
            self._active = False
            trainer.should_stop = True

    def on_train_end(self, trainer, pl_module) -> None:
        if self._active:
            self.summarise()
            self._detach()
            self._active = False

    # -- reading ------------------------------------------------------------

    def summary(self) -> dict:
        """Median ms per phase, and each phase's share of the step-to-step period.

        `share` is against `period_ms`, which is the only denominator every
        phase is actually inside; `wall_ms` is reported beside it because a
        reader comparing this to the 2026-08-13 run needs both.  Section 20.90.4
        admits a phase as a candidate lever at a median share of 15%, so which
        denominator this is has to be stated rather than assumed.
        """

        if not self.records:
            return {}
        wall = statistics.median(record["wall_ms"] for record in self.records)
        period = statistics.median(
            record.get("period_ms", record["wall_ms"] + record["data"])
            for record in self.records
        )
        table = {
            phase: statistics.median(record[phase] for record in self.records)
            for phase in (*PHASES, "unaccounted")
        }
        return {
            "steps": len(self.records),
            "wall_ms": wall,
            "period_ms": period,
            "share_denominator": "period_ms",
            "phases": table,
            "share": {
                phase: (value / period if period > 0 else 0.0)
                for phase, value in table.items()
            },
        }

    def summarise(self) -> dict:
        summary = self.summary()
        if not summary:
            return summary
        print("\n=== step profile (report 20.90) ===")
        print(
            f"  {summary['steps']} steps, median period {summary['period_ms']:.1f} ms"
            f" (in-step wall {summary['wall_ms']:.1f} ms); shares are of the period"
        )
        for phase, value in summary["phases"].items():
            print(f"    {phase:<13} {value:8.1f} ms   {summary['share'][phase]:6.1%}")
        if self.output_path is not None:
            self.output_path.with_suffix(".summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(f"  written to {self.output_path}")
        return summary


def _context_views(batch) -> int:
    try:
        return int(batch["context"]["image"].shape[1])
    except Exception:  # noqa: BLE001 -- a profiler never breaks the run it reads
        return -1


def _target_views(batch) -> int:
    try:
        return int(batch["target"]["image"].shape[1])
    except Exception:  # noqa: BLE001
        return -1


def maybe_step_profiler(output_dir: Optional[Path] = None) -> Optional[Callback]:
    """The profiler if the environment asked for one, else nothing at all.

    Returning None rather than an inert callback is deliberate: an inert
    callback still appears in `trainer.callbacks`, and a sealed run's identity
    should not depend on whether someone once profiled it.
    """

    raw = os.environ.get(STEPS_VARIABLE)
    if not raw:
        return None
    steps = int(raw)
    warmup = int(os.environ.get(WARMUP_VARIABLE, "5"))
    path = os.environ.get(PATH_VARIABLE)
    if path:
        output_path = Path(path)
    elif output_dir is not None:
        output_path = Path(output_dir) / "step_profile.jsonl"
    else:
        output_path = None
    return StepPhaseProfiler(steps=steps, warmup=warmup, output_path=output_path)
