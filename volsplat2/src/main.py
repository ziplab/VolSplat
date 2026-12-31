import gc
import os
from pathlib import Path
import warnings
import copy
from datetime import timedelta

import hydra
import torch
from colorama import Fore
from jaxtyping import install_import_hook
from omegaconf import DictConfig, OmegaConf

import random
import numpy as np

import sys
# Exclude conflicting paths


from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
)

from pytorch_lightning.plugins.environments import LightningEnvironment
from pytorch_lightning.strategies import DDPStrategy

# Configure beartype and jaxtyping.
with install_import_hook(
    ("src",),
    ("beartype", "beartype"),
):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.evaluation.fixed_index import (
        configure_fixed_eval_dataset,
        configure_fixed_eval_sweep,
        resolve_fixed_eval_index_path,
    )
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.misc.LocalLogger import LocalLogger
    from src.misc.one_shot_checkpoint import (
        OneShotStepCheckpoint,
        RankLocalResumeState,
    )
    from src.misc.step_profiler import maybe_step_profiler
    from src.misc.step_tracker import StepTracker
    from src.misc.wandb_tools import update_checkpoint_path
    from src.misc.resume_ckpt import extract_step, resolve_pinned_resume_ckpt
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


def resolve_val_step(load) -> int:
    """The step an offline visualisation pass files its artifacts under.

    `trainer.validate` restores weights and nothing else.  Lightning calls
    `restore_training_state` only when `state.fn == FITTING`, so `global_step`
    inside a validate is 0 no matter which checkpoint was handed to it, and
    every render, depth map and video would land in `step_000000`.  A
    step-7000 checkpoint's pictures labelled step 0 is a wrong number written
    into a path that outlives the run, gets looked at, and gets put beside
    another arm's real step 0.

    The checkpoint's own filename already carries the step, so that is where it
    is read from.  A filename without one is refused rather than defaulted:
    silently filing pictures under a step nobody chose is the failure this
    exists to prevent.
    """

    if not load:
        raise RuntimeError(
            "mode=val needs checkpointing.load set to the checkpoint whose "
            "renders, depth maps and video are wanted"
        )
    name = Path(str(load)).name
    try:
        return extract_step(name)
    except ValueError as exc:
        raise RuntimeError(
            "mode=val needs a checkpoint whose filename carries its step "
            f"(…step_<N>.ckpt), so the artifacts can be labelled: {load}"
        ) from exc


def refuse_val_output_over_a_run(output_dir: Path) -> None:
    """Keep an offline visualisation pass out of a real run's directory.

    The pass writes into `local_logs/` and Lightning still builds a
    `ModelCheckpoint` pointed at `checkpoints/`.  Pointed at an arm's own
    directory that is a write into a live or finished run, which the standing
    instruction to keep the MSE-only arm intact forbids.  `config_resolved.yaml`
    already refuses a *changed* configuration; this refuses the case where it
    happens to match.
    """

    checkpoints = output_dir / "checkpoints"
    if checkpoints.is_dir() and any(checkpoints.glob("*.ckpt")):
        raise RuntimeError(
            "mode=val refuses to run inside a directory that holds a run's "
            f"checkpoints: {output_dir}. Point output_dir at a scratch "
            "directory; the checkpoint to visualise is chosen with "
            "checkpointing.load."
        )


def _set_global_seed(seed):
    """Set global random seed for Python and NumPy"""
    random.seed(seed)
    np.random.seed(seed)
    # Note: PyTorch seed is not set here because it needs to be set separately per process
    print(f"Global Python/NumPy seed set to: {seed}")


class PeriodicGarbageCollection(Callback):
    """Collect Python's reference cycles on a fixed step, not whenever.

    DA3 does this (`training.gc_interval` in `run_da3_gs.py`): `gc.disable()`
    before the loop, `gc.collect()` every N steps.  The generational collector
    triggers on an allocation count, not on time, so on a graph this size it
    fires at an unpredictable point inside a step -- and at a different point on
    each of the eight ranks.  Every rank then waits for the slowest at the next
    collective, so a pause that costs one rank a moment costs the whole run that
    moment.  Collecting on a step number all ranks agree on removes the jitter.

    Disabling the cyclic collector does not strand GPU memory in the general
    case: tensors are freed by reference counting.  It only matters for tensors
    held inside a reference cycle, and the one cycle this run is known to build
    -- an exception traceback in the out-of-memory handler -- is already
    collected by hand there, whether or not this callback exists.

    THE SAME CADENCE ALSO RETURNS THE ALLOCATOR'S CACHE, and that is the half
    that matters on this host.  DA3 pairs its collect with a CUDA cleanup at
    every validation boundary (`da3/run_da3_gs.py:598-618`), in the order
    `synchronize` then `empty_cache` then `ipc_collect` then `gc.collect`
    (`da3/utils/memory.py`).  This run never did it at all: the only
    `empty_cache` on the training path is in the out-of-memory handler, which
    the seventh launch reached once in 164 steps.  Left alone the caching
    allocator ratchets -- over 7359 steps of the sixth launch the eight-card
    maximum reserved sat at a median of 72.25 GiB against a median 37.17 GiB
    actually allocated, and per-card sampling found seven of eight cards whose
    occupancy never fell at all (20.325, 20.326.2).

    Doing it on a step number every rank agrees on is what keeps it usable:
    `empty_cache` synchronises the device, so calling it whenever a rank felt
    like it would put the same jitter back that this callback exists to remove.
    It is not a collective and needs no rank guard; it is collective-symmetric
    because `trainer.global_step` is.
    """

    def __init__(self, interval: int, trim_cuda_cache: bool = True) -> None:
        if interval <= 0:
            raise ValueError(
                f"train.gc_interval must be a positive number of steps, got {interval}"
            )
        self.interval = int(interval)
        self.trim_cuda_cache = bool(trim_cuda_cache)
        self._collector_was_enabled = True

    def _trim(self) -> None:
        """DA3's `cleanup_cuda_memory` order, minus its printing."""

        gc.collect()
        if not (self.trim_cuda_cache and torch.cuda.is_available()):
            return
        # Before the release, not after: a queued kernel still owns its output,
        # and `empty_cache` can only return blocks nothing refers to.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            # DA3 swallows this one too; it is absent on some builds and is not
            # worth failing an eleven-day run over.
            pass

    def on_train_start(self, trainer, pl_module) -> None:
        self._collector_was_enabled = gc.isenabled()
        gc.disable()
        gc.collect()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if (int(trainer.global_step) + 1) % self.interval == 0:
            self._trim()

    # Both validation boundaries, which is where DA3 puts it.  A validation pass
    # renders whole trajectories and draws comparison tiles, so it both inherits
    # a training-sized cache and leaves one behind.
    def on_validation_start(self, trainer, pl_module) -> None:
        self._trim()

    def on_validation_end(self, trainer, pl_module) -> None:
        self._trim()

    def on_train_end(self, trainer, pl_module) -> None:
        if self._collector_was_enabled:
            gc.enable()
        gc.collect()


class TrainingCursorResumeAssertion(Callback):
    """Verify that the pinned checkpoint, Lightning state, and cursor agree."""

    def __init__(
        self,
        expected_step: int,
        step_tracker: StepTracker,
        expected_checkpoint: Path | None = None,
    ) -> None:
        self.expected_step = expected_step
        self.step_tracker = step_tracker
        self.expected_checkpoint = expected_checkpoint
        self._checkpoint_payload_seen = expected_checkpoint is None

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        if self.expected_checkpoint is None:
            return
        payload_step = checkpoint.get("global_step")
        if not isinstance(payload_step, int) or payload_step != self.expected_step:
            raise RuntimeError(
                "Pinned checkpoint payload step does not match its filename: "
                f"filename={self.expected_step}, payload={payload_step!r}"
            )
        self._checkpoint_payload_seen = True

    def on_train_start(self, trainer, pl_module) -> None:
        if self.expected_checkpoint is not None:
            actual_checkpoint = getattr(trainer, "ckpt_path", None)
            if actual_checkpoint is None or Path(actual_checkpoint) != self.expected_checkpoint:
                raise RuntimeError(
                    "Lightning restored a checkpoint other than the supervisor-pinned "
                    f"checkpoint: expected={self.expected_checkpoint}, "
                    f"actual={actual_checkpoint}"
                )
            if not self._checkpoint_payload_seen:
                raise RuntimeError(
                    "Lightning did not expose the supervisor-pinned checkpoint payload "
                    "to the resume assertion callback"
                )
        actual_step = int(trainer.global_step)
        if actual_step != self.expected_step:
            raise RuntimeError(
                "Checkpoint filename step does not match Lightning restore state: "
                f"filename={self.expected_step}, restored={actual_step}"
            )
        if self.step_tracker.get_initial_step() != actual_step:
            raise RuntimeError(
                "Training cursor was initialized with the wrong checkpoint step: "
                f"cursor={self.step_tracker.get_initial_step()}, "
                f"restored={actual_step}"
            )



@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)

def train(cfg_dict: DictConfig):

    eval_cfg = None
    eval_cfgs = None
    if cfg_dict["mode"] == "train" and cfg_dict["train"]["eval_model_every_n_val"] > 0:
        fixed_eval_protocols = cfg_dict["train"].get("fixed_eval_protocols")
        if fixed_eval_protocols:
            eval_cfgs = [
                (tag, load_typed_root_config(eval_cfg_dict).dataset)
                for tag, eval_cfg_dict in configure_fixed_eval_sweep(
                    cfg_dict,
                    fixed_eval_protocols,
                )
            ]
        else:
            eval_cfg_dict = copy.deepcopy(cfg_dict)
            dataset_name = str(cfg_dict["dataset"]["name"])
            eval_path = resolve_fixed_eval_index_path(
                dataset_name,
                cfg_dict["train"].get("fixed_eval_index_path"),
            )
            configure_fixed_eval_dataset(
                eval_cfg_dict,
                eval_path,
                cfg_dict["train"].get("fixed_eval_strict_protocol", False),
                cfg_dict["train"].get("fixed_eval_image_shape"),
                cfg_dict["train"].get("fixed_eval_num_target_views"),
            )
            eval_cfg = load_typed_root_config(eval_cfg_dict)

    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    # Set up the output directory.
    if cfg_dict.output_dir is None:
        output_dir = Path(
            hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
        )
    else:  # for resuming
        output_dir = Path(cfg_dict.output_dir)
        os.makedirs(output_dir, exist_ok=True)
    print(cyan(f"Saving outputs to {output_dir}."))
    # The step is needed before the logger is built, and `checkpoint_path` is
    # resolved much further down, so it is read from the configured path here.
    # `update_checkpoint_path` may rewrite a `wandb://` reference into a local
    # file; a val pass is given a plain path, and `resolve_val_step` refuses
    # anything it cannot read a step out of.
    val_step = resolve_val_step(cfg.checkpointing.load) if cfg.mode == "val" else None
    if cfg.mode == "val":
        refuse_val_output_over_a_run(output_dir)
        print(cyan(f"Offline visualisation pass at step {val_step}."))
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        canonical_config_path = output_dir / "config_resolved.yaml"
        resolved_config = OmegaConf.to_yaml(cfg_dict, resolve=True)
        if not canonical_config_path.exists():
            temporary_config_path = canonical_config_path.with_name(
                f".{canonical_config_path.name}.tmp.{os.getpid()}"
            )
            temporary_config_path.write_text(resolved_config)
            os.replace(temporary_config_path, canonical_config_path)
        elif not cfg.checkpointing.resume:
            if canonical_config_path.read_text() != resolved_config:
                raise RuntimeError(
                    "A fresh launch cannot change an existing run's canonical "
                    f"configuration: {canonical_config_path}"
                )
        else:
            print(
                cyan(
                    "Preserving the immutable fresh-run configuration at "
                    f"{canonical_config_path}"
                )
            )

    # Use SwanLab when explicitly enabled and a durable local logger otherwise.
    callbacks = []
    if cfg_dict.wandb.mode != "disabled" and cfg.mode == "train":
        try:
            from swanlab.integration.pytorch_lightning import SwanLabLogger
        except ImportError as exc:
            raise ImportError(
                "SwanLab logging is enabled but `swanlab` is not installed. "
                "Install it or set wandb.mode=disabled."
            ) from exc
        logger = SwanLabLogger(
            project=cfg_dict.wandb.project,
            experiment_name=cfg_dict.wandb.name,
            workspace=cfg_dict.wandb.workspace,
        )

        callbacks.append(LearningRateMonitor("step", True))
    else:
        logger = LocalLogger(output_dir / "local_logs", step_override=val_step)

    # Set up checkpointing.
    checkpoint_dir = output_dir / "checkpoints"
    callbacks.append(
        ModelCheckpoint(
            checkpoint_dir,
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",
        )
    )
    if cfg.checkpointing.gate_step is not None:
        callbacks.append(
            OneShotStepCheckpoint(
                checkpoint_dir,
                cfg.checkpointing.gate_step,
            )
        )
    else:
        callbacks.append(RankLocalResumeState())

    # Report 20.90.  Off unless VOLSPLAT_STEP_PROFILE_STEPS is set, and absent
    # from `callbacks` rather than inert when it is off, so that a run's
    # identity never records whether someone profiled it.  It stops the trainer
    # once it has its steps, so a profiling launch is not a training launch.
    step_profiler = maybe_step_profiler(output_dir)
    if step_profiler is not None:
        callbacks.append(step_profiler)

    # DA3's `gc_interval`.  Absent rather than inert when it is zero, so an arm
    # that never asked for it runs exactly the loop the sealed arms ran.
    # `val` is included because the offline pass is the memory-heaviest thing
    # this file runs outside training -- ctx32 at 512x960 plus a rendered
    # trajectory -- and the callback's validation-boundary trim is exactly what
    # that needs.  Its `on_train_start`/`on_train_end` never fire there, so the
    # cyclic collector is left enabled and only the cache trim happens.
    if cfg.mode in ("train", "val") and cfg.train.gc_interval > 0:
        callbacks.append(
            PeriodicGarbageCollection(
                cfg.train.gc_interval,
                trim_cuda_cache=cfg.train.gc_trim_cuda_cache,
            )
        )

    for cb in callbacks:
        cb.CHECKPOINT_EQUALS_CHAR = '_'

    # Prepare the checkpoint for loading.
    if cfg.checkpointing.resume:
        pinned_resume_checkpoint = os.environ.get("VOLSPLAT_RESUME_CHECKPOINT")
        if not pinned_resume_checkpoint:
            raise RuntimeError(
                "A resume run requires VOLSPLAT_RESUME_CHECKPOINT selected and "
                "validated by the stage supervisor"
            )
        checkpoint_path = resolve_pinned_resume_ckpt(
            output_dir / "checkpoints",
            pinned_resume_checkpoint,
        )
        print(f"resume from pinned checkpoint {checkpoint_path}")
    else:
        checkpoint_path = update_checkpoint_path(cfg.checkpointing.load, cfg.wandb)

    # Initialize the data cursor before Trainer creates and prefetches workers.
    # Formal resume checkpoints use a launcher-validated step-bearing filename,
    # avoiding a multi-gigabyte torch.load solely to discover global_step.
    initial_training_step = 0
    if cfg.mode == "train" and cfg.checkpointing.resume and checkpoint_path is not None:
        initial_training_step = extract_step(Path(checkpoint_path).name)
    elif cfg.mode == "val":
        # The cursor drives the sampler's context-gap curriculum, so leaving it
        # at 0 would draw the narrow gaps the run opened with rather than the
        # ones it was training on when this checkpoint was written.  The
        # pictures are meant to show what the arm sees at its own step.
        initial_training_step = val_step
    step_tracker = StepTracker(initial_training_step)
    expected_resume_checkpoint = (
        Path(checkpoint_path)
        if cfg.mode == "train" and cfg.checkpointing.resume and checkpoint_path is not None
        else None
    )
    callbacks.append(
        TrainingCursorResumeAssertion(
            initial_training_step,
            step_tracker,
            expected_resume_checkpoint,
        )
    )

    # Create distributed strategy
    if torch.cuda.device_count() > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=False,
            static_graph=cfg.trainer.ddp_static_graph,
            gradient_as_bucket_view=cfg.trainer.ddp_gradient_as_bucket_view,
            process_group_backend="nccl" if torch.cuda.is_available() else "gloo",
            timeout=timedelta(seconds=cfg.trainer.ddp_timeout_seconds),
        )
    else:
        ddp_strategy = "auto"

    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        logger=logger,
        devices=torch.cuda.device_count(),
        strategy=ddp_strategy,
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=cfg.mode in ("test", "val"),
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        max_steps=cfg.trainer.max_steps,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        num_nodes=cfg.trainer.num_nodes,
        precision=cfg.trainer.precision,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        plugins=LightningEnvironment() if cfg.use_plugins else None,
    )

    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            _set_global_seed(42)
        torch.distributed.barrier()
    else:
        _set_global_seed(42)

    torch.manual_seed(cfg_dict.seed + trainer.global_rank)

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)

    model_wrapper = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker,
        eval_data_cfg=(
            None if eval_cfg is None else eval_cfg.dataset
        ),
        eval_data_cfgs=eval_cfgs,
    )

    data_module = DataModule(
        cfg.dataset,
        cfg.data_loader,
        step_tracker,
        global_rank=trainer.global_rank,
        world_size=trainer.world_size,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        # One scene per pass is what every training run has had, because
        # `ValidationWrapper` was constructed with a hard length of 1 -- which
        # is also why `viz_max_scenes` never bit during training.  An offline
        # pass exists to produce pictures, so it asks for as many scenes as the
        # cap allows and `validation_step`'s own cap then draws all of them.
        val_length=(
            max(1, int(cfg.train.viz_max_scenes)) if cfg.mode == "val" else 1
        ),
    )

    if cfg.mode == "train":
        print("train:", len(data_module.train_dataloader()))
        print("val:", len(data_module.val_dataloader()))
        print("test:", len(data_module.test_dataloader()))

    if cfg.checkpointing.pretrained_vggt is not None:
        print(
            cyan(
                f"Loading VGGT-Omega weights from: "
                f"{cfg.checkpointing.pretrained_vggt}"
            )
        )
        model_wrapper.encoder.load_vggt_weights(
            cfg.checkpointing.pretrained_vggt
        )
        print(cyan("Loaded VGGT-Omega weights"))

    if cfg.checkpointing.pretrained_model is not None:
        from src.misc.model_weights import load_model_weights

        weight_kind = load_model_weights(
            model_wrapper,
            cfg.checkpointing.pretrained_model,
            allow_new_stem_warmstart=bool(cfg.checkpointing.no_strict_load),
        )
        print(cyan(f"Loaded {weight_kind}: {cfg.checkpointing.pretrained_model}"))

    freeze_vggt = cfg.checkpointing.freeze_vggt
    affected_params = model_wrapper.encoder.set_vggt_frozen(freeze_vggt)
    vggt_state = "frozen" if freeze_vggt else "trainable"
    print(
        cyan(
            f"VGGT-Omega is {vggt_state} "
            f"({affected_params:,} parameters)"
        )
    )

    if cfg.mode == "train":
        trainer.fit(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )
    elif cfg.mode == "val":
        # `validate` restores the weights and runs the same `validation_step`
        # the training loop runs, which is where the comparison tile, the depth
        # map and the trajectory video are written.  `test_step` measures and
        # does not draw, so `test` cannot stand in for this.
        trainer.validate(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )
    else:
        trainer.test(
            model_wrapper,
            datamodule=data_module,
            ckpt_path=checkpoint_path,
        )

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision('high')

    train()
