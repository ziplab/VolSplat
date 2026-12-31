import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pytorch_lightning.callbacks import Callback


RNG_STATES_KEY = "volsplat_rng_states_by_rank"


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    # Do not initialize CUDA solely for checkpointing. In a GPU training process,
    # Lightning has already initialized the rank-local device by this point.
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_state)


class RankLocalResumeState(Callback):
    """Persist and restore each rank's process-local RNG state."""

    def __init__(self) -> None:
        super().__init__()
        self._pending_rng_states: list[dict[str, Any]] | None = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        local_state = _capture_rng_state()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            states: list[dict[str, Any] | None] = [
                None
            ] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(states, local_state)
            checkpoint[RNG_STATES_KEY] = states
        else:
            checkpoint[RNG_STATES_KEY] = [local_state]

    def on_load_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        states = checkpoint.get(RNG_STATES_KEY)
        if states is not None:
            self._pending_rng_states = states

    def on_fit_start(self, trainer, pl_module) -> None:
        if self._pending_rng_states is None:
            return

        rank = int(trainer.global_rank)
        if rank >= len(self._pending_rng_states):
            raise RuntimeError(
                "Checkpoint RNG state does not cover this rank: "
                f"rank={rank}, saved_world_size={len(self._pending_rng_states)}"
            )
        _restore_rng_state(self._pending_rng_states[rank])
        self._pending_rng_states = None


class OneShotStepCheckpoint(RankLocalResumeState):
    """Atomically publish one full checkpoint at an exact optimizer step."""

    def __init__(self, dirpath: str | Path, step: int) -> None:
        super().__init__()
        if step <= 0:
            raise ValueError(f"One-shot checkpoint step must be positive, got {step}")
        self.dirpath = Path(dirpath)
        self.step = int(step)
        self._saved = False

    @property
    def state_key(self) -> str:
        return f"{self.__class__.__qualname__}[step={self.step}]"

    @property
    def filepath(self) -> Path:
        return self.dirpath / f"gate-step_{self.step}.ckpt"

    @property
    def incomplete_filepath(self) -> Path:
        return self.dirpath / f".gate-step_{self.step}.incomplete"

    def state_dict(self) -> dict[str, Any]:
        return {"saved": self._saved}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._saved = bool(state_dict.get("saved", False))

    def setup(self, trainer, pl_module, stage: str) -> None:
        if stage != "fit":
            return
        if trainer.is_global_zero:
            self.dirpath.mkdir(parents=True, exist_ok=True)
        trainer.strategy.barrier("one_shot_checkpoint_directory")

    def on_fit_start(self, trainer, pl_module) -> None:
        super().on_fit_start(trainer, pl_module)

        # This also protects resumes from older checkpoints that do not contain
        # this callback's state.
        if int(trainer.global_step) >= self.step:
            self._saved = True

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        if self._saved or int(trainer.global_step) != self.step:
            return

        # Set this before dumping so the full checkpoint records that the gate
        # has already fired. Trainer.save_checkpoint must run on every rank.
        self._saved = True
        incomplete = self.incomplete_filepath
        if trainer.is_global_zero:
            incomplete.unlink(missing_ok=True)
        trainer.strategy.barrier("one_shot_checkpoint_before_save")
        trainer.save_checkpoint(str(incomplete), weights_only=False)
        if trainer.is_global_zero:
            os.replace(incomplete, self.filepath)
            print(
                f"Saved one-shot full checkpoint at step {self.step}: "
                f"{self.filepath}"
            )
        trainer.strategy.barrier("one_shot_checkpoint_publish")
