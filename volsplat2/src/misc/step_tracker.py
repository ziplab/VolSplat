from multiprocessing import RLock

import torch
from jaxtyping import Int64
from torch import Tensor
from torch.multiprocessing import Manager


class StepTracker:
    lock: RLock
    step: Int64[Tensor, ""]

    def __init__(self, initial_step: int = 0):
        if initial_step < 0:
            raise ValueError(f"initial_step must be non-negative, got {initial_step}")
        self.lock = Manager().RLock()
        self.step = torch.tensor(initial_step, dtype=torch.int64).share_memory_()
        self.initial_step = torch.tensor(
            initial_step, dtype=torch.int64
        ).share_memory_()
        self.update_count = torch.tensor(0, dtype=torch.int64).share_memory_()

    def set_step(self, step: int) -> None:
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        with self.lock:
            self.step.fill_(step)
            # ModelWrapper calls set_step exactly once for every consumed training
            # batch. Unlike the worker RNG state, this counter therefore survives
            # DataLoader iterator resets within the current process.
            self.update_count.add_(1)

    def get_step(self) -> int:
        with self.lock:
            return self.step.item()

    def get_initial_step(self) -> int:
        with self.lock:
            return self.initial_step.item()

    def get_update_count(self) -> int:
        with self.lock:
            return self.update_count.item()

    def get_training_sample_cursor(
        self,
        batch_size: int,
        accumulate_grad_batches: int,
    ) -> int:
        """Return the next per-rank sample cursor for a new loader iterator.

        ``global_step`` counts optimizer steps, while ``update_count`` counts
        training batches consumed after this process restored. Combining both
        avoids depending on prefetched (and possibly discarded) worker samples.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if accumulate_grad_batches < 1:
            raise ValueError(
                "accumulate_grad_batches must be positive, got "
                f"{accumulate_grad_batches}"
            )
        with self.lock:
            samples_per_step = batch_size * accumulate_grad_batches
            return (
                self.initial_step.item() * samples_per_step
                + self.update_count.item() * batch_size
            )
