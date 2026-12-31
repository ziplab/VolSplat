import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from pytorch_lightning import LightningDataModule
from torch import Generator, nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from ..misc.step_tracker import StepTracker
from . import DatasetCfg, get_dataset
from .types import DataShim, Stage
from .validation_wrapper import ValidationWrapper


def get_data_shim(encoder: nn.Module) -> DataShim:
    """Get functions that modify the batch. It's sometimes necessary to modify batches
    outside the data loader because GPU computations are required to modify the batch or
    because the modification depends on something outside the data loader.
    """

    shims: list[DataShim] = []
    if hasattr(encoder, "get_data_shim"):
        shims.append(encoder.get_data_shim())

    def combined_shim(batch):
        for shim in shims:
            batch = shim(batch)
        return batch

    return combined_shim


@dataclass
class DataLoaderStageCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    seed: int | None
    # How many batches each worker runs ahead.  Absent from every config, and
    # therefore None, which is PyTorch's own default (2 per worker) rather than
    # a number this file invented -- the point of plumbing it is that report
    # section 20.140.8 measured the loader stalling the step for 830 ms without
    # that stall growing with the number of images per sample, and prefetch
    # depth is the one knob for that which does not touch the RNG: same worker
    # count, same index order per worker, so the sampled views and the loss
    # trajectory are bit-identical.  `num_workers` is not (see 20.141).
    prefetch_factor: int | None = None
    dynamic_view_budget_batching: bool = False
    dynamic_batch_max_ctx_b4: int = 8
    dynamic_batch_max_ctx_b3: int = 16
    dynamic_batch_max_ctx_b2: int = 28


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg
    test: DataLoaderStageCfg
    val: DataLoaderStageCfg


DatasetShim = Callable[[Dataset, Stage], Dataset]


def worker_init_fn(worker_id: int) -> None:
    random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))
    np.random.seed(int(torch.utils.data.get_worker_info().seed) % (2**32 - 1))


class DataModule(LightningDataModule):
    dataset_cfg: DatasetCfg
    data_loader_cfg: DataLoaderCfg
    step_tracker: StepTracker | None
    dataset_shim: DatasetShim
    global_rank: int
    world_size: int
    accumulate_grad_batches: int
    val_length: int

    def __init__(
        self,
        dataset_cfg: DatasetCfg,
        data_loader_cfg: DataLoaderCfg,
        step_tracker: StepTracker | None = None,
        dataset_shim: DatasetShim = lambda dataset, _: dataset,
        global_rank: int = 0,
        world_size: int = 1,
        accumulate_grad_batches: int = 1,
        val_length: int = 1,
    ) -> None:
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.data_loader_cfg = data_loader_cfg
        self.step_tracker = step_tracker
        self.dataset_shim = dataset_shim
        self.global_rank = global_rank
        self.world_size = world_size
        # HOW MANY SCENES ONE VALIDATION PASS SEES.
        #
        # `ValidationWrapper` reports whatever length it is given, and this has
        # always been 1, so a validation pass has exactly one batch.  That is
        # why `train.viz_max_scenes` never bit during training: the cap is 4 and
        # the loop only ever offered it one scene.  It stays 1 by default, so
        # every training run keeps the validation loop it has always had, and
        # the offline visualisation pass raises it to draw more than a single
        # scene.
        if val_length < 1:
            raise ValueError(f"val_length must be positive, got {val_length}")
        self.val_length = int(val_length)
        if accumulate_grad_batches < 1:
            raise ValueError(
                "accumulate_grad_batches must be positive, got "
                f"{accumulate_grad_batches}"
            )
        self.accumulate_grad_batches = accumulate_grad_batches
        if (
            getattr(dataset_cfg, "resolution_context_schedule", None) is not None
            and data_loader_cfg.train.batch_size != 1
        ):
            raise ValueError(
                "Runtime resolution/context scheduling requires train batch_size=1 "
                "because the default collate function cannot stack samples with "
                "different view counts or image shapes"
            )

    def configure_distributed_shard(self, dataset, enabled: bool = True):
        if hasattr(dataset, "set_distributed_shard"):
            rank = self.global_rank if enabled else 0
            world_size = self.world_size if enabled else 1
            dataset.set_distributed_shard(rank, world_size)
        return dataset

    def get_persistent(self, loader_cfg: DataLoaderStageCfg) -> bool | None:
        return None if loader_cfg.num_workers == 0 else loader_cfg.persistent_workers

    def get_prefetch(self, loader_cfg: DataLoaderStageCfg) -> int | None:
        """None whenever there is no worker to prefetch in.

        `DataLoader` raises on a prefetch factor with `num_workers=0`, and the
        val stage really does run at 0, so this is not hypothetical.
        """

        if loader_cfg.num_workers == 0:
            return None
        return loader_cfg.prefetch_factor

    def get_generator(self, loader_cfg: DataLoaderStageCfg) -> torch.Generator | None:
        if loader_cfg.seed is None:
            return None
        generator = Generator()
        generator.manual_seed(loader_cfg.seed + self.global_rank)
        return generator

    def train_dataloader(self):
        dataset = get_dataset(self.dataset_cfg, "train", self.step_tracker)
        dataset = self.configure_distributed_shard(dataset)
        dyn_batch = bool(getattr(self.data_loader_cfg.train, "dynamic_view_budget_batching", False))
        if hasattr(dataset, "set_training_cursor_protocol"):
            dataset.set_training_cursor_protocol(
                seed=self.data_loader_cfg.train.seed,
                batch_size=self.data_loader_cfg.train.batch_size,
                accumulate_grad_batches=self.accumulate_grad_batches,
            )
        if dyn_batch and hasattr(dataset, "set_dynamic_view_budget_batching"):
            dataset.set_dynamic_view_budget_batching(
                enabled=True,
                max_ctx_b4=int(self.data_loader_cfg.train.dynamic_batch_max_ctx_b4),
                max_ctx_b3=int(self.data_loader_cfg.train.dynamic_batch_max_ctx_b3),
                max_ctx_b2=int(self.data_loader_cfg.train.dynamic_batch_max_ctx_b2),
            )
        dataset = self.dataset_shim(dataset, "train")
        if dyn_batch:
            return DataLoader(
                dataset,
                batch_size=None,
                num_workers=self.data_loader_cfg.train.num_workers,
                generator=self.get_generator(self.data_loader_cfg.train),
                worker_init_fn=worker_init_fn,
                persistent_workers=self.get_persistent(self.data_loader_cfg.train),
                prefetch_factor=self.get_prefetch(self.data_loader_cfg.train),
                pin_memory=True,
            )
        return DataLoader(
            dataset,
            self.data_loader_cfg.train.batch_size,
            shuffle=not isinstance(dataset, IterableDataset),
            num_workers=self.data_loader_cfg.train.num_workers,
            generator=self.get_generator(self.data_loader_cfg.train),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(self.data_loader_cfg.train),
            prefetch_factor=self.get_prefetch(self.data_loader_cfg.train),
            pin_memory=True,
        )

    def val_dataloader(self):
        dataset = get_dataset(self.dataset_cfg, "val", self.step_tracker)
        dataset = self.configure_distributed_shard(dataset)
        dataset = self.dataset_shim(dataset, "val")
        return DataLoader(
            ValidationWrapper(dataset, self.val_length),
            self.data_loader_cfg.val.batch_size,
            num_workers=self.data_loader_cfg.val.num_workers,
            generator=self.get_generator(self.data_loader_cfg.val),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(self.data_loader_cfg.val),
            prefetch_factor=self.get_prefetch(self.data_loader_cfg.val),
        )

    def test_dataloader(self, dataset_cfg=None, shard: bool = True):
        dataset = get_dataset(
            self.dataset_cfg if dataset_cfg is None else dataset_cfg,
            "test",
            self.step_tracker,
        )
        dataset = self.configure_distributed_shard(dataset, enabled=shard)
        dataset = self.dataset_shim(dataset, "test")
        return DataLoader(
            dataset,
            self.data_loader_cfg.test.batch_size,
            num_workers=self.data_loader_cfg.test.num_workers,
            generator=self.get_generator(self.data_loader_cfg.test),
            worker_init_fn=worker_init_fn,
            persistent_workers=self.get_persistent(self.data_loader_cfg.test),
            prefetch_factor=self.get_prefetch(self.data_loader_cfg.test),
            shuffle=False,
        )
