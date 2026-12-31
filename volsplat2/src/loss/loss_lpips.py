from dataclasses import dataclass

import torch
import torch.utils.checkpoint
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor

from ..dataset.types import BatchedExample
from ..evaluation.metrics import downsample_for_metric_or_loss
from ..misc.nn_module_tools import convert_to_buffer
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossLpipsCfg:
    weight: float
    apply_after_step: int
    lpips_loss_max_dim: int = 0
    # DA3 runs its LPIPS term one view at a time (`criterion.lpips.chunk_size:
    # 1`).  0 keeps the old behaviour of one VGG pass over every `(batch view)`
    # image at once.
    chunk_size: int = 0
    # Chunking alone does not lower the training peak, because autograd keeps
    # every chunk's VGG activations alive until backward.  Recomputing each
    # chunk in the backward instead is what turns `chunk_size` into a memory
    # saving, at the price of one extra VGG forward per chunk.
    activation_checkpoint: bool = False
    bf16: bool = False


@dataclass
class LossLpipsCfgWrapper:
    lpips: LossLpipsCfg


class LossLpips(Loss[LossLpipsCfg, LossLpipsCfgWrapper]):
    lpips: LPIPS

    def __init__(self, cfg: LossLpipsCfgWrapper) -> None:
        super().__init__(cfg)

        # `use_dropout` MUST STAY TRUE, and it is not about dropout.  It decides
        # where the linear head sits inside each `NetLinLayer`: with it, the
        # module is `[Dropout, Conv2d]` and the weight is named
        # `lin0.model.1.weight`; without it, `[Conv2d]` and `lin0.model.0.weight`.
        # The released LPIPS weights were saved from the first layout, and
        # `LPIPS.__init__` loads them with `strict=False`, so the second layout
        # loads NOTHING and silently keeps the head at its random init.  This
        # file asked for `use_dropout=False` and therefore did not compute LPIPS
        # at all: 39 per cent of the random head's weights are negative, so the
        # term came out as a near-zero number of random sign.  On the first
        # launch of the three-loss arm it read -0.0011, -0.0007, -0.0013 while
        # the renders were at roughly 16 dB, where real LPIPS is around 0.5.
        # `Dropout` is inert here because the module is held in `eval()` below,
        # so the layout is the whole effect.  `src/evaluation/metrics.py` never
        # passed the argument and so was never wrong; no measured number is
        # affected, only training.  `tests/test_lpips_loss_head.py` fails if the
        # head goes unloaded again.
        self.lpips = LPIPS(net="vgg", use_dropout=True)
        convert_to_buffer(self.lpips, persistent=False)
        self.lpips.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.lpips.eval()
        return self

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None
    ) -> Float[Tensor, ""]:
        image = batch["target"]["image"]

        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=image.device)

        if prediction.color.shape != image.shape:
            raise ValueError(
                "Prediction and target shapes must match: "
                f"{prediction.color.shape} vs {image.shape}"
            )

        if valid_depth_mask is not None and valid_depth_mask.max() > 0.5:
            pred_color = prediction.color.masked_fill(valid_depth_mask, 0)
            image = image.masked_fill(valid_depth_mask, 0)
        else:
            pred_color = prediction.color

        pred_color = rearrange(pred_color, "b v c h w -> (b v) c h w")
        image = rearrange(image, "b v c h w -> (b v) c h w")
        pred_color = downsample_for_metric_or_loss(
            pred_color,
            self.cfg.lpips_loss_max_dim,
        )
        image = downsample_for_metric_or_loss(
            image,
            self.cfg.lpips_loss_max_dim,
        )

        loss = self._lpips_over_chunks(pred_color, image)
        return self.cfg.weight * loss.mean()

    def _lpips_over_chunks(
        self,
        pred_color: Float[Tensor, "image channel height width"],
        image: Float[Tensor, "image channel height width"],
    ) -> Float[Tensor, "image 1 1 1"]:
        """LPIPS per image, computed `chunk_size` images at a time.

        The result is the same tensor the single call produced -- LPIPS has no
        cross-image term, so splitting the batch is exact rather than an
        approximation.  What changes is the peak: with
        `activation_checkpoint` on, only one chunk's VGG activations are alive
        at a time and the rest are recomputed during backward.

        THE THREE SINGLETON DIMENSIONS ARE NOT DECORATION.  `LPIPS.forward`
        keeps the spatial axes it averaged over and returns `(image, 1, 1, 1)`,
        which is why the caller ends on `.mean()`.  Writing `" image"` here
        instead cost a five minute eight rank launch: pytest never sees these
        annotations, because the jaxtyping import hook is installed in
        `src/main.py` and nowhere else, so the first thing that checked the
        shape was rank 0 on a real card.  The test beside this one applies the
        checker by hand for exactly that reason.
        """

        chunk_size = int(self.cfg.chunk_size)
        use_bf16 = bool(getattr(self.cfg, "bf16", False)) and pred_color.is_cuda
        if chunk_size <= 0 or chunk_size >= pred_color.shape[0]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                return self.lpips.forward(pred_color, image, normalize=True).float()

        def one_chunk(predicted: Tensor, target: Tensor) -> Tensor:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                return self.lpips.forward(predicted, target, normalize=True).float()

        # `checkpoint` refuses to be useful when nothing on the input side
        # carries a gradient, and warns about it; validation and the metric
        # path both land here with grad off.
        checkpointing = (
            self.cfg.activation_checkpoint
            and torch.is_grad_enabled()
            and pred_color.requires_grad
        )

        chunks = []
        for start in range(0, pred_color.shape[0], chunk_size):
            end = start + chunk_size
            if checkpointing:
                chunks.append(
                    torch.utils.checkpoint.checkpoint(
                        one_chunk,
                        pred_color[start:end],
                        image[start:end],
                        use_reentrant=False,
                    )
                )
            else:
                chunks.append(one_chunk(pred_color[start:end], image[start:end]))
        return torch.cat(chunks, dim=0)
