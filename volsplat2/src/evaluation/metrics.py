from functools import cache

import torch
from einops import reduce
from jaxtyping import Float
from lpips import LPIPS
from skimage.metrics import structural_similarity
from torch import Tensor
from torch.nn import functional as F


def downsample_for_metric_or_loss(
    image: Float[Tensor, "batch channel height width"],
    max_dim: int,
) -> Float[Tensor, "batch channel height_out width_out"]:
    """Preserve aspect ratio while limiting the longest image dimension."""
    if max_dim <= 0:
        return image
    height, width = image.shape[-2:]
    if max(height, width) <= max_dim:
        return image
    scale = max_dim / max(height, width)
    shape = (max(1, int(height * scale)), max(1, int(width * scale)))
    return F.interpolate(
        image,
        size=shape,
        mode="bilinear",
        align_corners=False,
    )


@torch.no_grad()
def compute_psnr(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
) -> Float[Tensor, " batch"]:
    ground_truth = ground_truth.clip(min=0, max=1)
    predicted = predicted.clip(min=0, max=1)
    mse = reduce((ground_truth - predicted) ** 2, "b c h w -> b", "mean")
    return -10 * mse.log10()


def canonicalize_device(device: torch.device | str) -> torch.device:
    """Canonicalize ``cuda`` -> ``cuda:<current_device>`` so cache keys never duplicate."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


@cache
def _get_lpips_cached(device: torch.device) -> LPIPS:
    return LPIPS(net="vgg").to(device)


def get_lpips(device: torch.device | str) -> LPIPS:
    return _get_lpips_cached(canonicalize_device(device))


@torch.no_grad()
def compute_lpips(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
    max_dim: int = 0,
) -> Float[Tensor, " batch"]:
    ground_truth = downsample_for_metric_or_loss(ground_truth, max_dim)
    predicted = downsample_for_metric_or_loss(predicted, max_dim)
    value = get_lpips(predicted.device).forward(ground_truth, predicted, normalize=True)
    return value[:, 0, 0, 0]


@torch.no_grad()
def compute_ssim(
    ground_truth: Float[Tensor, "batch channel height width"],
    predicted: Float[Tensor, "batch channel height width"],
) -> Float[Tensor, " batch"]:
    ssim = [
        structural_similarity(
            gt.detach().cpu().numpy(),
            hat.detach().cpu().numpy(),
            win_size=11,
            gaussian_weights=True,
            channel_axis=0,
            data_range=1.0,
        )
        for gt, hat in zip(ground_truth, predicted)
    ]
    return torch.tensor(ssim, dtype=predicted.dtype, device=predicted.device)
