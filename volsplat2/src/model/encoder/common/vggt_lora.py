"""Zero-init LoRA adapters for VGGT-Omega with exact base state_dict key parity."""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_LINEAR_SUFFIXES = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear preserving exact `weight` / `bias` / `bias_mask` keys.

    At initialization `lora_B == 0`, so `forward(x)` is bit-for-bit identical to
    `F.linear(x, weight, bias)`. Setting `_lora_scale = 0.0` bypasses the adapter
    entirely for zero-VRAM frozen-teacher geometry anchor passes.
    """

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear requires nn.Linear, got {type(base).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self._lora_scale: float = 1.0

        # Preserve exact parameter names `weight`, `bias`, and `bias_mask` (LinearKMaskedBias) for 1:1 checkpoint parity.
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self._base_cls = type(base)
        self._has_bias_mask = "bias_mask" in base._buffers and base._buffers["bias_mask"] is not None
        if self._has_bias_mask:
            self.register_buffer("bias_mask", base._buffers["bias_mask"].detach().clone())

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def set_lora_scale(self, scale: float) -> None:
        self._lora_scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias
        if bias is not None and self._has_bias_mask:
            bias = bias * self.bias_mask.to(bias.dtype)
        base_out = F.linear(x, self.weight, bias)
        if self._lora_scale == 0.0:
            return base_out
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        lora_out = F.linear(F.linear(x, a), b)
        return base_out + (self.scaling * self._lora_scale) * lora_out

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Merge `W' = W + (alpha / r) * B @ A` into base Linear / LinearKMaskedBias (0 ms overhead)."""
        merged = self._base_cls(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_((self.weight.float() + delta).to(dtype=self.weight.dtype))
        if self.bias is not None:
            merged.bias.copy_(self.bias)
        if self._has_bias_mask:
            merged.bias_mask.copy_(self.bias_mask)
        return merged


def _replace_child_linear(parent_block: nn.Module, rel_path: str, r: int, alpha: float) -> LoRALinear:
    parts = rel_path.split(".")
    container = parent_block
    for part in parts[:-1]:
        container = getattr(container, part)
    leaf_name = parts[-1]
    child = getattr(container, leaf_name)
    if isinstance(child, LoRALinear):
        return child
    wrapped = LoRALinear(child, r=r, alpha=alpha)
    setattr(container, leaf_name, wrapped)
    return wrapped


def inject_vggt_lora(
    pretrained_vggt: nn.Module,
    *,
    r: int = 32,
    alpha: float = 32.0,
    patch_embed_start_block: int = 12,
) -> list[LoRALinear]:
    """Inject zero-init LoRA onto VGGT-Omega aggregator & last ViT patch_embed blocks."""
    agg = pretrained_vggt.aggregator
    injected: list[LoRALinear] = []

    for block in agg.frame_blocks:
        for rel in TARGET_LINEAR_SUFFIXES:
            injected.append(_replace_child_linear(block, rel, r=r, alpha=alpha))

    for block in agg.inter_frame_blocks:
        for rel in TARGET_LINEAR_SUFFIXES:
            injected.append(_replace_child_linear(block, rel, r=r, alpha=alpha))

    pe_blocks = agg.patch_embed.blocks
    start_idx = max(0, int(patch_embed_start_block))
    for idx in range(start_idx, len(pe_blocks)):
        for rel in TARGET_LINEAR_SUFFIXES:
            injected.append(_replace_child_linear(pe_blocks[idx], rel, r=r, alpha=alpha))

    return injected


def set_vggt_lora_scale(module: nn.Module, scale: float) -> int:
    count = 0
    for sub in module.modules():
        if isinstance(sub, LoRALinear):
            sub.set_lora_scale(scale)
            count += 1
    return count


def iter_lora_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    for sub in module.modules():
        if isinstance(sub, LoRALinear):
            yield sub.lora_A
            yield sub.lora_B


@torch.no_grad()
def merge_vggt_lora(pretrained_vggt: nn.Module) -> int:
    """Merge all LoRALinear adapters in-place back into plain nn.Linear modules."""
    merged_count = 0
    for parent_name, parent in list(pretrained_vggt.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.to_merged_linear())
                merged_count += 1
    return merged_count
