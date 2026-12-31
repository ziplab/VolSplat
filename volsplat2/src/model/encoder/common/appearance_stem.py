"""Upgraded 3-scale 2D ResNet-FPN AppearanceCNNStem (~1.02M params, zero-init fusion gate)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt


def _gn_groups(channels: int) -> int:
    for g in (8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class ResBlock2d(nn.Module):
    """Residual 2D Conv-GroupNorm-SiLU block with optional strided 1x1 projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class AppearanceCNNStem(nn.Module):
    """3-scale 2D ResNet-FPN RGB Encoder (~1.02M params) with strictly zero-init 1x1 output gate.

    Architecture (default hidden_channels=48, out_channels=64):
      - Full-res (1x):   stem 3->48 + 2x ResBlock2d(48, 48)
      - Half-res (1/2x): ResBlock2d(48, 64, stride=2) + 2x ResBlock2d(64, 64)
      - Qtr-res  (1/4x): ResBlock2d(64, 96, stride=2) + 2x ResBlock2d(96, 96)
      - Top-down FPN lateral fusion (64ch) across 1/4x -> 1/2x -> 1x
      - Multi-scale 3x3 fusion (192->64) + GroupNorm + SiLU
      - Strictly zero-initialized 1x1 Conv projecting to out_channels (64ch)
        so `base_feat + delta == base_feat` bit-for-bit at step 0.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 48,
        out_channels: int = 64,
    ) -> None:
        super().__init__()
        c1 = int(hidden_channels)
        c2 = max(32, (c1 * 4) // 3)   # 48 -> 64
        c3 = max(48, c1 * 2)          # 48 -> 96
        fpn_ch = int(out_channels)    # 64

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.SiLU(inplace=True),
        )
        # Scale 1 (1x full resolution)
        self.stage1 = nn.Sequential(
            ResBlock2d(c1, c1, stride=1),
            ResBlock2d(c1, c1, stride=1),
        )
        # Scale 2 (1/2x resolution)
        self.stage2 = nn.Sequential(
            ResBlock2d(c1, c2, stride=2),
            ResBlock2d(c2, c2, stride=1),
            ResBlock2d(c2, c2, stride=1),
        )
        # Scale 3 (1/4x resolution)
        self.stage3 = nn.Sequential(
            ResBlock2d(c2, c3, stride=2),
            ResBlock2d(c3, c3, stride=1),
            ResBlock2d(c3, c3, stride=1),
        )

        # Top-down FPN lateral projections + 3x3 smoothing
        self.lat3 = nn.Sequential(
            nn.Conv2d(c3, fpn_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
        )
        self.smooth3 = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(inplace=True),
        )
        self.lat2 = nn.Sequential(
            nn.Conv2d(c2, fpn_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
        )
        self.smooth2 = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(inplace=True),
        )
        self.lat1 = nn.Sequential(
            nn.Conv2d(c1, fpn_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(inplace=True),
        )

        # Multi-scale FPN concat fusion + strictly zero-initialized 1x1 residual gate
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_ch * 3, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )
        self.zero_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

    def forward(self, rgb_centered: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        f1 = self.stage1(self.stem(rgb_centered))
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)

        # Top-down FPN lateral fusion
        l3 = self.lat3(f3)
        p3 = self.smooth3(l3)

        l2 = self.lat2(f2) + F.interpolate(l3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.smooth2(l2)

        l1 = self.lat1(f1) + F.interpolate(l2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.smooth1(l1)

        if p1.shape[-2:] != target_hw:
            p1 = F.interpolate(p1, size=target_hw, mode="bilinear", align_corners=False)
        p2_up = F.interpolate(p2, size=target_hw, mode="bilinear", align_corners=False)
        p3_up = F.interpolate(p3, size=target_hw, mode="bilinear", align_corners=False)

        fused = self.fuse(torch.cat((p1, p2_up, p3_up), dim=1))
        return self.zero_conv(fused)


def run_chunked_appearance_stem(
    stem: AppearanceCNNStem,
    base_feat: torch.Tensor,
    image_flat: torch.Tensor,
    chunk_size: int = 4,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute `base_feat + stem(rgb_centered)` in view chunks with optional checkpointing."""
    n = base_feat.shape[0]
    target_hw = (int(base_feat.shape[-2]), int(base_feat.shape[-1]))
    chunk_size = max(1, int(chunk_size))
    rgb_centered = (image_flat - 0.5).to(dtype=base_feat.dtype)
    need_ckpt = bool(use_checkpoint) and (
        base_feat.requires_grad or any(p.requires_grad for p in stem.parameters())
    )

    def _fn(bf: torch.Tensor, rc: torch.Tensor) -> torch.Tensor:
        return bf + stem(rc, target_hw)

    if n <= chunk_size:
        if need_ckpt:
            return ckpt.checkpoint(_fn, base_feat, rgb_centered, use_reentrant=False)
        return _fn(base_feat, rgb_centered)

    outs = []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        bf_c = base_feat[s:e]
        rc_c = rgb_centered[s:e]
        if need_ckpt:
            outs.append(ckpt.checkpoint(_fn, bf_c, rc_c, use_reentrant=False))
        else:
            outs.append(_fn(bf_c, rc_c))
    return torch.cat(outs, dim=0)


class FastAppearanceFPNStem(nn.Module):
    """Ultra-fast BF16-native 3-scale 2D ResNet-FPN appearance & edge-depth stem.

    Runs heavy 3x3 residual blocks at 1/2x and 1/4x resolutions and uses cheap 1x1
    lateral/fusion projections at 1x full resolution (~20x faster & ~15x less VRAM
    than FP32 full-res 3x3 fusion at 32v 512x960).
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 24,
        out_channels: int = 64,
        enable_depth_refine: bool = False,
    ) -> None:
        super().__init__()
        c1 = max(16, int(base_channels))     # 24
        c2 = max(32, c1 * 2)                 # 48
        c3 = max(48, c1 * 3)                 # 72
        fpn = max(32, c2)                    # 48

        # Full-res crisp edge extractor (single 3x3 conv + lightweight 1x1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.SiLU(inplace=True),
        )
        # 1/2x resolution (4x fewer pixels -> fast 3x3 ResBlocks)
        self.stage2 = nn.Sequential(
            ResBlock2d(c1, c2, stride=2),
            ResBlock2d(c2, c2, stride=1),
        )
        # 1/4x resolution (16x fewer pixels -> rich multi-scale context)
        self.stage3 = nn.Sequential(
            ResBlock2d(c2, c3, stride=2),
            ResBlock2d(c3, c3, stride=1),
        )

        self.lat3 = nn.Conv2d(c3, fpn, kernel_size=1, bias=False)
        self.smooth2 = nn.Sequential(
            nn.Conv2d(fpn, fpn, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn), fpn),
            nn.SiLU(inplace=True),
        )
        self.lat2 = nn.Conv2d(c2, fpn, kernel_size=1, bias=False)
        self.lat1 = nn.Conv2d(c1, fpn, kernel_size=1, bias=False)

        # Cheap 1x1 full-res fusion + zero-init residual gate
        self.fuse_out = nn.Sequential(
            nn.GroupNorm(_gn_groups(fpn), fpn),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn, out_channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.fuse_out[-1].weight)
        nn.init.zeros_(self.fuse_out[-1].bias)

        self.enable_depth_refine = bool(enable_depth_refine)
        if self.enable_depth_refine:
            self.depth_refine_head = nn.Sequential(
                nn.GroupNorm(_gn_groups(fpn), fpn),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn, 1, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.depth_refine_head[-1].weight)
            nn.init.zeros_(self.depth_refine_head[-1].bias)
        else:
            self.depth_refine_head = None

    def forward(
        self,
        rgb_centered: torch.Tensor,
        target_hw: tuple[int, int],
        return_depth_delta: bool = False,
    ):
        f1 = self.stem(rgb_centered)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)

        p3 = self.lat3(f3)
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        if p1.shape[-2:] != target_hw:
            p1 = F.interpolate(p1, size=target_hw, mode="bilinear", align_corners=False)
        feat_delta = self.fuse_out(p1)
        if return_depth_delta and self.depth_refine_head is not None:
            # Bounded multiplicative log-depth refinement: exp(0.12 * tanh(d)) in [0.89, 1.13]
            d_delta = 0.12 * torch.tanh(self.depth_refine_head(p1).float())
            return feat_delta, d_delta
        return feat_delta


def run_chunked_fast_appearance_stem(
    stem: FastAppearanceFPNStem,
    base_feat: torch.Tensor,
    image_flat: torch.Tensor,
    chunk_size: int = 8,
    use_checkpoint: bool = True,
    use_bf16: bool = True,
    return_depth_delta: bool = False,
):
    n = base_feat.shape[0]
    target_hw = (int(base_feat.shape[-2]), int(base_feat.shape[-1]))
    chunk_size = max(1, int(chunk_size))
    rgb_centered = image_flat - 0.5
    need_ckpt = bool(use_checkpoint) and (
        base_feat.requires_grad or any(p.requires_grad for p in stem.parameters())
    )
    amp_on = bool(use_bf16) and base_feat.is_cuda

    def _fn(bf: torch.Tensor, rc: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            if return_depth_delta and stem.depth_refine_head is not None:
                fd, dd = stem(rc, target_hw, return_depth_delta=True)
                return (bf + fd.to(dtype=bf.dtype)), dd
            fd = stem(rc, target_hw, return_depth_delta=False)
            return bf + fd.to(dtype=bf.dtype)

    if n <= chunk_size:
        if need_ckpt:
            return ckpt.checkpoint(_fn, base_feat, rgb_centered, use_reentrant=False)
        return _fn(base_feat, rgb_centered)

    if not need_ckpt and not torch.is_grad_enabled():
        d_outs = []
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                if return_depth_delta and stem.depth_refine_head is not None:
                    fd, dd = stem(rgb_centered[s:e], target_hw, return_depth_delta=True)
                    base_feat[s:e].add_(fd.to(dtype=base_feat.dtype))
                    d_outs.append(dd)
                else:
                    fd = stem(rgb_centered[s:e], target_hw, return_depth_delta=False)
                    base_feat[s:e].add_(fd.to(dtype=base_feat.dtype))
        if return_depth_delta and stem.depth_refine_head is not None:
            return base_feat, torch.cat(d_outs, dim=0)
        return base_feat
    outs, d_outs = [], []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        res = (
            ckpt.checkpoint(_fn, base_feat[s:e], rgb_centered[s:e], use_reentrant=False)
            if need_ckpt
            else _fn(base_feat[s:e], rgb_centered[s:e])
        )
        if return_depth_delta and stem.depth_refine_head is not None:
            outs.append(res[0]); d_outs.append(res[1])
        else:
            outs.append(res)
    if return_depth_delta and stem.depth_refine_head is not None:
        return torch.cat(outs, dim=0), torch.cat(d_outs, dim=0)
    return torch.cat(outs, dim=0)


def _two_stage_fp32_upsample(feat_chunk: torch.Tensor, tgt_h: int, tgt_w: int) -> torch.Tensor:
    """Two-stage FP32 bilinear upsample avoiding PyTorch CUDA bf16/high-factor backward spin-loop."""
    x = feat_chunk.float()
    if x.shape[-2] * 6 < tgt_h or x.shape[-1] * 6 < tgt_w:
        mid_h = max(x.shape[-2] * 4, tgt_h // 4)
        mid_w = max(x.shape[-1] * 4, tgt_w // 4)
        x = F.interpolate(x, size=(mid_h, mid_w), mode="bilinear", align_corners=False)
    if x.shape[-2] != tgt_h or x.shape[-1] != tgt_w:
        x = F.interpolate(x, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
    return x


def run_fused_upsample_and_fast_appearance_stem(
    stem: FastAppearanceFPNStem,
    lowres_feat: torch.Tensor,
    image_flat: torch.Tensor,
    chunk_size: int = 4,
    use_checkpoint: bool = True,
    use_bf16: bool = True,
    return_depth_delta: bool = False,
):
    """Fused chunked (two-stage FP32 upsample + FastAppearanceFPNStem).
    Eliminates peak [V, C, H, W] FP32 allocation (-5.5 GB inference, -6.0 GB training).
    """
    n, c = int(lowres_feat.shape[0]), int(lowres_feat.shape[1])
    tgt_h, tgt_w = int(image_flat.shape[-2]), int(image_flat.shape[-1])
    target_hw = (tgt_h, tgt_w)
    chunk_size = max(1, int(chunk_size))
    amp_on = bool(use_bf16) and lowres_feat.is_cuda
    out_dtype = torch.bfloat16 if amp_on else torch.float32
    want_dd = bool(return_depth_delta) and (stem.depth_refine_head is not None)
    need_ckpt = bool(use_checkpoint) and torch.is_grad_enabled() and (
        lowres_feat.requires_grad or any(p.requires_grad for p in stem.parameters())
    )

    if not torch.is_grad_enabled():
        out = torch.empty((n, c, tgt_h, tgt_w), device=lowres_feat.device, dtype=out_dtype)
        d_outs = []
        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            up = _two_stage_fp32_upsample(lowres_feat[s:e], tgt_h, tgt_w).to(dtype=out_dtype)
            rc = image_flat[s:e] - 0.5
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                if want_dd:
                    fd, dd = stem(rc, target_hw, return_depth_delta=True)
                    up.add_(fd.to(dtype=out_dtype))
                    d_outs.append(dd)
                else:
                    fd = stem(rc, target_hw, return_depth_delta=False)
                    up.add_(fd.to(dtype=out_dtype))
            out[s:e].copy_(up)
        if want_dd:
            return out, torch.cat(d_outs, dim=0)
        return out

    def _fn(lf_c: torch.Tensor, img_c: torch.Tensor):
        up = _two_stage_fp32_upsample(lf_c, tgt_h, tgt_w).to(dtype=out_dtype)
        rc = img_c - 0.5
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            if want_dd:
                fd, dd = stem(rc, target_hw, return_depth_delta=True)
                return (up + fd.to(dtype=out_dtype)), dd
            fd = stem(rc, target_hw, return_depth_delta=False)
            return up + fd.to(dtype=out_dtype)

    outs, d_outs = [], []
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        lf_c, img_c = lowres_feat[s:e], image_flat[s:e]
        res = (
            ckpt.checkpoint(_fn, lf_c, img_c, use_reentrant=False)
            if need_ckpt
            else _fn(lf_c, img_c)
        )
        if want_dd:
            outs.append(res[0]); d_outs.append(res[1])
        else:
            outs.append(res)
    if want_dd:
        return torch.cat(outs, dim=0), torch.cat(d_outs, dim=0)
    return torch.cat(outs, dim=0)
