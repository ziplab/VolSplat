# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Single-head DPT for depth prediction only.
Simplified from DualDPT by removing the auxiliary head (ray prediction).
"""

from typing import List, Sequence, Tuple, Union
import torch
import torch.nn as nn
from addict import Dict

from depth_anything_3.model.dpt import _make_fusion_block, _make_scratch
from depth_anything_3.model.utils.head_utils import (
    Permute,
    create_uv_grid,
    custom_interpolate,
    position_grid_to_embed,
)


class SingleDPT(nn.Module):
    """
    Single-head DPT for depth prediction.

    Compared to DualDPT:
    - Only has the main head (depth prediction)
    - No auxiliary head (ray prediction)
    - More efficient for depth-only tasks
    - Supports output_dim=1 (depth only) or output_dim=2 (depth + confidence)
    - Can load DualDPT's main head pretrained weights (when output_dim=2)

    Architecture:
    - Token pre-norm + per-stage projection
    - Spatial re-sizers to align features
    - Feature pyramid fusion
    - Depth prediction head
    """

    def __init__(
        self,
        dim_in: int,                # 输入 token 的通道数（来自 ViT embedding dim）
        *,
        patch_size: int = 14,       # ViT 的 patch 大小
        output_dim: int = 2,        # 输出通道数：1=只输出depth，2=输出depth+confidence
        activation: str = "exp",    # 深度激活函数
        conf_activation: str = "expp1",  # 置信度激活函数（仅 output_dim=2 时使用）
        features: int = 256,        # DPT 解码器内部通道数
        out_channels: Sequence[int] = (256, 512, 1024, 1024),   # 四个尺度的通道数
        pos_embed: bool = True,     # 是否使用位置编码
        down_ratio: int = 1,        # 最终输出相对原图的下采样倍数
    ) -> None:
        super().__init__()

        # -------------------- configuration --------------------
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.activation = activation
        self.conf_activation = conf_activation
        self.pos_embed = pos_embed
        self.down_ratio = down_ratio

        # 始终认为有 4 个中间层特征（对应 ViT 的 4 个 stage）
        self.intermediate_layer_idx: Tuple[int, int, int, int] = (0, 1, 2, 3)

        # -------------------- token pre-norm + per-stage projection --------------------
        self.norm = nn.LayerNorm(dim_in)        # 对 transformer token 做 LayerNorm
        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )

        # -------------------- spatial re-sizers --------------------
        # 将不同 stage 的特征对齐到统一尺度
        # design: stage strides (x4, x2, x1, /2) relative to patch grid
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(    # x4 上采样
                    out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(    # x2 上采样
                    out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),         # x1
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),  # /2 下采样
            ]
        )

        # -------------------- scratch: stage adapters + fusion --------------------
        self.scratch = _make_scratch(list(out_channels), features, expand=False)

        # Fusion chain
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        # -------------------- depth head --------------------
        head_features_1 = features
        head_features_2 = 32

        # Head neck
        self.scratch.output_conv1 = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
        )

        # Head final projection
        # 使用 output_conv2 这个名字，与 DualDPT 保持一致，方便加载预训练权重
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(
        self,
        feats: Union[List[torch.Tensor], List[Tuple[torch.Tensor, ...]]],      # 来自 ViT 的 4 个层的输出
        H: int,                         # 原始输入图像高度
        W: int,                         # 原始输入图像宽度
        patch_start_idx: int,           # token 序列中，patch token 的起始索引
        chunk_size: int = 8,            # 沿 S（帧/视角）的 chunk 大小
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            feats: List of 4 tensors [B, S, N, C] from transformer, or List of tuples (tensor, camera_token)
            H, W: 原始图像尺寸
            patch_start_idx: Patch-token start index
            chunk_size: Optional chunking along S for memory

        Returns:
            Dict with keys:
                - "depth": [B, S, H/down_ratio, W/down_ratio] - 深度预测（总是返回）
                - "depth_conf": [B, S, H/down_ratio, W/down_ratio] - 深度置信度（仅 output_dim=2 时返回）
        """
        # 兼容两种格式：List[Tensor] 或 List[Tuple[Tensor, ...]]
        if isinstance(feats[0], tuple):
            B, S, N, C = feats[0][0].shape
            feats = [feat[0].reshape(B * S, N, C) for feat in feats]
        else:
            B, S, N, C = feats[0].shape
            feats = [feat.reshape(B * S, N, C) for feat in feats]

        if chunk_size is None or chunk_size >= S:
            out_dict = self._forward_impl(feats, H, W, patch_start_idx)
            out_dict = {k: v.reshape(B, S, *v.shape[1:]) for k, v in out_dict.items()}
            return Dict(out_dict)

        # Chunked forward
        out_dicts = []
        for s0 in range(0, S, chunk_size):
            s1 = min(s0 + chunk_size, S)
            out_dict = self._forward_impl(
                [feat[s0:s1] for feat in feats],
                H, W, patch_start_idx,
            )
            out_dicts.append(out_dict)

        out_dict = {
            k: torch.cat([out_dict[k] for out_dict in out_dicts], dim=0)
            for k in out_dicts[0].keys()
        }
        out_dict = {k: v.view(B, S, *v.shape[1:]) for k, v in out_dict.items()}
        return Dict(out_dict)

    def _forward_impl(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Internal forward for single chunk"""
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size

        # 1) 处理四个 stage 的特征
        resized_feats = []
        for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
            x = feats[take_idx][:, patch_start_idx:]  # 跳过 cls token（如果有）
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(B, C, ph, pw)  # [B*S, C, ph, pw]

            # 投影到 out_channels[stage_idx]
            x = self.projects[stage_idx](x)

            # 位置编码
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)

            # 空间对齐
            x = self.resize_layers[stage_idx](x)
            resized_feats.append(x)

        # 2) 特征金字塔融合
        fused = self._fuse(resized_feats)

        # 3) 上采样到最终输出分辨率
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)

        fused = custom_interpolate(
            fused, (h_out, w_out), mode="bilinear", align_corners=True
        )

        if self.pos_embed:
            fused = self._add_pos_embed(fused, W, H)

        # 4) 深度预测头
        fused = self.scratch.output_conv1(fused)
        logits = self.scratch.output_conv2(fused)  # [B*, output_dim, H', W']

        # 根据 output_dim 决定返回内容
        if self.output_dim == 1:
            # 只输出 depth
            depth = self._apply_activation_single(logits.squeeze(1), self.activation)  # [B*, H', W']
            return Dict({"depth": depth})
        else:
            # 输出 depth + confidence
            fmap = logits.permute(0, 2, 3, 1)  # [B*, H', W', output_dim]
            depth = self._apply_activation_single(fmap[..., 0], self.activation)  # [B*, H', W']
            depth_conf = self._apply_activation_single(fmap[..., 1], self.conf_activation)  # [B*, H', W']
            return Dict({
                "depth": depth,
                "depth_conf": depth_conf,
            })

    def _fuse(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """
        Feature pyramid fusion

        Args:
            feats: [l1, l2, l3, l4]，从浅到深四个 level

        Returns:
            fused: 最高分辨率的融合特征
        """
        l1, l2, l3, l4 = feats

        # 通道适配
        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)

        # 自顶向下融合
        # level 4 -> 3
        out = self.scratch.refinenet4(l4_rn, size=l3_rn.shape[2:])

        # level 3 -> 2
        out = self.scratch.refinenet3(out, l3_rn, size=l2_rn.shape[2:])

        # level 2 -> 1
        out = self.scratch.refinenet2(out, l2_rn, size=l1_rn.shape[2:])

        # level 1 (final)
        out = self.scratch.refinenet1(out, l1_rn)

        return out

    def _add_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Simple UV positional embedding"""
        pw, ph = x.shape[-1], x.shape[-2]
        pe = create_uv_grid(pw, ph, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pe = position_grid_to_embed(pe, x.shape[1]) * ratio
        pe = pe.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pe

    def _apply_activation_single(
        self, x: torch.Tensor, activation: str = "linear"
    ) -> torch.Tensor:
        """
        Apply activation to single channel output (depth or confidence)

        Supports: exp / expm1 / expp1 / relu / sigmoid / softplus / tanh / linear
        """
        act = activation.lower() if isinstance(activation, str) else activation

        if act == "exp":
            return torch.exp(x)
        if act == "expm1":
            return torch.expm1(x)
        if act == "expp1":
            return torch.exp(x) + 1
        if act == "relu":
            return torch.relu(x)
        if act == "sigmoid":
            return torch.sigmoid(x)
        if act == "softplus":
            return torch.nn.functional.softplus(x)
        if act == "tanh":
            return torch.tanh(x)

        # Default linear
        return x




class SingleDPT_revise(nn.Module):
    """
    Single-head DPT for depth prediction.

    Compared to DualDPT:
    - Only has the main head (depth prediction)
    - No auxiliary head (ray prediction)
    - More efficient for depth-only tasks
    - Supports output_dim=1 (depth only) or output_dim=2 (depth + confidence)
    - Can load DualDPT's main head pretrained weights (when output_dim=2)

    Architecture:
    - Token pre-norm + per-stage projection
    - Spatial re-sizers to align features
    - Feature pyramid fusion
    - Depth prediction head
    """

    def __init__(
        self,
        dim_in: int,                # 输入 token 的通道数（来自 ViT embedding dim）
        *,
        patch_size: int = 14,       # ViT 的 patch 大小
        output_dim: int = 2,        # 输出通道数：1=只输出depth，2=输出depth+confidence
        activation: str = "exp",    # 深度激活函数
        conf_activation: str = "expp1",  # 置信度激活函数（仅 output_dim=2 时使用）
        features: int = 256,        # DPT 解码器内部通道数
        out_channels: Sequence[int] = (256, 512, 1024, 1024),   # 四个尺度的通道数
        pos_embed: bool = True,     # 是否使用位置编码
        down_ratio: int = 1,        # 最终输出相对原图的下采样倍数
    ) -> None:
        super().__init__()

        # -------------------- configuration --------------------
        self.patch_size = patch_size
        self.output_dim = output_dim
        self.activation = activation
        self.conf_activation = conf_activation
        self.pos_embed = pos_embed
        self.down_ratio = down_ratio

        # 始终认为有 4 个中间层特征（对应 ViT 的 4 个 stage）
        self.intermediate_layer_idx: Tuple[int, int, int, int] = (0, 1, 2, 3)

        # -------------------- token pre-norm + per-stage projection --------------------
        self.norm = nn.LayerNorm(dim_in)        # 对 transformer token 做 LayerNorm
        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )

        # -------------------- spatial re-sizers --------------------
        # 将不同 stage 的特征对齐到统一尺度
        # design: stage strides (x4, x2, x1, /2) relative to patch grid
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(    # x4 上采样
                    out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(    # x2 上采样
                    out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),         # x1
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),  # /2 下采样
            ]
        )

        # -------------------- scratch: stage adapters + fusion --------------------
        self.scratch = _make_scratch(list(out_channels), features, expand=False)

        # Fusion chain
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        # -------------------- depth head --------------------
        head_features_1 = features
        head_features_2 = 32

        # Head neck
        self.scratch.output_conv1 = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
        )

        # Head final projection
        # 使用 output_conv2 这个名字，与 DualDPT 保持一致，方便加载预训练权重
        self.scratch.output_single = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
        )

    def forward(
        self,
        feats: Union[List[torch.Tensor], List[Tuple[torch.Tensor, ...]]],      # 来自 ViT 的 4 个层的输出
        H: int,                         # 原始输入图像高度
        W: int,                         # 原始输入图像宽度
        patch_start_idx: int,           # token 序列中，patch token 的起始索引
        chunk_size: int = 8,            # 沿 S（帧/视角）的 chunk 大小
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            feats: List of 4 tensors [B, S, N, C] from transformer, or List of tuples (tensor, camera_token)
            H, W: 原始图像尺寸
            patch_start_idx: Patch-token start index
            chunk_size: Optional chunking along S for memory

        Returns:
            Dict with keys:
                - "depth": [B, S, H/down_ratio, W/down_ratio] - 深度预测（总是返回）
                - "depth_conf": [B, S, H/down_ratio, W/down_ratio] - 深度置信度（仅 output_dim=2 时返回）
        """
        # 兼容两种格式：List[Tensor] 或 List[Tuple[Tensor, ...]]
        if isinstance(feats[0], tuple):
            B, S, N, C = feats[0][0].shape
            feats = [feat[0].reshape(B * S, N, C) for feat in feats]
        else:
            B, S, N, C = feats[0].shape
            feats = [feat.reshape(B * S, N, C) for feat in feats]

        if chunk_size is None or chunk_size >= S:
            out_dict = self._forward_impl(feats, H, W, patch_start_idx)
            out_dict = {k: v.reshape(B, S, *v.shape[1:]) for k, v in out_dict.items()}
            return Dict(out_dict)

        # Chunked forward
        out_dicts = []
        for s0 in range(0, S, chunk_size):
            s1 = min(s0 + chunk_size, S)
            out_dict = self._forward_impl(
                [feat[s0:s1] for feat in feats],
                H, W, patch_start_idx,
            )
            out_dicts.append(out_dict)

        out_dict = {
            k: torch.cat([out_dict[k] for out_dict in out_dicts], dim=0)
            for k in out_dicts[0].keys()
        }
        out_dict = {k: v.view(B, S, *v.shape[1:]) for k, v in out_dict.items()}
        return Dict(out_dict)

    def _forward_impl(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
    ) -> Dict[str, torch.Tensor]:
        """Internal forward for single chunk"""
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size

        # 1) 处理四个 stage 的特征
        resized_feats = []
        for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
            x = feats[take_idx][:, patch_start_idx:]  # 跳过 cls token（如果有）
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(B, C, ph, pw)  # [B*S, C, ph, pw]

            # 投影到 out_channels[stage_idx]
            x = self.projects[stage_idx](x)

            # 位置编码
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)

            # 空间对齐
            x = self.resize_layers[stage_idx](x)
            resized_feats.append(x)

        # 2) 特征金字塔融合
        fused = self._fuse(resized_feats)

        # 3) 上采样到最终输出分辨率
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)

        fused = custom_interpolate(
            fused, (h_out, w_out), mode="bilinear", align_corners=True
        )

        if self.pos_embed:
            fused = self._add_pos_embed(fused, W, H)

        # 4) 深度预测头
        fused = self.scratch.output_conv1(fused)
        logits = self.scratch.output_single(fused)  # [B*, output_dim, H', W']

        # 根据 output_dim 决定返回内容
        if self.output_dim == 1:
            # 只输出 depth
            depth = self._apply_activation_single(logits.squeeze(1), self.activation)  # [B*, H', W']
            return Dict({"depth": depth})
        else:
            # 输出 depth + confidence
            fmap = logits.permute(0, 2, 3, 1)  # [B*, H', W', output_dim]
            depth = self._apply_activation_single(fmap[..., 0], self.activation)  # [B*, H', W']
            depth_conf = self._apply_activation_single(fmap[..., 1], self.conf_activation)  # [B*, H', W']
            return Dict({
                "depth": depth,
                "depth_conf": depth_conf,
            })

    def _fuse(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """
        Feature pyramid fusion

        Args:
            feats: [l1, l2, l3, l4]，从浅到深四个 level

        Returns:
            fused: 最高分辨率的融合特征
        """
        l1, l2, l3, l4 = feats

        # 通道适配
        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)

        # 自顶向下融合
        # level 4 -> 3
        out = self.scratch.refinenet4(l4_rn, size=l3_rn.shape[2:])

        # level 3 -> 2
        out = self.scratch.refinenet3(out, l3_rn, size=l2_rn.shape[2:])

        # level 2 -> 1
        out = self.scratch.refinenet2(out, l2_rn, size=l1_rn.shape[2:])

        # level 1 (final)
        out = self.scratch.refinenet1(out, l1_rn)

        return out

    def _add_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Simple UV positional embedding"""
        pw, ph = x.shape[-1], x.shape[-2]
        pe = create_uv_grid(pw, ph, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pe = position_grid_to_embed(pe, x.shape[1]) * ratio
        pe = pe.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pe

    def _apply_activation_single(
        self, x: torch.Tensor, activation: str = "linear"
    ) -> torch.Tensor:
        """
        Apply activation to single channel output (depth or confidence)

        Supports: exp / expm1 / expp1 / relu / sigmoid / softplus / tanh / linear
        """
        act = activation.lower() if isinstance(activation, str) else activation

        if act == "exp":
            return torch.exp(x)
        if act == "expm1":
            return torch.expm1(x)
        if act == "expp1":
            return torch.exp(x) + 1
        if act == "relu":
            return torch.relu(x)
        if act == "sigmoid":
            return torch.sigmoid(x)
        if act == "softplus":
            return torch.nn.functional.softplus(x)
        if act == "tanh":
            return torch.tanh(x)

        # Default linear
        return x

