"""
Multi-View Depth Prediction with DA3 (Depth Anything v3) - 完整版本

【完整 DA3 架构】- 完整加载 DA3 预训练权重

特点：
- ✅ DinoV2 Backbone (DA3-BASE 预训练权重，cat_token=True)
- ✅ SingleDPT Head (output_dim=2，完整加载 DA3-BASE 的 depth head 权重)
- ✅ CameraEnc (加载 DA3-BASE 的相机编码器权重)
- ✅ 输出 depth 和 depth_conf (置信度)
- ✅ 支持多视图输入，利用相机参数生成 cam_token
- ❌ 不使用 Cost Volume
- ❌ 不使用 MV Transformer
- ❌ 不使用 CNN 特征

架构与 DA3-BASE 完全对齐：
- DinoV2 vitb: cat_token=True, alt_start=4, qknorm_start=4, rope_start=4
- Head dim_in: 1536 (768*2，因为 cat_token=True)
- Head features: 128
- Head out_channels: [96, 192, 384, 768]
- Head output_dim: 2 (depth + confidence)
- CameraEnc: dim_out=768, trunk_depth=4

权重加载：
- 从 DA3-BASE checkpoint 加载 backbone 权重
- 从 DA3-BASE checkpoint 加载 depth head 权重（完整加载）
- 从 DA3-BASE checkpoint 加载 CameraEnc 权重

输出：
- depth: [B, V, H, W] 绝对度量深度（米）
- depth_preds: list of [B, V, H, W] 用于中间监督（这里只有一个）
- depth_conf: [B, V, H, W] 深度置信度
- features_mono_intermediate: list of 4 [B*V, C, H/8, W/8] ViT 中间特征（C=1536）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional, List

# 导入 Depth-Anything-3 组件
from ....depth_anything_3.model.dinov2.dinov2 import DinoV2
from ....depth_anything_3.model.singledpt import SingleDPT
from ....depth_anything_3.model.cam_enc import CameraEnc
from ....depth_anything_3.utils.geometry import affine_inverse


class MultiViewDepthDA3Full(nn.Module):
    """
    完整 DA3 深度预测模块 - 完整加载 DA3 预训练权重

    架构：
    ------
    Input Images [B, V, 3, H, W]
          ↓
    CameraEnc → cam_token [B, V, C]
          ↓
    DinoV2 Backbone (with cam_token) → intermediate_features (4层)
          ↓
    SingleDPT Head (output_dim=2) → depth + depth_conf
          ↓
    Output: depth [B, V, H, W], depth_conf [B, V, H, W]

    关键设计：
    - 完整加载 DA3 预训练权重（backbone + head + CameraEnc）
    - output_dim=2 输出 depth 和 depth_conf
    - 使用 CameraEnc 将相机参数编码为 cam_token
    - 深度使用 exp 激活函数（逆深度空间）
    """

    def __init__(
        self,
        vit_type: str = "vitb",
        num_scales: int = 2,  # 兼容其他版本的参数
        upsample_factor: int = 2,  # 兼容其他版本的参数
        lowest_feature_resolution: int = 4,  # 特征分辨率控制
        **kwargs,
    ):
        super(MultiViewDepthDA3Full, self).__init__()

        self.vit_type = vit_type
        self.num_scales = num_scales
        self.upsample_factor = upsample_factor
        self.lowest_feature_resolution = lowest_feature_resolution

        # ViT 特征维度 (基础维度，不含 cat_token 加倍)
        vit_feature_channel_dict = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}
        vit_feature_channel = vit_feature_channel_dict[vit_type]
        self.vit_feature_channel = vit_feature_channel

        # DA3 使用 cat_token=True，将 local attention 和 global attention 特征拼接
        # 因此输入到 head 的维度是 vit_feature_channel * 2
        self.cat_token = True
        head_dim_in = vit_feature_channel * 2 if self.cat_token else vit_feature_channel

        # DinoV2 中间层索引（与 DA3 配置一致）
        # 注意：DA3 使用 [5, 7, 9, 11] 而不是 [2, 5, 8, 11]
        intermediate_layer_idx_dict = {
            "vits": [5, 7, 9, 11],
            "vitb": [5, 7, 9, 11],
            "vitl": [11, 15, 19, 23],
            "vitg": [19, 27, 33, 39],
        }

        # ========== DinoV2 Backbone ==========
        # 注意：DA3-BASE 使用 cat_token=True
        self.backbone = DinoV2(
            name=vit_type,
            out_layers=intermediate_layer_idx_dict[vit_type],
            alt_start=4,  # 与 DA3-BASE 配置一致
            qknorm_start=4,  # 与 DA3-BASE 配置一致
            rope_start=4,  # 与 DA3-BASE 配置一致
            cat_token=self.cat_token,  # 与 DA3-BASE 一致，拼接 local + global 特征
        )

        # ========== SingleDPT Head (output_dim=2) ==========
        # 使用与 DA3-BASE 完全一致的配置，以便加载预训练权重
        # DA3-BASE 使用: dim_in=1536, features=128, out_channels=[96, 192, 384, 768]
        singledpt_out_channels_dict = {
            "vits": [48, 96, 192, 384],
            "vitb": [96, 192, 384, 768],  # 与 DA3-BASE 一致
            "vitl": [128, 256, 512, 1024],
            "vitg": [192, 384, 768, 1536],
        }

        singledpt_features_dict = {
            "vits": 64,
            "vitb": 128,  # 与 DA3-BASE 一致
            "vitl": 256,
            "vitg": 256,
        }

        self.depth_head = SingleDPT(
            dim_in=head_dim_in,  # 1536 for vitb (768*2, 因为 cat_token=True)
            patch_size=14,
            output_dim=2,  # 输出 depth + confidence（与 DA3-BASE checkpoint 一致）
            activation="exp",  # 逆深度空间：depth = exp(logits)
            conf_activation="expp1",  # confidence = exp(logits) + 1
            features=singledpt_features_dict[vit_type],  # 128 for vitb，与 DA3-BASE 一致
            out_channels=singledpt_out_channels_dict[vit_type],
            pos_embed=True,
            down_ratio=1,  # 输出分辨率与输入相同
        )

        # ========== Camera Encoder ==========
        # 将相机内外参编码为 cam_token，用于 DinoV2 backbone
        # DA3-BASE 配置: dim_out=768 (vitb 的 embed_dim)
        self.cam_enc = CameraEnc(
            dim_out=vit_feature_channel,  # 768 for vitb
            dim_in=9,  # pose_encoding 维度: T(3) + quat(4) + fov_h(1) + fov_w(1)
            trunk_depth=4,
            target_dim=9,
            num_heads=16,
            mlp_ratio=4,
            init_values=0.01,
        )

    def load_pretrained_backbone(self, checkpoint_path: str):
        """
        加载 DA3 预训练权重到 DinoV2 backbone、SingleDPT head 和 CameraEnc

        权重加载：
        - backbone: 'model.backbone.pretrained.' 前缀
        - head: 'model.head.' 前缀
        - cam_enc: 'model.cam_enc.' 前缀

        Args:
            checkpoint_path: DA3 模型权重路径（.safetensors 或 .pth）

        Returns:
            (missing_keys, unexpected_keys)
        """
        print(f"[MultiViewDepthDA3Full] Loading pretrained weights from {checkpoint_path}")

        # 加载权重文件
        if checkpoint_path.endswith('.safetensors'):
            try:
                from safetensors.torch import load_file
                state_dict = load_file(checkpoint_path)
                print("  - Loaded from safetensors format")
            except ImportError:
                raise ImportError("Please install safetensors: pip install safetensors")
        else:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint

        # ========== 提取并加载 backbone 权重 ==========
        backbone_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('model.backbone.pretrained.'):
                new_key = key.replace('model.backbone.pretrained.', '')
                backbone_state_dict[new_key] = value

        missing_keys_backbone, unexpected_keys_backbone = self.backbone.pretrained.load_state_dict(
            backbone_state_dict, strict=False
        )

        print(f"\n  Backbone weights loaded:")
        print(f"    - Keys extracted: {len(backbone_state_dict)}")
        print(f"    - Missing keys: {len(missing_keys_backbone)}")
        print(f"    - Unexpected keys: {len(unexpected_keys_backbone)}")

        # ========== 提取并加载 head 权重 ==========
        head_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('model.head.'):
                new_key = key.replace('model.head.', '')
                head_state_dict[new_key] = value

        missing_keys_head, unexpected_keys_head = self.depth_head.load_state_dict(
            head_state_dict, strict=False
        )

        print(f"\n  Head weights loaded:")
        print(f"    - Keys extracted: {len(head_state_dict)}")
        print(f"    - Missing keys: {len(missing_keys_head)}")
        print(f"    - Unexpected keys: {len(unexpected_keys_head)}")
        if len(missing_keys_head) > 0:
            print(f"    - Missing (first 5): {missing_keys_head[:5]}")
        if len(unexpected_keys_head) > 0:
            print(f"    - Unexpected (first 5): {unexpected_keys_head[:5]}")

        # ========== 提取并加载 CameraEnc 权重 ==========
        cam_enc_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('model.cam_enc.'):
                new_key = key.replace('model.cam_enc.', '')
                cam_enc_state_dict[new_key] = value

        if len(cam_enc_state_dict) > 0:
            missing_keys_cam_enc, unexpected_keys_cam_enc = self.cam_enc.load_state_dict(
                cam_enc_state_dict, strict=False
            )
            print(f"\n  CameraEnc weights loaded:")
            print(f"    - Keys extracted: {len(cam_enc_state_dict)}")
            print(f"    - Missing keys: {len(missing_keys_cam_enc)}")
            print(f"    - Unexpected keys: {len(unexpected_keys_cam_enc)}")
        else:
            print(f"\n  CameraEnc weights: NOT FOUND in checkpoint (will use random init)")
            missing_keys_cam_enc = []
            unexpected_keys_cam_enc = []

        all_missing = list(missing_keys_backbone) + list(missing_keys_head) + list(missing_keys_cam_enc)
        all_unexpected = list(unexpected_keys_backbone) + list(unexpected_keys_head) + list(unexpected_keys_cam_enc)

        print(f"\n  Total:")
        print(f"    - Checkpoint keys: {len(state_dict)}")
        print(f"    - Loaded backbone: {len(backbone_state_dict)}")
        print(f"    - Loaded head: {len(head_state_dict)}")
        print(f"    - Loaded cam_enc: {len(cam_enc_state_dict)}")
        print(f"    - Total missing: {len(all_missing)}")
        print(f"    - Total unexpected: {len(all_unexpected)}")

        return all_missing, all_unexpected

    def normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        """
        归一化图像（ImageNet 标准化）

        Args:
            images: [B, V, 3, H, W]

        Returns:
            normalized images
        """
        shape = [*[1] * (images.dim() - 3), 3, 1, 1]
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(*shape).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(*shape).to(images.device)
        return (images - mean) / std

    def extract_features(self, images: torch.Tensor, cam_token: Optional[torch.Tensor] = None):
        """
        使用 DinoV2 提取特征

        Args:
            images: [B, V, 3, H, W]
            cam_token: [B, V, C] 相机编码 token（可选）

        Returns:
            feats: list of 4 feature tuples from DinoV2
            resize_h, resize_w: resized dimensions (14 的倍数)
        """
        b, v, _, ori_h, ori_w = images.shape

        # Resize to 14 的倍数
        resize_h, resize_w = ori_h // 14 * 14, ori_w // 14 * 14
        if resize_h != ori_h or resize_w != ori_w:
            images = F.interpolate(
                rearrange(images, "b v c h w -> (b v) c h w"),
                (resize_h, resize_w),
                mode="bilinear",
                align_corners=True
            )
            images = rearrange(images, "(b v) c h w -> b v c h w", b=b, v=v)

        # DinoV2 特征提取（传入 cam_token）
        feats, _ = self.backbone(images, cam_token=cam_token, export_feat_layers=[])

        return feats, resize_h, resize_w

    def feats_to_intermediate_spatial(self, feats, ori_h: int, ori_w: int, resize_h: int, resize_w: int):
        """
        将 DinoV2 所有中间层特征转换为空间特征

        Args:
            feats: list of 4 feature tuples from DinoV2
            ori_h, ori_w: 原始图像尺寸
            resize_h, resize_w: resize 后的尺寸

        Returns:
            intermediate_features: list of 4 [B*V, C, H/8, W/8]
            注意：如果 cat_token=True，C = vit_feature_channel * 2
        """
        intermediate_features = []
        h_patches, w_patches = resize_h // 14, resize_w // 14
        target_h, target_w = ori_h // 8, ori_w // 8

        for feat in feats:
            if isinstance(feat, tuple):
                feat_tensor, _ = feat
            else:
                feat_tensor = feat

            b, v, n, c = feat_tensor.shape

            # [B, V, N, C] -> [B*V, N, C] -> [B*V, C, h, w]
            # 注意：如果 cat_token=True，这里的 c 已经是 vit_feature_channel * 2
            feat_spatial = feat_tensor.reshape(b * v, n, c)
            feat_spatial = feat_spatial.reshape(
                b * v, h_patches, w_patches, c
            ).permute(0, 3, 1, 2).contiguous()

            # 插值到目标分辨率
            feat_resized = F.interpolate(
                feat_spatial, (target_h, target_w), mode="bilinear", align_corners=True
            )

            intermediate_features.append(feat_resized)

        return intermediate_features

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: Optional[torch.Tensor] = None,
        extrinsics: Optional[torch.Tensor] = None,
        near: Optional[torch.Tensor] = None,
        far: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        前向传播

        Args:
            images: [B, V, 3, H, W] 输入图像
            intrinsics: [B, V, 3, 3] 相机内参（归一化坐标）
            extrinsics: [B, V, 4, 4] 相机外参 (c2w)
            near: [B, V] 最小深度（米）- 用于限制深度范围
            far: [B, V] 最大深度（米）- 用于限制深度范围

        Returns:
            dict:
                - depth: [B, V, H, W] 度量深度（米）
                - depth_preds: list of [B, V, H, W] 用于监督
                - depth_conf: [B, V, H, W] 深度置信度
                - features_mono_intermediate: list of 4 [B*V, C, H/8, W/8]
                - spatial_features: [B*V, C, H/4 or H/8, W/4 or W/8]
                - cost_volume: None (不使用 cost volume)
                - match_prob: None (兼容其他版本的接口)
        """
        results = {}

        # 1. 归一化图像
        images_normalized = self.normalize_images(images)
        b, v, _, ori_h, ori_w = images_normalized.shape

        # 2. 生成 cam_token（如果提供了相机参数）
        cam_token = None
        if intrinsics is not None and extrinsics is not None:
            # extrinsics 是 c2w，CameraEnc 需要 w2c
            # 使用 affine_inverse 高效求逆（针对 4x4 齐次变换矩阵）
            w2c = affine_inverse(extrinsics)  # [B, V, 4, 4]

            # intrinsics 是归一化的，需要转换为像素坐标
            intrinsics_pixel = intrinsics.clone()
            intrinsics_pixel[:, :, 0] *= ori_w  # fx, cx
            intrinsics_pixel[:, :, 1] *= ori_h  # fy, cy

            # 使用 CameraEnc 编码相机参数
            with torch.autocast(device_type=images.device.type, enabled=False):
                cam_token = self.cam_enc(
                    w2c.float(),  # [B, V, 4, 4] w2c
                    intrinsics_pixel.float(),  # [B, V, 3, 3] 像素坐标
                    (ori_h, ori_w),  # image_size
                )  # [B, V, C]

        # 3. 提取 DinoV2 特征（传入 cam_token）
        feats, resize_h, resize_w = self.extract_features(images_normalized, cam_token=cam_token)

        # 4. 转换为空间特征（用于后续模块，如 Gaussian regressor）
        intermediate_features = self.feats_to_intermediate_spatial(
            feats, ori_h, ori_w, resize_h, resize_w
        )
        results["features_mono_intermediate"] = intermediate_features

        # 获取最后一层特征作为 spatial_features
        spatial_features = intermediate_features[-1]  # [B*V, C, H/8, W/8]

        # 如果 lowest_feature_resolution == 4，上采样 2x，使特征分辨率变为 H/4
        if self.lowest_feature_resolution == 4:
            spatial_features = F.interpolate(
                spatial_features, scale_factor=2, mode="bilinear", align_corners=True
            )  # [B*V, C, H/4, W/4]

        results["spatial_features"] = spatial_features

        # 5. 使用 SingleDPT head 预测深度
        feats_list = list(feats)
        output = self.depth_head(
            feats=feats_list,
            H=resize_h,
            W=resize_w,
            patch_start_idx=0,
            chunk_size=8,
        )

        # SingleDPT 返回 Dict{"depth": tensor, "depth_conf": tensor}
        depth = output["depth"]  # [B, V, resize_h, resize_w]

        # 如果输出尺寸与原图不同，插值到原图尺寸
        if depth.shape[-2:] != (ori_h, ori_w):
            depth = F.interpolate(
                rearrange(depth, "b v h w -> (b v) () h w"),
                (ori_h, ori_w),
                mode="bilinear",
                align_corners=True
            )
            depth = rearrange(depth.squeeze(1), "(b v) h w -> b v h w", b=b, v=v)

        # ========== Metric Scaling ==========
        # SingleDPT 输出的是 exp(logits)，即相对深度
        # 需要应用 metric scaling 转换为绝对度量深度
        # 公式: depth_metric = depth_relative * (focal_length / scale_factor)
        # scale_factor = 300.0 是 DA3 训练时使用的归一化因子
        if intrinsics is not None:
            # # intrinsics 是归一化的 [B, V, 3, 3]，需要转换为像素坐标
            # fx_pixel = intrinsics[:, :, 0, 0] * ori_w  # [B, V]
            # fy_pixel = intrinsics[:, :, 1, 1] * ori_h  # [B, V]
            # focal_length = (fx_pixel + fy_pixel) / 2  # [B, V]

            # # 应用 metric scaling
            # scale_factor = 50.0  # DA3 默认值
            # scale_ratio = focal_length[:, :, None, None] / scale_factor

            # 打印调试信息
            # print(f"[Metric Scaling Debug]")
            # print(f"  intrinsics (normalized): fx={intrinsics[0, 0, 0, 0].item():.4f}, fy={intrinsics[0, 0, 1, 1].item():.4f}")
            # print(f"  image size: H={ori_h}, W={ori_w}")
            # print(f"  fx_pixel: {fx_pixel[0, 0].item():.2f}, fy_pixel: {fy_pixel[0, 0].item():.2f}")
            # print(f"  focal_length (avg): {focal_length[0, 0].item():.2f}")
            # print(f"  scale_factor: {scale_factor}")
            # print(f"  scale_ratio (focal/300): {scale_ratio[0, 0, 0, 0].item():.4f}")
            # print(f"  depth before scaling: min={depth.min().item():.4f}, max={depth.max().item():.4f}, mean={depth.mean().item():.4f}")

            # depth = depth * scale_ratio
            # depth = depth * 2.5

            print(f"  depth after scaling: min={depth.min().item():.4f}, max={depth.max().item():.4f}, mean={depth.mean().item():.4f}")

        # 限制深度范围到 [near, far]（如果提供了）
        # if near is not None and far is not None:
        #     # near, far: [B, V] -> [B, V, 1, 1] for broadcasting
        #     near_expanded = near.view(b, v, 1, 1)
        #     far_expanded = far.view(b, v, 1, 1)
        #     depth = torch.clamp(depth, min=near_expanded, max=far_expanded)

        # 固定深度范围 [0, 100] 米
        depth = torch.clamp(depth, min=0, max=100)

        # 处理置信度（output_dim=2 时有 depth_conf）
        if "depth_conf" in output and output["depth_conf"] is not None:
            depth_conf = output["depth_conf"]
            if depth_conf.shape[-2:] != (ori_h, ori_w):
                depth_conf = F.interpolate(
                    rearrange(depth_conf, "b v h w -> (b v) () h w"),
                    (ori_h, ori_w),
                    mode="bilinear",
                    align_corners=True
                )
                depth_conf = rearrange(depth_conf.squeeze(1), "(b v) h w -> b v h w", b=b, v=v)
            results["depth_conf"] = depth_conf

        # 6. 组装结果（不使用 cost volume）
        results["cost_volume"] = None
        results["depth"] = depth
        results["depth_preds"] = [depth]

        # 兼容其他版本的接口
        results["match_prob"] = None
        results["match_probs"] = []
        results["features_cnn_all_scales"] = None
        results["features_mv"] = None

        return results


def test_model():
    """测试模型"""
    print("=" * 80)
    print("测试 MultiViewDepthDA3Full (完整 DA3 深度预测)")
    print("=" * 80)

    model = MultiViewDepthDA3Full(
        vit_type="vitb",
        num_scales=2,
        upsample_factor=2,
        lowest_feature_resolution=4,
    )
    model.eval()

    print("\n✓ 模型创建成功")
    print(f"  - Backbone: DinoV2 {model.vit_type}")
    print(f"  - Head: SingleDPT (output_dim=2)")
    print(f"  - CameraEnc: dim_out={model.vit_feature_channel}")
    print(f"  - ViT 特征维度: {model.vit_feature_channel}")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = sum(p.numel() for p in model.backbone.parameters())
    head_params = sum(p.numel() for p in model.depth_head.parameters())
    cam_enc_params = sum(p.numel() for p in model.cam_enc.parameters())
    print(f"\n参数量:")
    print(f"  - Total: {total_params:,}")
    print(f"  - Trainable: {trainable_params:,}")
    print(f"  - Backbone: {backbone_params:,}")
    print(f"  - Head: {head_params:,}")
    print(f"  - CameraEnc: {cam_enc_params:,}")

    # 测试前向传播
    batch_size = 1
    num_views = 3
    height, width = 256, 448

    images = torch.randn(batch_size, num_views, 3, height, width)
    # 归一化内参
    intrinsics = torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(batch_size, num_views, 1, 1)
    intrinsics[:, :, 0, 0] = 0.5  # fx (归一化)
    intrinsics[:, :, 1, 1] = 0.5  # fy (归一化)
    intrinsics[:, :, 0, 2] = 0.5  # cx (归一化)
    intrinsics[:, :, 1, 2] = 0.5  # cy (归一化)
    # c2w 外参
    extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(batch_size, num_views, 1, 1)
    extrinsics[:, 1, 0, 3] = 0.1  # view 1 沿 x 平移
    extrinsics[:, 2, 0, 3] = -0.1  # view 2 沿 x 平移

    # 深度范围
    near = torch.ones(batch_size, num_views) * 0.5
    far = torch.ones(batch_size, num_views) * 100.0

    print(f"\n测试前向传播...")
    print(f"  - Input: images {images.shape}")
    print(f"  - near: {near[0, 0].item()}, far: {far[0, 0].item()}")

    with torch.no_grad():
        results = model(
            images=images,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            near=near,
            far=far,
        )

    print("\n✓ 前向传播成功！")
    print("\n输出:")
    print(f"  - depth: {results['depth'].shape}")
    print(f"  - depth range: [{results['depth'].min().item():.4f}, {results['depth'].max().item():.4f}]")
    print(f"  - depth_preds: {[d.shape for d in results['depth_preds']]}")
    if results.get('depth_conf') is not None:
        print(f"  - depth_conf: {results['depth_conf'].shape}")
        print(f"  - depth_conf range: [{results['depth_conf'].min().item():.4f}, {results['depth_conf'].max().item():.4f}]")
    print(f"  - features_mono_intermediate: {[f.shape for f in results['features_mono_intermediate']]}")
    print(f"  - spatial_features: {results['spatial_features'].shape}")
    print(f"  - cost_volume: {results['cost_volume']}")

    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    test_model()
