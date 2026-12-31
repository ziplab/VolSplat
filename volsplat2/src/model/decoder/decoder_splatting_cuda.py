from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from ...dataset import DatasetCfg
from ..types import Gaussians
from .cuda_splatting import DepthRenderingMode, render_cuda, render_depth_cuda
from .decoder import Decoder, DecoderOutput


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]
    render_view_chunk_size: int = 2
    render_activation_checkpoint: bool = True
    gsplat_packed: bool = False
    # gsplat's own defaults.  Restated here, and defaulted to the same values,
    # so that turning either one off is a configuration line in a run's own
    # config rather than an edit to the renderer -- and so that every sealed
    # checkpoint keeps rendering bit-for-bit.  See render_cuda for what they do
    # and report 20.6.5 for why Arm W is sensitive to them and the
    # pixel-aligned control is not.
    gsplat_rasterize_mode: Literal["classic", "antialiased"] = "classic"
    gsplat_eps2d: float = 0.3
    gsplat_depth_mode: Literal["D", "ED"] = "D"
    gsplat_radius_clip: float = 0.0


class DecoderSplattingCUDA(Decoder[DecoderSplattingCUDACfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderSplattingCUDACfg,
        dataset_cfg: DatasetCfg,
    ) -> None:
        super().__init__(cfg, dataset_cfg)
        if cfg.render_view_chunk_size <= 0:
            raise ValueError(
                "render_view_chunk_size must be positive, got "
                f"{cfg.render_view_chunk_size}"
            )
        rasterize_mode = getattr(cfg, "gsplat_rasterize_mode", "classic")
        if rasterize_mode not in ("classic", "antialiased"):
            raise ValueError(
                "gsplat_rasterize_mode must be classic or antialiased, got "
                f"{rasterize_mode!r}"
            )
        # Zero is the meaningful lower end -- it turns the dilation off
        # entirely -- so this is >= rather than >.  A negative value would
        # shrink the projected covariance and can make it indefinite.
        if float(getattr(cfg, "gsplat_eps2d", 0.3)) < 0.0:
            raise ValueError(
                f"gsplat_eps2d must be non-negative, got {cfg.gsplat_eps2d}"
            )
        self.register_buffer(
            "background_color",
            torch.tensor(dataset_cfg.background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
    ) -> DecoderOutput:
        b, v, _, _ = extrinsics.shape  # b = 2, v = 8

        # render_cuda now returns (color, depth) tuple with multi-view batching
        color, depth = render_cuda(
            rearrange(extrinsics, "b v i j -> (b v) i j"),   # [2, 8, 4, 4] -> [16, 4, 4]
            rearrange(intrinsics, "b v i j -> (b v) i j"),   # [2, 8, 3, 3] -> [16, 3, 3]
            rearrange(near, "b v -> (b v)"),  # [2, 8] -> [16]
            rearrange(far, "b v -> (b v)"),   # [2, 8] -> [16]
            image_shape,
            repeat(self.background_color, "c -> (b v) c", b=b, v=v),
            gaussians.means,
            gaussians.scales,
            gaussians.rotations,
            gaussians.harmonics,
            gaussians.opacities,
            num_views=v,  # Enable multi-view batching
            view_chunk_size=self.cfg.render_view_chunk_size,
            activation_checkpoint=(
                self.training and self.cfg.render_activation_checkpoint
            ),
            packed=self.cfg.gsplat_packed,
            render_depth=depth_mode is not None,
            rasterize_mode=getattr(self.cfg, "gsplat_rasterize_mode", "classic"),
            eps2d=float(getattr(self.cfg, "gsplat_eps2d", 0.3)),
            depth_render_mode=str(getattr(self.cfg, "gsplat_depth_mode", "D")),
            radius_clip=float(getattr(self.cfg, "gsplat_radius_clip", 0.0)),
        )
        color = rearrange(color, "(b v) c h w -> b v c h w", b=b, v=v)

        # If depth_mode is specified, apply the depth mode transformation
        if depth_mode is not None:
            assert depth is not None
            depth = rearrange(depth, "(b v) h w -> b v h w", b=b, v=v)
            # Apply depth mode if not already "depth"
            if depth_mode == "disparity":
                depth = 1.0 / (depth + 1e-8)
            elif depth_mode == "log":
                far_expanded = rearrange(far, "b v -> b v 1 1")
                near_expanded = rearrange(near, "b v -> b v 1 1")
                depth = depth.clamp(min=near_expanded, max=far_expanded).log()
            elif depth_mode == "relative_disparity":
                disp = 1.0 / (depth + 1e-8)
                disp_min = disp.view(b, v, -1).min(dim=-1, keepdim=True)[0].unsqueeze(-1)
                disp_max = disp.view(b, v, -1).max(dim=-1, keepdim=True)[0].unsqueeze(-1)
                depth = (disp - disp_min) / (disp_max - disp_min + 1e-8)
        else:
            depth = None

        return DecoderOutput(color, depth)

    def render_depth(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        mode: DepthRenderingMode = "depth",
        activation_checkpoint: bool = False,
    ) -> Float[Tensor, "batch view height width"]:
        # `activation_checkpoint` defaults to False so that every sealed caller
        # -- all of which render depth under no_grad for visualisation -- keeps
        # its exact behaviour.  The depth distillation loss is the one caller
        # that renders inside the graph, and it turns this on.
        b, v, _, _ = extrinsics.shape
        result = render_depth_cuda(
            rearrange(extrinsics, "b v i j -> (b v) i j"),
            rearrange(intrinsics, "b v i j -> (b v) i j"),
            rearrange(near, "b v -> (b v)"),
            rearrange(far, "b v -> (b v)"),
            image_shape,
            gaussians.means,
            gaussians.scales,
            gaussians.rotations,
            gaussians.opacities,
            mode=mode,
            num_views=v,  # Enable multi-view batching
            view_chunk_size=self.cfg.render_view_chunk_size,
            activation_checkpoint=activation_checkpoint,
            packed=self.cfg.gsplat_packed,
            rasterize_mode=getattr(self.cfg, "gsplat_rasterize_mode", "classic"),
            eps2d=float(getattr(self.cfg, "gsplat_eps2d", 0.3)),
            depth_render_mode=str(getattr(self.cfg, "gsplat_depth_mode", "D")),
        )
        return rearrange(result, "(b v) h w -> b v h w", b=b, v=v)
