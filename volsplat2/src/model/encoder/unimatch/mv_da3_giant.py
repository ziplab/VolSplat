"""Adapt the released DA3-GIANT frontend to VolSplat's depth interface.

Section 20.17.3 makes the frontend a *decision* rather than an assumption: if
the 21k pixel-aligned control still trails the DA3 bar, the voxel work has to be
re-run on the frontend that clears it.  Constraint 2 of that section forbids
changing anything else while the frontend changes, so this module is written to
be a drop-in for :class:`MultiViewDepthVGGTOmega`: same constructor keywords,
same ``forward`` signature, same returned key set, and — critically — the *same*
metric-scale recovery (:func:`compute_metric_scale_with_fallback`), so the depth
handed to the voxeliser is produced by an identical procedure in both arms.

Three things genuinely differ, and each is declared rather than hidden:

* **Patch size and processing grid.**  DA3 is a 14-pixel-patch ViT and the
  released weights were trained at ``process_res=504``; the encoder's images are
  resized onto that grid and the outputs resized back.  The resize is a pure
  per-axis rescale, so *normalized* intrinsics are unchanged by it.
* **Feature width.**  ``cat_token: True`` on a ViT-g gives 3072-channel
  intermediate tokens against Omega's 2048, so a DA3 experiment must declare
  ``vggt_feature_dim: 3072``.  The width lands in the projection layer only.
* **Camera conditioning.**  DA3 takes the context cameras as input.  It is fed
  the same dataset extrinsics the projection path already uses, matching the
  ``camera_conditioning: sealed`` setting of the 20.098975 comparator.

Keys that only exist because Omega produces them (``sim3_*``) are returned as
honest zeros with ``geometry_mode`` restricted to the dataset-camera path, not
as fabricated values.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.model.encoder.unimatch.mv_vggt_omega import compute_metric_scale_with_fallback

PATCH_SIZE = 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = _REPO_ROOT / "src" / "depth_anything_3" / "configs" / "da3-giant.yaml"
DEFAULT_WEIGHTS = Path(
    "pretrained/DA3-GIANT"
    "/snapshots/7cd62ae9315b9dff094d2d300e4ad012640607dd/model.safetensors"
)
# ``DualDPT`` names the depth head from config; the released giant config calls
# it ``depth``, and the matched-v1 comparator reads the same attribute.
DEPTH_HEAD_NAME = "depth"


def nearest_multiple(value: int, patch: int = PATCH_SIZE) -> int:
    down = (value // patch) * patch
    up = down + patch
    return up if abs(up - value) <= abs(value - down) else down


def processed_shape(image_shape: tuple[int, int], process_res: int) -> tuple[int, int]:
    """DA3's ``upper_bound_resize`` sizing.

    Deliberately duplicated from the matched-v1 adapter rather than imported:
    importing the adapter would drag the evaluation harness into the training
    graph.  ``test_da3_giant_frontend.py`` pins the two implementations equal so
    the duplication cannot drift, which is the property that actually matters —
    the training frontend and the 20.098975 comparator must see one grid.
    """

    height, width = image_shape
    scale = process_res / float(max(height, width))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    return (
        max(PATCH_SIZE, nearest_multiple(resized_h)),
        max(PATCH_SIZE, nearest_multiple(resized_w)),
    )


def to_homogeneous(matrix: torch.Tensor) -> torch.Tensor:
    """Pad DA3's ``[..., 3, 4]`` camera matrices to ``[..., 4, 4]``.

    ``pose_encoding_to_extri_intri`` returns a 3x4 stack; every geometry helper
    on VolSplat's side is written against 4x4, and slicing a missing bottom row
    fails silently rather than loudly.
    """

    if matrix.shape[-2:] == (4, 4):
        return matrix
    if matrix.shape[-2:] != (3, 4):
        raise ValueError(f"expected a [..., 3, 4] or [..., 4, 4] matrix, got {tuple(matrix.shape)}")
    bottom = matrix.new_zeros(matrix.shape[:-2] + (1, 4))
    bottom[..., 0, 3] = 1.0
    return torch.cat([matrix, bottom], dim=-2)


def affine_inverse(matrix: torch.Tensor) -> torch.Tensor:
    rotation = matrix[..., :3, :3]
    translation = matrix[..., :3, 3:]
    tail = matrix[..., 3:, :]
    inverted = torch.cat([rotation.mT, -rotation.mT @ translation], dim=-1)
    return torch.cat([inverted, tail], dim=-2)


def normalize_extrinsics(w2c: torch.Tensor) -> torch.Tensor:
    """Batched ``DepthAnything3._normalize_extrinsics``.

    DA3 was trained with the first context camera at the origin and a unit
    median centre distance; handing it raw dataset poses is out of distribution.
    Only the *conditioning* is normalized here — the depth scale is recovered
    afterwards by the same Umeyama fit Omega uses, which absorbs this divisor.
    """

    if w2c.ndim != 4 or w2c.shape[-2:] != (4, 4):
        raise ValueError(f"w2c must have shape [B, V, 4, 4], got {tuple(w2c.shape)}")
    reference = affine_inverse(w2c[:, :1])
    normalized = w2c @ reference
    centers = affine_inverse(normalized)[..., :3, 3]
    median = torch.median(centers.norm(dim=-1), dim=-1).values
    median = torch.clamp(median, min=1e-1)
    normalized = normalized.clone()
    normalized[..., :3, 3] = normalized[..., :3, 3] / median[:, None, None]
    return normalized


def load_da3_network(
    config_path: Path = DEFAULT_CONFIG,
    weights_path: Path = DEFAULT_WEIGHTS,
) -> nn.Module:
    """Build DA3-GIANT and load the release, refusing any unexplained tensor.

    Mirrors ``scripts/run_da3_native_gs_matched_v1.build_network`` so the
    frontend inside the encoder is the same object the comparator scored.
    """

    source_root = str(_REPO_ROOT / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)

    from safetensors.torch import load_file

    from depth_anything_3.cfg import create_object, load_config

    if not Path(config_path).is_file():
        raise FileNotFoundError(f"DA3 config not found: {config_path}")
    if not Path(weights_path).is_file():
        raise FileNotFoundError(f"DA3 weights not found: {weights_path}")

    network = create_object(load_config(str(config_path)))
    state = load_file(str(weights_path))
    prefixed = {
        key[len("model.") :]: value for key, value in state.items() if key.startswith("model.")
    }
    if len(prefixed) != len(state):
        raise ValueError("DA3 checkpoint contains tensors outside the model.* namespace")
    missing, unexpected = network.load_state_dict(prefixed, strict=False)
    if unexpected:
        raise ValueError(f"checkpoint carries tensors the network does not define: {unexpected}")
    unexplained = [key for key in missing if not _is_released_aux_layernorm(key)]
    if unexplained:
        raise ValueError(f"checkpoint is missing tensors on the scored path: {unexplained}")
    return network


# The DA3-GIANT release ships aux-pyramid levels 1..3 without their LayerNorm
# affine parameters.  Those levels feed ``DualDPT``'s auxiliary output only,
# which this frontend never reads, and an unloaded ``nn.LayerNorm`` initializes
# to the identity rather than to noise.  Kept byte-identical to the matched-v1
# runner's pair of constants; ``test_da3_giant_frontend.py`` pins them equal.
_UNUSED_AUX_PREFIX = "head.scratch.output_conv2_aux."
_UNUSED_AUX_SUFFIXES = (".weight", ".bias")


def _is_released_aux_layernorm(key: str) -> bool:
    """The release omits the aux-head LayerNorms VolSplat never evaluates."""

    if not key.startswith(_UNUSED_AUX_PREFIX) or not key.endswith(_UNUSED_AUX_SUFFIXES):
        return False
    parts = key[len(_UNUSED_AUX_PREFIX) :].split(".")
    return len(parts) == 3 and parts[0].isdigit() and parts[1] == "2"


class MultiViewDepthDA3Giant(nn.Module):
    """DA3-GIANT behind :class:`MultiViewDepthVGGTOmega`'s interface."""

    patch_size = PATCH_SIZE

    def __init__(
        self,
        align_metric_scale: bool = True,
        scale_epsilon: float = 1e-6,
        activation_checkpointing: bool = False,
        pretrained: Optional[nn.Module] = None,
        max_depth_bound_fraction: float = 1.0,
        geometry_mode: Literal[
            "dataset_camera_scaled_depth", "predicted_camera_sim3"
        ] = "dataset_camera_scaled_depth",
        process_res: int = 504,
        camera_conditioning: Literal["sealed", "none"] = "sealed",
        config_path: Optional[str] = None,
        weights_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        if (
            isinstance(max_depth_bound_fraction, bool)
            or not isinstance(max_depth_bound_fraction, (int, float))
            or not 0 < max_depth_bound_fraction <= 1
        ):
            raise ValueError(
                "max_depth_bound_fraction must be a number in (0, 1], got "
                f"{max_depth_bound_fraction!r}"
            )
        if geometry_mode != "dataset_camera_scaled_depth":
            # Sim(3) alignment onto DA3's predicted cameras is implementable but
            # unused by every arm; refusing is honest, a silent fallback is not.
            raise ValueError(
                "MultiViewDepthDA3Giant only implements dataset_camera_scaled_depth, "
                f"got {geometry_mode!r}"
            )
        if camera_conditioning not in ("sealed", "none"):
            raise ValueError(f"Unsupported camera conditioning: {camera_conditioning!r}")
        if int(process_res) <= 0:
            raise ValueError(f"process_res must be positive, got {process_res!r}")

        if pretrained is None:
            pretrained = load_da3_network(
                Path(config_path) if config_path else DEFAULT_CONFIG,
                Path(weights_path) if weights_path else DEFAULT_WEIGHTS,
            )

        self.pretrained = pretrained
        self.align_metric_scale = align_metric_scale
        self.scale_epsilon = scale_epsilon
        self.activation_checkpointing = activation_checkpointing
        self.max_depth_bound_fraction = float(max_depth_bound_fraction)
        self.geometry_mode = geometry_mode
        self.process_res = int(process_res)
        self.camera_conditioning = camera_conditioning
        self._frozen = False
        self.set_frozen(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen:
            self.pretrained.eval()
        return self

    def load_pretrained(self, checkpoint_path) -> None:
        """Refuse the Omega weight path rather than absorb it.

        ``src/main.py`` calls ``encoder.load_vggt_weights`` whenever
        ``checkpointing.pretrained_vggt`` is set, and every launch command in
        ``scripts/`` carries Omega's ``vggt_omega_1b_512.pt`` on the CLI, where
        it overrides whatever the experiment config declares.  A DA3 arm loads
        its own release in ``__init__``, so reaching here means the launch line
        still names Omega's checkpoint -- fail at startup with the fix in the
        message instead of leaving a plausible-looking run to be explained
        later.
        """

        raise RuntimeError(
            "MultiViewDepthDA3Giant loads the DA3-GIANT release in __init__; "
            "checkpointing.pretrained_vggt must be null for a da3_giant arm, "
            f"got {checkpoint_path!r}"
        )

    def set_frozen(self, frozen: bool) -> int:
        """Freeze the frontend; the Gaussian head DA3 ships is never trained."""

        self._frozen = frozen
        for parameter in self.pretrained.parameters():
            parameter.requires_grad = not frozen

        # VolSplat brings its own Gaussian head and camera estimate; DA3's stay
        # frozen in every arm so no gradient can reach them by accident.
        for attribute in ("cam_enc", "cam_dec", "gs_head", "gs_adapter"):
            module = getattr(self.pretrained, attribute, None)
            if isinstance(module, nn.Module):
                for parameter in module.parameters():
                    parameter.requires_grad = False

        if frozen:
            self.pretrained.eval()
        return sum(
            parameter.numel()
            for parameter in self.pretrained.parameters()
            if parameter.requires_grad
        )

    def frontend_telemetry_modules(self) -> dict[str, nn.Module]:
        """DA3's counterparts to the two modules Omega's telemetry watches.

        `on_after_backward` used to reach for `pretrained.aggregator` and
        `pretrained.dense_head` by name.  `DepthAnything3Net` has neither, so
        the first DA3 run died at the first logged step -- after eight ranks
        had already spun up, and only on the backward pass, which is why the
        section 20.17.13 CPU forward smoke did not catch it.

        `backbone` is the ViT trunk that answers to Omega's aggregator and
        `head` is the dense head; `cam_enc`/`cam_dec`/`gs_head` are deliberately
        absent because `set_frozen` holds them frozen in every arm, so watching
        them would only ever log a skip.
        """

        return {
            "da3_backbone": self.pretrained.backbone,
            "da3_head": self.pretrained.head,
        }

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _preprocess(
        self, images: torch.Tensor, shape: tuple[int, int]
    ) -> torch.Tensor:
        batch_size, num_views = images.shape[:2]
        flat = images.reshape(batch_size * num_views, *images.shape[2:]).float()
        resized = F.interpolate(
            flat,
            size=shape,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
        normalized = (resized - mean) / std
        return normalized.reshape(batch_size, num_views, 3, *shape)

    @staticmethod
    def _pixel_intrinsics(
        normalized: torch.Tensor, shape: tuple[int, int]
    ) -> torch.Tensor:
        height, width = shape
        pixel = normalized.clone().float()
        pixel[..., 0, :] = pixel[..., 0, :] * width
        pixel[..., 1, :] = pixel[..., 1, :] * height
        return pixel

    @staticmethod
    def _spatial_features(
        features,
        batch_size: int,
        num_views: int,
        processed: tuple[int, int],
        height: int,
        width: int,
    ) -> list[torch.Tensor]:
        """Token stacks to ``[B*V, C, H/8, W/8]``, Omega's exact contract.

        ``get_intermediate_layers`` has already dropped the cls and register
        tokens and normalized the global half, which is precisely the tensor
        DA3's own depth head consumes — so no further normalization is applied.
        """

        patch_height = processed[0] // PATCH_SIZE
        patch_width = processed[1] // PATCH_SIZE
        expected_tokens = patch_height * patch_width
        target_size = (height // 8, width // 8)

        spatial = []
        for index, layer in enumerate(features):
            tokens = layer[0] if isinstance(layer, (tuple, list)) else layer
            if tokens.shape[2] != expected_tokens:
                raise ValueError(
                    f"DA3 layer {index} has {tokens.shape[2]} patch tokens, expected "
                    f"{expected_tokens} for processed size {processed}"
                )
            tokens = tokens.float().reshape(
                batch_size * num_views, expected_tokens, tokens.shape[-1]
            )
            feature = tokens.permute(0, 2, 1).reshape(
                batch_size * num_views,
                tokens.shape[-1],
                patch_height,
                patch_width,
            )
            feature = F.interpolate(
                feature,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            spatial.append(feature.contiguous())
        return spatial

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        images: torch.Tensor,
        intrinsics: Optional[torch.Tensor] = None,
        extrinsics: Optional[torch.Tensor] = None,
        near: Optional[torch.Tensor] = None,
        far: Optional[torch.Tensor] = None,
        **_: object,
    ) -> dict:
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(f"images must have shape [B, V, 3, H, W], got {images.shape}")
        if self.activation_checkpointing and not self._frozen:
            raise NotImplementedError(
                "activation checkpointing is not implemented for an unfrozen DA3 frontend"
            )

        batch_size, num_views, _, height, width = images.shape
        processed = processed_shape((height, width), self.process_res)
        prepared = self._preprocess(images, processed)

        if extrinsics is None:
            raise ValueError("DA3 requires target c2w extrinsics for camera conditioning")
        if intrinsics is None:
            raise ValueError("DA3 requires normalized intrinsics for camera conditioning")

        target_c2w = extrinsics.detach().float()
        sealed_w2c = affine_inverse(target_c2w)
        normalized_w2c = normalize_extrinsics(sealed_w2c)
        pixel_intrinsics = self._pixel_intrinsics(intrinsics.detach(), processed)

        # `nullcontext()` and not `torch.enable_grad()`: the unfrozen branch has
        # to *inherit* the ambient grad mode, or an unfrozen DA3 frontend would
        # build a 1.36B-parameter graph inside `trainer.test()`'s `no_grad()`.
        # Every sealed DA3 row was frozen, so this branch has never run and no
        # sealed number moves; the frozen branch is untouched.  Mirrors
        # `mv_vggt_omega.py`'s `_run_aggregator` (report 20.56.4).
        grad_context = torch.no_grad() if self._frozen else nullcontext()
        with grad_context:
            if images.is_cuda:
                amp_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
                autocast = torch.autocast(device_type="cuda", dtype=amp_dtype)
            else:
                autocast = torch.autocast(device_type=images.device.type, enabled=False)
            with autocast:
                camera_token = None
                if self.camera_conditioning == "sealed":
                    with torch.autocast(device_type=images.device.type, enabled=False):
                        camera_token = self.pretrained.cam_enc(
                            normalized_w2c, pixel_intrinsics, processed
                        )
                features, _aux = self.pretrained.backbone(
                    prepared, cam_token=camera_token, export_feat_layers=[]
                )
            with torch.autocast(device_type=images.device.type, enabled=False):
                head_output = self.pretrained.head(
                    features, processed[0], processed[1], patch_start_idx=0
                )

        with torch.no_grad():
            with torch.autocast(device_type=images.device.type, enabled=False):
                from depth_anything_3.model.utils.transform import (
                    pose_encoding_to_extri_intri,
                )

                pose_encoding = self.pretrained.cam_dec(features[-1][1])
                predicted_c2w, predicted_intrinsics = pose_encoding_to_extri_intri(
                    pose_encoding, processed
                )
                # Omega hands the scale helper — and its caller — a [B, V, 3, 4]
                # stack; keep that exact shape so the two frontends stay
                # substitutable for anything reading this key.
                predicted_w2c = affine_inverse(to_homogeneous(predicted_c2w.float()))[
                    ..., :3, :
                ]

        depth = head_output[DEPTH_HEAD_NAME].float()
        depth_conf = head_output[f"{DEPTH_HEAD_NAME}_conf"].float()
        if depth.shape[:2] != (batch_size, num_views):
            raise ValueError(f"unexpected DA3 depth shape: {tuple(depth.shape)}")
        depth = self._resize_map(depth, (height, width))
        depth_conf = self._resize_map(depth_conf, (height, width))

        metric_scale = torch.ones(batch_size, device=depth.device, dtype=depth.dtype)
        metric_scale_valid = torch.ones(batch_size, device=depth.device, dtype=torch.bool)
        if self.align_metric_scale:
            metric_scale, metric_scale_valid = compute_metric_scale_with_fallback(
                predicted_w2c,
                target_c2w,
                eps=self.scale_epsilon,
            )
            metric_scale = metric_scale.to(device=depth.device, dtype=depth.dtype)
            metric_scale_valid = metric_scale_valid.to(device=depth.device)
            depth = depth * metric_scale[:, None, None, None]

        depth_near_clamp_fraction = depth.new_zeros(batch_size)
        depth_far_clamp_fraction = depth.new_zeros(batch_size)
        if (near is None) != (far is None):
            raise ValueError("near and far must either both be provided or both be omitted")
        if near is not None and far is not None:
            near = near.to(device=depth.device, dtype=depth.dtype)[..., None, None]
            far = far.to(device=depth.device, dtype=depth.dtype)[..., None, None]
            if near.shape[:2] != depth.shape[:2] or far.shape[:2] != depth.shape[:2]:
                raise ValueError("near and far must have shape [B, V]")
            if not torch.all(far > near):
                raise ValueError("every far plane must be greater than its near plane")
            depth_near_clamp_fraction = (depth <= near).float().flatten(1).mean(1)
            depth_far_clamp_fraction = (depth >= far).float().flatten(1).mean(1)
            depth = torch.maximum(torch.minimum(depth, far), near)

        maximum_bound_fraction = torch.maximum(
            depth_near_clamp_fraction, depth_far_clamp_fraction
        )
        geometry_valid = metric_scale_valid & (
            maximum_bound_fraction < self.max_depth_bound_fraction
        )

        intermediate_features = self._spatial_features(
            features, batch_size, num_views, processed, height, width
        )

        return {
            "depth": depth,
            "depth_preds": [depth],
            "depth_conf": depth_conf,
            "features_mono_intermediate": intermediate_features,
            "pose_enc": pose_encoding,
            "predicted_w2c": predicted_w2c,
            "predicted_intrinsics": predicted_intrinsics,
            "projection_intrinsics": intrinsics,
            "projection_extrinsics": extrinsics,
            "metric_scale": metric_scale,
            "metric_scale_valid": metric_scale_valid,
            # Zero here for the same reason the Sim(3) diagnostics below are:
            # ``predicted_camera_native`` is the only mode that gives this key a
            # value, and this frontend refuses that mode.  It is still returned
            # because the encoder reads one key set from either frontend, and a
            # frontend that returns a subset would fail somewhere downstream of
            # here instead of at the contract.
            "predicted_camera_extent": depth.new_zeros(batch_size),
            "baseline_degenerate": ~metric_scale_valid,
            "depth_near_clamp_fraction": depth_near_clamp_fraction,
            "depth_far_clamp_fraction": depth_far_clamp_fraction,
            # The encoder reads this key by its Omega name; it carries the same
            # meaning here, and the Sim(3) diagnostics below stay at zero
            # because this frontend refuses that geometry mode outright.
            "vggt_geometry_valid": geometry_valid,
            "sim3_center_rmse": depth.new_zeros(batch_size),
            "sim3_rotation_error_degrees": depth.new_zeros(batch_size),
            "cost_volume": None,
            "match_prob": None,
            "match_probs": [],
            "features_cnn_all_scales": None,
            "features_mv": None,
        }

    @staticmethod
    def _resize_map(values: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Resize a ``[B, V, h, w]`` map back onto the encoder's image grid."""

        if values.shape[-2:] == size:
            return values
        batch_size, num_views = values.shape[:2]
        flat = values.reshape(batch_size * num_views, 1, *values.shape[-2:])
        resized = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
        return resized.reshape(batch_size, num_views, *size)
