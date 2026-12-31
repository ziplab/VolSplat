from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor


DISTORTION_SIDECAR_SCHEMA_VERSION = 1
UNDISTORTED_PINHOLE_GEOMETRY = "undistorted_pinhole_optimal_k_alpha0_v1"


class DL3DVGeometryMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class DL3DVSceneGeometry:
    camera_model: str
    image_shape: tuple[int, int]
    source_normalized_intrinsics: tuple[float, float, float, float]
    output_normalized_intrinsics: tuple[float, float, float, float]
    distortion: tuple[float, float, float, float]


def _finite_tuple(
    value: Any,
    *,
    length: int,
    field: str,
) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise DL3DVGeometryMetadataError(
            f"{field} must contain exactly {length} numbers"
        )
    result = tuple(float(item) for item in value)
    if not np.isfinite(result).all():
        raise DL3DVGeometryMetadataError(f"{field} must contain only finite numbers")
    return result


def _normalize_scene_key(scene: str) -> str:
    scene = str(scene).rstrip("/").split("/")[-1]
    return scene if scene.startswith("dl3dv_") else f"dl3dv_{scene}"


def load_dl3dv_geometry_sidecar(
    path: Path,
    *,
    expected_image_shape: tuple[int, int] | None = None,
) -> dict[str, DL3DVSceneGeometry]:
    try:
        with path.open() as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise DL3DVGeometryMetadataError(
            f"cannot load DL3DV geometry sidecar {path}: {error}"
        ) from error

    if not isinstance(payload, dict):
        raise DL3DVGeometryMetadataError("geometry sidecar must be a JSON object")
    if payload.get("schema_version") != DISTORTION_SIDECAR_SCHEMA_VERSION:
        raise DL3DVGeometryMetadataError(
            "unsupported DL3DV geometry sidecar schema_version"
        )
    if payload.get("output_geometry") != UNDISTORTED_PINHOLE_GEOMETRY:
        raise DL3DVGeometryMetadataError(
            "geometry sidecar output_geometry does not describe alpha-zero "
            "pinhole undistortion"
        )
    scenes = payload.get("scenes")
    if not isinstance(scenes, dict) or not scenes:
        raise DL3DVGeometryMetadataError(
            "geometry sidecar scenes must be a non-empty object"
        )

    parsed: dict[str, DL3DVSceneGeometry] = {}
    for raw_scene, raw_geometry in scenes.items():
        scene = _normalize_scene_key(raw_scene)
        if scene in parsed:
            raise DL3DVGeometryMetadataError(
                f"duplicate normalized scene key in geometry sidecar: {scene}"
            )
        if not isinstance(raw_geometry, dict):
            raise DL3DVGeometryMetadataError(
                f"geometry for {scene} must be a JSON object"
            )
        camera_model = str(raw_geometry.get("camera_model", "")).upper()
        if camera_model not in ("OPENCV", "PINHOLE"):
            raise DL3DVGeometryMetadataError(
                f"unsupported camera_model for {scene}: {camera_model!r}"
            )
        image_shape = _finite_tuple(
            raw_geometry.get("image_shape"),
            length=2,
            field=f"{scene}.image_shape",
        )
        if any(not float(value).is_integer() or value <= 0 for value in image_shape):
            raise DL3DVGeometryMetadataError(
                f"{scene}.image_shape must contain positive integers"
            )
        integer_shape = tuple(int(value) for value in image_shape)
        if expected_image_shape is not None and integer_shape != expected_image_shape:
            raise DL3DVGeometryMetadataError(
                f"{scene}.image_shape {integer_shape} does not match configured "
                f"source shape {expected_image_shape}"
            )
        source_normalized_intrinsics = _finite_tuple(
            raw_geometry.get("source_normalized_intrinsics"),
            length=4,
            field=f"{scene}.source_normalized_intrinsics",
        )
        output_normalized_intrinsics = _finite_tuple(
            raw_geometry.get("output_normalized_intrinsics"),
            length=4,
            field=f"{scene}.output_normalized_intrinsics",
        )
        if (
            source_normalized_intrinsics[0] <= 0
            or source_normalized_intrinsics[1] <= 0
            or output_normalized_intrinsics[0] <= 0
            or output_normalized_intrinsics[1] <= 0
        ):
            raise DL3DVGeometryMetadataError(
                f"{scene} focal lengths must be positive"
            )
        distortion = _finite_tuple(
            raw_geometry.get("distortion"),
            length=4,
            field=f"{scene}.distortion",
        )
        if camera_model == "PINHOLE" and any(value != 0 for value in distortion):
            raise DL3DVGeometryMetadataError(
                f"PINHOLE scene {scene} must have zero distortion"
            )
        parsed[scene] = DL3DVSceneGeometry(
            camera_model=camera_model,
            image_shape=integer_shape,
            source_normalized_intrinsics=source_normalized_intrinsics,
            output_normalized_intrinsics=output_normalized_intrinsics,
            distortion=distortion,
        )
    return parsed


def validate_scene_intrinsics(
    scene: str,
    camera_rows: Tensor,
    geometry: DL3DVSceneGeometry,
    *,
    tolerance: float,
) -> None:
    if tolerance < 0:
        raise ValueError("intrinsics tolerance must be non-negative")
    if camera_rows.ndim != 2 or camera_rows.shape[1] < 4:
        raise DL3DVGeometryMetadataError(
            f"camera rows for {scene} must have shape [V, >=4]"
        )
    expected = camera_rows.new_tensor(geometry.source_normalized_intrinsics)
    maximum_error = (camera_rows[:, :4] - expected).abs().amax().item()
    if maximum_error > tolerance:
        raise DL3DVGeometryMetadataError(
            f"geometry sidecar intrinsics mismatch for {scene}: maximum error "
            f"{maximum_error:.8g} exceeds {tolerance:.8g}"
        )


def decode_dl3dv_images(
    images: list[Tensor],
    *,
    geometry: DL3DVSceneGeometry | None = None,
) -> Tensor:
    if geometry is None:
        from torchvision.io import decode_jpeg, ImageReadMode
        from torchvision.transforms.functional import pil_to_tensor

        decoded = []
        for encoded in images:
            try:
                t = decode_jpeg(encoded.contiguous(), mode=ImageReadMode.RGB)
                decoded.append(t.float().div_(255.0))
            except Exception:
                image = Image.open(BytesIO(encoded.numpy().tobytes())).convert("RGB")
                decoded.append(pil_to_tensor(image).float().div_(255.0))
        return torch.stack(decoded)

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required for DL3DV pinhole undistortion"
        ) from error

    height, width = geometry.image_shape
    source_fx, source_fy, source_cx, source_cy = (
        geometry.source_normalized_intrinsics
    )
    output_fx, output_fy, output_cx, output_cy = (
        geometry.output_normalized_intrinsics
    )
    source_camera_matrix = np.array(
        [
            [source_fx * width, 0.0, source_cx * width],
            [0.0, source_fy * height, source_cy * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    output_camera_matrix = np.array(
        [
            [output_fx * width, 0.0, output_cx * width],
            [0.0, output_fy * height, output_cy * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.asarray(geometry.distortion, dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(
        source_camera_matrix,
        distortion,
        None,
        output_camera_matrix,
        (width, height),
        cv2.CV_32FC1,
    )

    decoded = []
    for encoded in images:
        buffer = np.asarray(encoded.numpy(), dtype=np.uint8)
        image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise OSError("OpenCV could not decode a DL3DV image")
        if image_bgr.shape[:2] != (height, width):
            raise DL3DVGeometryMetadataError(
                f"decoded image shape {image_bgr.shape[:2]} does not match sidecar "
                f"shape {(height, width)}"
            )
        if geometry.camera_model == "OPENCV" and np.any(distortion != 0):
            image_bgr = cv2.remap(
                image_bgr,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(image_rgb))
        decoded.append(tensor.permute(2, 0, 1).float().div_(255))
    return torch.stack(decoded)
