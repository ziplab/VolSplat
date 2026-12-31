"""Continuous camera-to-world paths through all supplied context cameras."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline


def smooth_camera_path(
    context_c2w: np.ndarray,
    intrinsics: np.ndarray,
    fps: int = 30,
    seconds_per_interval: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times, c2w, K)`` as float64 NumPy arrays.

    ``context_c2w`` has shape ``[N, 4, 4]`` and contains camera-to-world
    transforms, with at least two cameras. ``intrinsics`` is one ``[3, 3]``
    matrix, a singleton ``[1, 3, 3]`` matrix, or ``[N, 3, 3]`` constant
    intrinsics. K must already use the renderer's normalized, crop-adjusted
    convention; this function neither rescales K nor changes coordinate frames.

    Camera centers use CubicSpline's standard not-a-knot end conditions;
    rotations use RotationSpline, without Euler-angle interpolation or pose
    filtering. Tiny input rotation roundoff (up to 1e-5 in orthogonality and
    determinant) is accepted and projected to SO(3) by SciPy. Variable K,
    reflections and scaled/sheared camera frames are refused.

    Each interval must contain an integer number of frames. Sampling includes
    both endpoints and every context knot exactly once: at the defaults, the
    output has ``30 * (N - 1) + 1`` frames. The final displayed frame adds one
    frame period to the encoded video's duration. Spatial spline overshoot is
    not clamped; clamping would change the specified trajectory and smoothness.
    """
    if isinstance(fps, (bool, np.bool_)) or not isinstance(fps, Integral) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if (
        isinstance(seconds_per_interval, (bool, np.bool_))
        or not isinstance(seconds_per_interval, Real)
        or not np.isfinite(seconds_per_interval)
        or seconds_per_interval <= 0
    ):
        raise ValueError("seconds_per_interval must be finite and positive")
    interval_frames = float(seconds_per_interval) * int(fps)
    if not np.isfinite(interval_frames):
        raise ValueError("fps * seconds_per_interval must be finite")
    frames_per_interval = round(interval_frames)
    if frames_per_interval < 1 or not np.isclose(
        interval_frames, frames_per_interval, rtol=0.0, atol=1e-9
    ):
        raise ValueError(
            "fps * seconds_per_interval must be an integer to include every context knot"
        )

    if np.iscomplexobj(context_c2w) or np.iscomplexobj(intrinsics):
        raise ValueError("camera poses and intrinsics must be real-valued")
    poses = np.asarray(context_c2w, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2:
        raise ValueError("context_c2w must have shape [N, 4, 4] with N >= 2")
    if not np.isfinite(poses).all():
        raise ValueError("context_c2w must contain only finite values")
    if not np.allclose(poses[:, 3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-6):
        raise ValueError("context_c2w must have homogeneous last rows [0, 0, 0, 1]")
    rotations = poses[:, :3, :3]
    gram = np.swapaxes(rotations, -1, -2) @ rotations
    if not np.allclose(gram, np.eye(3), rtol=0.0, atol=1e-5) or not np.allclose(
        np.linalg.det(rotations), 1.0, rtol=0.0, atol=1e-5
    ):
        raise ValueError("context_c2w rotations must be in SO(3), without scale or reflection")

    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape == (3, 3):
        k = k[None]
    if k.ndim != 3 or k.shape[1:] != (3, 3) or len(k) not in (1, len(poses)):
        raise ValueError("intrinsics must have shape [3, 3], [1, 3, 3], or [N, 3, 3]")
    if not np.isfinite(k).all():
        raise ValueError("intrinsics must contain only finite values")
    if not np.allclose(k[:, 2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-8):
        raise ValueError("intrinsics must have last rows [0, 0, 1]")
    if not np.allclose(k[:, (0, 1), (1, 0)], 0.0, rtol=0.0, atol=1e-8):
        raise ValueError("intrinsics must use zero-skew pinhole matrices")
    if np.any(k[:, 0, 0] <= 0) or np.any(k[:, 1, 1] <= 0):
        raise ValueError("intrinsics must have positive focal lengths")
    if not np.allclose(k, k[0], rtol=0.0, atol=1e-8):
        raise ValueError("variable intrinsics are not supported; use constant crop-adjusted K")

    frame_count = frames_per_interval * (len(poses) - 1) + 1
    times = np.arange(frame_count, dtype=np.float64) / int(fps)
    knot_times = np.arange(len(poses), dtype=np.float64) * frames_per_interval / int(fps)
    centers = CubicSpline(knot_times, poses[:, :3, 3])(times)
    orientation = RotationSpline(knot_times, Rotation.from_matrix(rotations))(times)

    cameras = np.broadcast_to(np.eye(4), (frame_count, 4, 4)).copy()
    cameras[:, :3, :3] = orientation.as_matrix()
    cameras[:, :3, 3] = centers
    if not np.isfinite(cameras).all():
        raise ValueError("camera interpolation produced non-finite values")
    rendered_intrinsics = np.broadcast_to(k[0], (frame_count, 3, 3)).copy()
    return times, cameras, rendered_intrinsics
