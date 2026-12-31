"""Exact real Spherical Harmonics rotation in gsplat / 3DGS basis (Condon-Shortley).

Unlike ``e3nn.o3.wigner_D`` (whose degree-1 basis is ``(x, y, z)``), ``gsplat``
and standard 3D Gaussian Splatting evaluate real spherical harmonics in the
Condon-Shortley basis:
  - degree 0: ``[C0]``
  - degree 1: ``[-C1 * y, +C1 * z, -C1 * x]``
  - degree 2: ``[C2_0 * x*y, -C2_0 * y*z, C2_2 * (2z^2 - x^2 - y^2), -C2_0 * x*z, C2_4 * (x^2 - y^2)]``
  - degree 3: standard real Condon-Shortley l=3 polynomials (indices 9..15)

For a world-space rotation ``R in SO(3)`` mapping ray directions ``d -> R d``,
directional color invariance requires:
    ``sum_m c'_m Y_m(R d) == sum_m c_m Y_m(d)   for all d in S^2``.
With ``Y(R d) = M(R) Y(d)`` (orthogonal block-diagonal ``M(R)``), we have
``c' = M(R) c``, or for row vectors ``(c')^T = c^T M(R)^T``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# Exact Condon-Shortley real SH constants matching gsplat SphericalHarmonicsCUDA.cu
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


@lru_cache(maxsize=4)
def _fibonacci_sphere_dirs(num_samples: int = 64) -> np.ndarray:
    """Deterministic well-conditioned unit vectors on S^2 (float64, [N, 3])."""
    idx = np.arange(num_samples, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / float(num_samples)
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    theta = golden * idx
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    dirs = np.stack([x, y, z], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs


def eval_gsplat_sh_basis_np(dirs: np.ndarray, max_degree: int) -> np.ndarray:
    """Evaluate exact gsplat real SH basis up to ``max_degree`` (0..3) at unit ``dirs`` [N, 3]."""
    if max_degree < 0 or max_degree > 3:
        raise ValueError(f"Unsupported SH max_degree={max_degree}; supported range is 0..3")
    d = np.asarray(dirs, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError(f"dirs must have shape [N, 3], got {d.shape}")
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    n = d.shape[0]
    d_sh = (max_degree + 1) ** 2
    out = np.empty((n, d_sh), dtype=np.float64)

    out[:, 0] = SH_C0
    if max_degree >= 1:
        out[:, 1] = -SH_C1 * y
        out[:, 2] = SH_C1 * z
        out[:, 3] = -SH_C1 * x
    if max_degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        out[:, 4] = SH_C2[0] * xy
        out[:, 5] = SH_C2[1] * yz
        out[:, 6] = SH_C2[2] * (2.0 * zz - xx - yy)
        out[:, 7] = SH_C2[3] * xz
        out[:, 8] = SH_C2[4] * (xx - yy)
    if max_degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        out[:, 9] = SH_C3[0] * y * (3.0 * xx - yy)
        out[:, 10] = SH_C3[1] * x * y * z
        out[:, 11] = SH_C3[2] * y * (4.0 * zz - xx - yy)
        out[:, 12] = SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
        out[:, 13] = SH_C3[4] * x * (4.0 * zz - xx - yy)
        out[:, 14] = SH_C3[5] * z * (xx - yy)
        out[:, 15] = SH_C3[6] * x * (xx - 3.0 * yy)
    return out


def gsplat_sh_rotation_matrix_np(rot_3x3: np.ndarray, d_sh: int) -> np.ndarray:
    """Return exact orthogonal ``M(R)`` [d_sh, d_sh] such that ``Y_gsplat(R d) = M(R) Y_gsplat(d)``.

    For SH column vector ``c``, rotated coefficients are ``c' = M(R) @ c``;
    for row-major SH tensors ``[..., d_sh]``, apply ``sh @ M(R).T``.
    """
    deg = math.isqrt(d_sh) - 1
    if (deg + 1) ** 2 != d_sh:
        raise ValueError(f"d_sh={d_sh} is not a perfect square (l+1)^2")
    rot = np.asarray(rot_3x3, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError(f"rot_3x3 must have shape (3, 3), got {rot.shape}")
    if deg == 0:
        return np.ones((1, 1), dtype=np.float64)

    dirs = _fibonacci_sphere_dirs(64)
    dirs_rot = dirs @ rot.T  # each row is R d_i
    y_src = eval_gsplat_sh_basis_np(dirs, deg)
    y_rot = eval_gsplat_sh_basis_np(dirs_rot, deg)

    m_full = np.zeros((d_sh, d_sh), dtype=np.float64)
    m_full[0, 0] = 1.0
    for l in range(1, deg + 1):
        s, e = l * l, (l + 1) * (l + 1)
        a_l = y_src[:, s:e]  # [N, 2l+1]
        b_l = y_rot[:, s:e]  # [N, 2l+1] = a_l @ M_l^T
        m_l_t, _, _, _ = np.linalg.lstsq(a_l, b_l, rcond=None)
        m_l = m_l_t.T
        err = float(np.max(np.abs(m_l.T @ m_l - np.eye(e - s))))
        if err > 1e-5:
            raise ValueError(
                f"Input matrix is not a valid SO(3) rotation (SH degree {l} orthogonality error={err:.3e})"
            )
        m_full[s:e, s:e] = m_l
    return m_full


def rotate_gsplat_sh_np(sh_coefficients: np.ndarray, rot_3x3: np.ndarray) -> np.ndarray:
    """Rotate gsplat-basis SH array ``[..., d_sh]`` by SO(3) matrix ``rot_3x3``."""
    sh = np.asarray(sh_coefficients)
    d_sh = sh.shape[-1]
    if d_sh <= 1:
        return sh.copy()
    m = gsplat_sh_rotation_matrix_np(rot_3x3, d_sh).astype(sh.dtype, copy=False)
    return sh @ m.T


def rotate_gsplat_sh(sh_coefficients, rotations):
    """Rotate torch Tensor SH coefficients ``[..., d_sh]`` in exact gsplat SH basis.

    Supports ``rotations`` of shape ``[3, 3]`` (single scene) or ``[B, 3, 3]``
    (batched, matching ``sh_coefficients.shape[0]``).
    """
    import torch

    d_sh = int(sh_coefficients.shape[-1])
    if d_sh <= 1:
        return sh_coefficients

    if rotations.ndim == 2:
        m_t = gsplat_sh_rotation_matrix_np(rotations.detach().cpu().numpy(), d_sh).T
        mat = torch.from_numpy(m_t).to(
            device=sh_coefficients.device, dtype=sh_coefficients.dtype
        )
        return torch.matmul(sh_coefficients, mat)

    if rotations.ndim == 3:
        b = rotations.shape[0]
        mats = [
            gsplat_sh_rotation_matrix_np(rotations[i].detach().cpu().numpy(), d_sh).T
            for i in range(b)
        ]
        mat = torch.from_numpy(np.stack(mats, axis=0)).to(
            device=sh_coefficients.device, dtype=sh_coefficients.dtype
        )
        while mat.ndim < sh_coefficients.ndim:
            mat = mat.unsqueeze(1)
        return torch.matmul(sh_coefficients, mat)

    raise ValueError(
        f"rotations must have shape [3, 3] or [B, 3, 3], got {tuple(rotations.shape)}"
    )
