"""Unit & contract smoke tests for pose-free modes, gsplat SH invariance, depth scoring, VRAM hygiene, and PLY round-trip.

Runs cleanly with plain Python + NumPy (+ plyfile) on CPU with zero GPU/PyTorch dependency,
and exercises additional Torch checks when PyTorch is installed.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import math
import unittest
from pathlib import Path
from typing import Optional

import numpy as np

SUBDIR = Path(__file__).resolve().parents[1]
ENCODER_PATH = SUBDIR / "src" / "model" / "encoder" / "encoder_volsplat_vggt.py"
OMEGA_PATH = SUBDIR / "src" / "model" / "encoder" / "unimatch" / "mv_vggt_omega.py"
WRAPPER_PATH = SUBDIR / "src" / "model" / "model_wrapper.py"
PLY_EXPORT_PATH = SUBDIR / "src" / "model" / "ply_export.py"
METRICS_PATH = SUBDIR / "src" / "evaluation" / "metrics.py"
GSPLAT_SH_PATH = SUBDIR / "src" / "misc" / "gsplat_sh.py"
INFER_PATH = SUBDIR / "scripts" / "infer.py"
EVAL_PATH = SUBDIR / "scripts" / "eval.py"


def _import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_functions_from_file(
    path: Path,
    func_names: tuple[str, ...],
    *,
    const_names: tuple[str, ...] = (),
    extra_globals: dict | None = None,
) -> dict:
    """Extract and execute standalone top-level functions (and named constants) via AST."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    ns: dict = {"Optional": Optional, "Path": Path, "np": np, "math": math}
    if extra_globals:
        ns.update(extra_globals)
    want = set(func_names)
    for node in tree.body:
        if isinstance(node, ast.Assign) and const_names:
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in const_names:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, str(path), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in want:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(path), "exec"), ns)
    for fn in func_names:
        if fn not in ns:
            raise KeyError(f"{fn} not found in {path}")
    return ns


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform random SO(3) rotation matrix via QR decomposition."""
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.diag(np.sign(np.diag(r)))
    q = q @ d
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


class TestPoseFreeModeResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.resolve = _load_functions_from_file(
            ENCODER_PATH,
            ("resolve_vggt_geometry_mode",),
            const_names=("VALID_VGGT_GEOMETRY_MODES",),
        )["resolve_vggt_geometry_mode"]
        self.select_mode = _load_functions_from_file(
            EVAL_PATH, ("select_geometry_mode",)
        )["select_geometry_mode"]
        self.validate_infer = _load_functions_from_file(
            INFER_PATH, ("validate_infer_mode_args", "resolve_encoder_input_hw")
        )
        self.resolve_enc_hw = self.validate_infer["resolve_encoder_input_hw"]
        self.validate_infer = self.validate_infer["validate_infer_mode_args"]

    def test_eval_mode_default_posed_stays_posed_even_with_fractional_train_prob(self) -> None:
        mode, pf = self.resolve(
            "dataset_camera_scaled_depth",
            training=False,
            pose_free_prob=0.55,
        )
        self.assertEqual(mode, "dataset_camera_scaled_depth")
        self.assertFalse(pf)

    def test_eval_mode_explicit_pose_free_true_activates_sim3(self) -> None:
        mode, pf = self.resolve(
            "dataset_camera_scaled_depth",
            training=False,
            pose_free_prob=0.0,
            pose_free=True,
        )
        self.assertEqual(mode, "predicted_camera_sim3")
        self.assertTrue(pf)

    def test_eval_mode_explicit_geometry_mode_native_activates_native(self) -> None:
        mode, pf = self.resolve(
            "dataset_camera_scaled_depth",
            training=False,
            pose_free_prob=0.55,
            pose_free=True,
            geometry_mode="predicted_camera_native",
        )
        self.assertEqual(mode, "predicted_camera_native")
        self.assertTrue(pf)

    def test_eval_mode_preserves_preconfigured_native_on_depth_predictor(self) -> None:
        mode, pf = self.resolve(
            "predicted_camera_native",
            training=False,
            pose_free_prob=0.55,
        )
        self.assertEqual(mode, "predicted_camera_native")
        self.assertTrue(pf)

    def test_eval_mode_legacy_pose_free_prob_one_no_longer_silent_noop(self) -> None:
        mode, pf = self.resolve(
            "dataset_camera_scaled_depth",
            training=False,
            pose_free_prob=1.0,
        )
        self.assertEqual(mode, "predicted_camera_sim3")
        self.assertTrue(pf)

    def test_eval_mode_explicit_pose_free_false_forces_posed(self) -> None:
        mode, pf = self.resolve(
            "predicted_camera_sim3",
            training=False,
            pose_free_prob=1.0,
            pose_free=False,
        )
        self.assertEqual(mode, "dataset_camera_scaled_depth")
        self.assertFalse(pf)

    def test_training_stochastic_pose_free_prob(self) -> None:
        mode_hit, pf_hit = self.resolve(
            "dataset_camera_scaled_depth",
            training=True,
            pose_free_prob=0.55,
            rand_sample=0.20,
        )
        self.assertEqual(mode_hit, "predicted_camera_sim3")
        self.assertTrue(pf_hit)

        mode_miss, pf_miss = self.resolve(
            "dataset_camera_scaled_depth",
            training=True,
            pose_free_prob=0.55,
            rand_sample=0.80,
        )
        self.assertEqual(mode_miss, "dataset_camera_scaled_depth")
        self.assertFalse(pf_miss)

    def test_invalid_geometry_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.resolve(
                "dataset_camera_scaled_depth",
                training=False,
                geometry_mode="invalid_mode",
            )

    def test_eval_cli_select_geometry_mode(self) -> None:
        self.assertEqual(self.select_mode(False, "sim3"), "dataset_camera_scaled_depth")
        self.assertEqual(self.select_mode(False, "native"), "dataset_camera_scaled_depth")
        self.assertEqual(self.select_mode(True, "sim3"), "predicted_camera_sim3")
        self.assertEqual(self.select_mode(True, "native"), "predicted_camera_native")
        with self.assertRaises(ValueError):
            self.select_mode(True, "unknown")

    def test_infer_rejects_posed_mode_without_cameras_json(self) -> None:
        with self.assertRaises(ValueError):
            self.validate_infer(False, None)
        self.validate_infer(True, None)
        self.validate_infer(False, Path("cameras.json"))

    def test_resolve_encoder_input_hw_precedence_and_validation(self) -> None:
        # CLI --enc_height/--enc_width overrides config and target
        self.assertEqual(self.resolve_enc_hw(256, 256, 384, 384, [512, 512]), (384, 384))
        # Config encoder_input_shape overrides target when CLI flags omitted (RE10K default)
        self.assertEqual(self.resolve_enc_hw(256, 256, None, None, [384, 384]), (384, 384))
        # Fallback to target (H, W) when both omitted (DL3DV default)
        self.assertEqual(self.resolve_enc_hw(512, 960, None, None, None), (512, 960))
        # Half-specified CLI flags raise ValueError
        with self.assertRaises(ValueError):
            self.resolve_enc_hw(256, 256, 384, None, None)

    def test_re10k_experiment_config_locked_to_256_target_384_encoder_m1(self) -> None:
        re10k_cfg = SUBDIR / "config" / "experiment" / "volsplat2_re10k.yaml"
        src = re10k_cfg.read_text(encoding="utf-8")
        self.assertIn("image_shape: [256, 256]", src)
        self.assertIn("encoder_input_shape: [384, 384]", src)
        self.assertIn("vggt_max_long_side: 384", src)
        self.assertIn("voxel_pixel_footprint_multiplier: 1.0", src)
        self.assertIn("resolution_context_schedule: null", src)


class TestGsplatSHDirectionalInvariance(unittest.TestCase):
    """Verify exact directional color invariance in gsplat's real SH basis (l=0..3)."""

    def setUp(self) -> None:
        self.sh_mod = _import_module_from_path("gsplat_sh", GSPLAT_SH_PATH)

    def test_z_plus_90_degree_counterexample(self) -> None:
        # +90 deg around Z: (x, y, z) -> (-y, x, z)
        # In gsplat degree-1 basis (-y, z, -x), c_l1 = (1, 0, 0) must map to (0, 0, -1).
        r_z90 = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        c = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        c_rot = self.sh_mod.rotate_gsplat_sh_np(c, r_z90)
        np.testing.assert_allclose(
            c_rot, np.array([0.0, 0.0, 0.0, -1.0]), atol=1e-12
        )

    def test_random_so3_directional_color_invariance_degrees_0_to_3(self) -> None:
        rng = np.random.default_rng(42)
        dirs = rng.normal(size=(50, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

        for deg in (0, 1, 2, 3):
            d_sh = (deg + 1) ** 2
            y_orig = self.sh_mod.eval_gsplat_sh_basis_np(dirs, deg)  # [50, d_sh]
            for _ in range(15):
                r = _random_so3(rng)
                coeffs = rng.normal(size=(5, 3, d_sh))
                coeffs_rot = self.sh_mod.rotate_gsplat_sh_np(coeffs, r)
                dirs_rot = dirs @ r.T
                y_rot = self.sh_mod.eval_gsplat_sh_basis_np(dirs_rot, deg)

                # Color(c, d) == Color(c', R d) for all Gaussians, channels, and directions
                color_orig = np.einsum("gcd,nd->gcn", coeffs, y_orig)
                color_rot = np.einsum("gcd,nd->gcn", coeffs_rot, y_rot)
                max_err = float(np.max(np.abs(color_rot - color_orig)))
                self.assertLess(
                    max_err,
                    1e-10,
                    f"SH degree {deg} directional color invariance violated: max_err={max_err}",
                )


class TestDepthScoringRegression(unittest.TestCase):
    """Verify GT-valid-domain depth scoring NEVER drops failed views to inflate scores."""

    def setUp(self) -> None:
        ns = _load_functions_from_file(
            EVAL_PATH,
            ("compute_median_aligned_depth_metrics_np", "summarize_depth_records"),
        )
        self.depth_fn = ns["compute_median_aligned_depth_metrics_np"]
        self.summarize_depth = ns["summarize_depth_records"]

    def test_perfect_scale_offset_scores_zero_error_full_coverage(self) -> None:
        gt = np.full((2, 8, 8), 4.0, dtype=np.float32)
        pred = np.full((2, 8, 8), 2.0, dtype=np.float32)
        m = self.depth_fn(pred, gt)
        self.assertEqual(m["depth_status"], "ok")
        self.assertEqual(m["depth_failed_views"], 0)
        self.assertAlmostEqual(m["depth_pred_coverage"], 1.0, places=6)
        self.assertAlmostEqual(m["depth_absrel"], 0.0, places=6)
        self.assertAlmostEqual(m["depth_rmse"], 0.0, places=6)
        self.assertAlmostEqual(m["depth_delta_125"], 1.0, places=6)

    def test_two_view_counterexample_one_good_one_all_zero_never_reports_ok_zero_error(self) -> None:
        # Codex Gate #2 counterexample: View 0 all-2 vs GT=4; View 1 all-0 vs GT=4.
        # Must NOT skip View 1 or report AbsRel=0 / delta_125=1 / status="ok"!
        gt = np.full((2, 8, 8), 4.0, dtype=np.float32)
        pred = np.zeros((2, 8, 8), dtype=np.float32)
        pred[0] = 2.0
        m = self.depth_fn(pred, gt)
        self.assertEqual(m["depth_status"], "failed")
        self.assertEqual(m["depth_gt_valid_views"], 2)
        self.assertEqual(m["depth_failed_views"], 1)
        self.assertAlmostEqual(m["depth_pred_coverage"], 0.5, places=6)
        self.assertGreater(m["depth_absrel"], 0.49)
        self.assertGreater(m["depth_rmse"], 1.9)
        self.assertAlmostEqual(m["depth_delta_125"], 0.5, places=6)

    def test_partial_invalid_pixels_inside_view_are_penalized(self) -> None:
        gt = np.full((2, 8, 8), 4.0, dtype=np.float32)
        pred = np.full((2, 8, 8), 2.0, dtype=np.float32)
        pred[:, :4, :] = 0.0  # 50% missing predictions per view
        m = self.depth_fn(pred, gt)
        self.assertEqual(m["depth_status"], "ok")
        self.assertAlmostEqual(m["depth_pred_coverage"], 0.5, places=6)
        self.assertGreater(m["depth_absrel"], 0.49)
        self.assertAlmostEqual(m["depth_delta_125"], 0.5, places=6)

    def test_large_scale_invalid_pixel_clamp_after_scaling_counterexample(self) -> None:
        # Codex Gate #3 counterexample: 32 px (pred=0.002, GT=4.0) + 32 px (pred=0.0, GT=2.0).
        # scale = 2000; if clamped BEFORE scaling, min_depth * scale = 0.001 * 2000 = 2.0 == GT -> AbsRel=0!
        # Clamping AFTER scaling must keep invalid pixels at min_depth (0.001), giving AbsRel ~ 0.5, delta_125 = 0.5.
        gt = np.empty((1, 8, 8), dtype=np.float32)
        gt[0, :4, :] = 4.0
        gt[0, 4:, :] = 2.0
        pred = np.zeros((1, 8, 8), dtype=np.float32)
        pred[0, :4, :] = 0.002
        m = self.depth_fn(pred, gt)
        self.assertEqual(m["depth_status"], "ok")
        self.assertAlmostEqual(m["depth_pred_coverage"], 0.5, places=6)
        self.assertGreater(m["depth_absrel"], 0.49)
        self.assertAlmostEqual(m["depth_delta_125"], 0.5, places=6)

    def test_depth_aggregate_marks_incomplete_and_nulls_primary_metrics_on_unscored_failure(self) -> None:
        # Codex Gate #4 counterexample: 1 perfect scene + 1 missing-depth or exception scene.
        # Primary aggregate metrics MUST be None (never subset-only AbsRel=0 / delta_125=1)!
        ok_rec = {
            "status": "ok",
            "depth_status": "ok",
            "depth_absrel": 0.0,
            "depth_rmse": 0.0,
            "depth_delta_125": 1.0,
            "depth_pred_coverage": 1.0,
        }
        missing_depth_rec = {
            "status": "ok",
            "depth_status": "failed",
            "depth_failure_reason": "decoder_returned_no_depth",
        }
        agg_missing = self.summarize_depth(
            [ok_rec, missing_depth_rec], num_failed_scenes=0, depth_unit_scale=1.0
        )
        self.assertEqual(agg_missing["depth_aggregate_status"], "failed_incomplete")
        self.assertFalse(agg_missing["depth_all_scenes_ok"])
        self.assertEqual(agg_missing["num_depth_failed_scenes"], 1)
        self.assertEqual(agg_missing["num_depth_unscored_failed_scenes"], 1)
        self.assertIsNone(agg_missing["depth_absrel"])
        self.assertIsNone(agg_missing["depth_rmse"])
        self.assertIsNone(agg_missing["depth_delta_125"])
        self.assertIsNone(agg_missing["depth_pred_coverage"])
        self.assertAlmostEqual(agg_missing["depth_scored_only_absrel"], 0.0, places=6)

        exception_rec = {
            "status": "failed",
            "depth_status": "failed",
            "depth_failure_reason": "scene_failed: RuntimeError: boom",
        }
        agg_exc = self.summarize_depth(
            [ok_rec, exception_rec], num_failed_scenes=1, depth_unit_scale=1.0
        )
        self.assertEqual(agg_exc["depth_aggregate_status"], "failed_incomplete")
        self.assertFalse(agg_exc["depth_all_scenes_ok"])
        self.assertIsNone(agg_exc["depth_absrel"])

        agg_clean = self.summarize_depth(
            [ok_rec, ok_rec], num_failed_scenes=0, depth_unit_scale=1.0
        )
        self.assertEqual(agg_clean["depth_aggregate_status"], "ok")
        self.assertTrue(agg_clean["depth_all_scenes_ok"])
        self.assertAlmostEqual(agg_clean["depth_absrel"], 0.0, places=6)

    def test_depth_aggregate_marks_incomplete_when_any_scene_missing_gt_depth(self) -> None:
        ok_rec = {
            "status": "ok",
            "depth_status": "ok",
            "depth_absrel": 0.05,
            "depth_rmse": 0.10,
            "depth_delta_125": 0.98,
            "depth_pred_coverage": 1.0,
        }
        skipped_gt_rec = {
            "status": "ok",
            "depth_status": "skipped",
            "depth_failure_reason": "gt_depth_not_in_shard",
        }
        agg = self.summarize_depth(
            [ok_rec, skipped_gt_rec], num_failed_scenes=0, depth_unit_scale=1.0
        )
        self.assertEqual(agg["depth_aggregate_status"], "failed_incomplete")
        self.assertFalse(agg["depth_all_scenes_ok"])
        self.assertEqual(agg["num_depth_skipped_scenes"], 1)
        self.assertIsNone(agg["depth_absrel"])
        self.assertIsNone(agg["depth_rmse"])
        self.assertIsNone(agg["depth_delta_125"])
        self.assertIsNone(agg["depth_pred_coverage"])
        self.assertAlmostEqual(agg["depth_scored_only_absrel"], 0.05, places=6)


class TestPlyLosslessRoundtrip(unittest.TestCase):
    """Verify full-SH PLY write + numerical round-trip verification with plyfile."""

    def setUp(self) -> None:
        self.sh_mod = _import_module_from_path("gsplat_sh", GSPLAT_SH_PATH)
        self.infer_ns = _load_functions_from_file(
            INFER_PATH,
            ("_rotmat_to_quat_xyzw_np", "_quat_xyzw_to_rotmat_np", "verify_ply_roundtrip_np"),
            extra_globals={"rotate_gsplat_sh_np": self.sh_mod.rotate_gsplat_sh_np},
        )
        self.construct_attrs = _load_functions_from_file(
            PLY_EXPORT_PATH, ("construct_list_of_attributes",)
        )["construct_list_of_attributes"]

    def test_ply_roundtrip_preserves_all_sh_bands_and_attributes(self) -> None:
        from plyfile import PlyData, PlyElement

        rng = np.random.default_rng(7)
        n = 12
        d_sh = 9  # degree 2: 3 f_dc + 24 f_rest
        num_rest = 3 * (d_sh - 1)
        ext = np.eye(4, dtype=np.float32)
        ext[:3, :3] = _random_so3(rng).astype(np.float32)
        means = rng.normal(size=(n, 3)).astype(np.float32)
        scales = np.exp(rng.uniform(-3.0, 0.5, size=(n, 3))).astype(np.float32)
        q_xyzw = rng.normal(size=(n, 4)).astype(np.float32)
        q_xyzw /= np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
        harmonics = rng.normal(scale=0.3, size=(n, 3, d_sh)).astype(np.float32)
        opacities = rng.uniform(0.05, 0.95, size=(n,)).astype(np.float32)

        # Emulate export_ply's exact NumPy serialization
        view_rot = np.linalg.inv(ext[:3, :3].astype(np.float64))
        means_rot = (means.astype(np.float64) @ view_rot.T).astype(np.float32)
        rot_mats = view_rot[None] @ self.infer_ns["_quat_xyzw_to_rotmat_np"](q_xyzw)
        q_rot_xyzw = self.infer_ns["_rotmat_to_quat_xyzw_np"](rot_mats)
        q_rot_wxyz = np.concatenate([q_rot_xyzw[:, 3:4], q_rot_xyzw[:, :3]], axis=-1).astype(np.float32)
        sh_rot = self.sh_mod.rotate_gsplat_sh_np(harmonics.astype(np.float64), view_rot).astype(np.float32)
        f_dc = sh_rot[:, :, 0]
        f_rest = sh_rot[:, :, 1:].reshape(n, num_rest)
        op_logit = np.log(opacities / (1.0 - opacities))[:, None].astype(np.float32)
        sc_log = np.log(scales).astype(np.float32)

        dtype_full = [(a, "f4") for a in self.construct_attrs(num_rest)]
        elements = np.empty(n, dtype=dtype_full)
        attrs = np.concatenate(
            [means_rot, np.zeros((n, 3), dtype=np.float32), f_dc, f_rest, op_logit, sc_log, q_rot_wxyz],
            axis=1,
        )
        elements[:] = list(map(tuple, attrs))

        buf = io.BytesIO()
        PlyData([PlyElement.describe(elements, "vertex")]).write(buf)
        errors = self.infer_ns["verify_ply_roundtrip_np"](
            buf,
            extrinsics=ext,
            means=means,
            scales=scales,
            rotations_xyzw=q_xyzw,
            harmonics=harmonics,
            opacities=opacities,
            atol=1e-4,
        )
        for k, val in errors.items():
            self.assertLess(val, 1e-4, f"PLY field {k} exceeded tolerance: {val}")

        # Corrupt f_rest_0 and verify round-trip check catches it loudly (in-memory, read-only safe)
        elements["f_rest_0"][0] += 0.5
        buf_bad = io.BytesIO()
        PlyData([PlyElement.describe(elements, "vertex")]).write(buf_bad)
        with self.assertRaises(RuntimeError):
            self.infer_ns["verify_ply_roundtrip_np"](
                buf_bad,
                extrinsics=ext,
                means=means,
                scales=scales,
                rotations_xyzw=q_xyzw,
                harmonics=harmonics,
                opacities=opacities,
                atol=1e-4,
            )


class TestCodexAuditContracts(unittest.TestCase):
    def test_eval_native_mode_zero_target_rgb_leakage_and_gsplat_sh(self) -> None:
        src = EVAL_PATH.read_text(encoding="utf-8")
        self.assertNotIn("align_target_cameras", src)
        self.assertNotIn("from src.misc.sh_rotation import rotate_sh", src)
        self.assertIn("from src.misc.gsplat_sh import rotate_gsplat_sh", src)
        self.assertIn("align_native_gaussians_to_context_gt", src)
        self.assertIn("solve_similarity_transform", src)
        self.assertIn("apply_sim3_to_gaussians", src)
        self.assertIn("Context-only Sim(3) alignment failed", src)

    def test_eval_vram_hygiene_lpips_prewarm_and_try_finally_cleanup(self) -> None:
        src = EVAL_PATH.read_text(encoding="utf-8")
        self.assertNotIn("_ = _run_one_pass", src)
        self.assertIn("def _run_warmup_pass(", src)
        self.assertIn("canonicalize_device(args.device)", src)
        self.assertIn("get_lpips(eval_device)", src)
        self.assertIn('"baseline_vram_gib"', src)
        self.assertIn("finally:", src)
        self.assertIn("num_depth_failed_scenes", src)
        self.assertIn("num_depth_unscored_failed_scenes", src)
        self.assertIn("depth_aggregate_status", src)
        self.assertIn("failed_incomplete", src)
        self.assertIn("depth_all_scenes_ok", src)
        self.assertIn('failed_rec["depth_status"] = "failed"', src)
        self.assertIn("summarize_depth_records(", src)
        self.assertIn("--lpips_max_dim", src)
        self.assertIn("compute_lpips(ti, pred, max_dim=lpips_max_dim)", src)
        self.assertIn("if num_ok == 0:", src)
        self.assertIn("rescale_and_crop_views", src)
        self.assertNotIn("pose_free_prob = 1.0", src)

    def test_lpips_device_canonicalization_deduplicates_cuda_and_cuda_0(self) -> None:
        class FakeDevice:
            def __init__(self, spec, index=None):
                if isinstance(spec, FakeDevice):
                    self.type = spec.type
                    self.index = spec.index
                elif index is not None:
                    self.type = str(spec)
                    self.index = int(index)
                elif ":" in str(spec):
                    t, idx = str(spec).split(":", 1)
                    self.type = t
                    self.index = int(idx)
                else:
                    self.type = str(spec)
                    self.index = None

            def __eq__(self, other):
                return isinstance(other, FakeDevice) and (self.type, self.index) == (other.type, other.index)

            def __hash__(self):
                return hash((self.type, self.index))

        class FakeCuda:
            @staticmethod
            def current_device() -> int:
                return 0

        class FakeTorch:
            device = FakeDevice
            cuda = FakeCuda

        canon = _load_functions_from_file(
            METRICS_PATH,
            ("canonicalize_device",),
            extra_globals={"torch": FakeTorch},
        )["canonicalize_device"]
        self.assertEqual(canon("cuda"), canon("cuda:0"))
        self.assertEqual(canon(FakeDevice("cuda")), canon(FakeDevice("cuda", 0)))
        self.assertEqual(canon("cuda:2"), FakeDevice("cuda", 2))
        self.assertEqual(canon("cpu"), FakeDevice("cpu"))
        metrics_src = METRICS_PATH.read_text(encoding="utf-8")
        self.assertIn("return _get_lpips_cached(canonicalize_device(device))", metrics_src)

    def test_ply_export_preserves_f_rest_and_uses_gsplat_sh(self) -> None:
        src = PLY_EXPORT_PATH.read_text(encoding="utf-8")
        self.assertIn("from ..misc.gsplat_sh import rotate_gsplat_sh", src)
        self.assertIn("construct_list_of_attributes(num_rest)", src)
        self.assertNotIn("construct_list_of_attributes(0)", src)

    def test_infer_reads_projection_cameras_and_runs_numerical_ply_roundtrip(self) -> None:
        src = INFER_PATH.read_text(encoding="utf-8")
        self.assertNotIn("pred_extrinsics", src)
        self.assertNotIn("pred_intrinsics", src)
        self.assertIn("projection_extrinsics", src)
        self.assertIn("projection_intrinsics", src)
        self.assertIn("predicted_camera_native", src)
        self.assertIn("rescale_and_crop_views", src)
        self.assertIn("--cameras_json", src)
        self.assertIn("verify_ply_roundtrip_np", src)
        self.assertIn("_cov_to_scales_rotations_xyzw", src)
        self.assertIn("return_projection_features=False", src)

    def test_encoder_syncs_align_metric_scale_and_model_wrapper_preserves_viz(self) -> None:
        enc_src = ENCODER_PATH.read_text(encoding="utf-8")
        self.assertIn("orig_align_metric_scale", enc_src)
        self.assertIn("self.depth_predictor.align_metric_scale = False", enc_src)
        self.assertIn("self.depth_predictor.align_metric_scale = True", enc_src)
        self.assertIn("self.depth_predictor.align_metric_scale = orig_align_metric_scale", enc_src)

        wrap_src = WRAPPER_PATH.read_text(encoding="utf-8")
        self.assertIn(
            "return_projection_features=not self.train_cfg.no_log_projections",
            wrap_src,
        )

        omega_src = OMEGA_PATH.read_text(encoding="utf-8")
        self.assertIn(
            'if self.align_metric_scale and self.geometry_mode != "predicted_camera_native":',
            omega_src,
        )

    def test_mock_depth_predictor_syncs_and_restores_mode_and_align_metric_scale(self) -> None:
        resolve = _load_functions_from_file(
            ENCODER_PATH,
            ("resolve_vggt_geometry_mode",),
            const_names=("VALID_VGGT_GEOMETRY_MODES",),
        )["resolve_vggt_geometry_mode"]
        seen: list[tuple[str, bool]] = []

        class MockDepthPredictor:
            def __init__(self) -> None:
                self.geometry_mode = "dataset_camera_scaled_depth"
                self.align_metric_scale = True

            def __call__(self):
                seen.append((self.geometry_mode, self.align_metric_scale))

        dp = MockDepthPredictor()
        for kwargs in [
            {"pose_free": False},
            {"pose_free": True},
            {"pose_free": True, "geometry_mode": "predicted_camera_native"},
        ]:
            orig_mode = dp.geometry_mode
            orig_align = dp.align_metric_scale
            eff, _ = resolve(orig_mode, training=False, pose_free_prob=0.55, **kwargs)
            dp.geometry_mode = eff
            if eff == "predicted_camera_native":
                dp.align_metric_scale = False
            elif eff == "predicted_camera_sim3":
                dp.align_metric_scale = True
            else:
                dp.align_metric_scale = orig_align
            try:
                dp()
            finally:
                dp.geometry_mode = orig_mode
                dp.align_metric_scale = orig_align
            self.assertEqual(dp.geometry_mode, "dataset_camera_scaled_depth")
            self.assertTrue(dp.align_metric_scale)

        self.assertEqual(
            seen,
            [
                ("dataset_camera_scaled_depth", True),
                ("predicted_camera_sim3", True),
                ("predicted_camera_native", False),
            ],
        )


if __name__ == "__main__":
    unittest.main()
