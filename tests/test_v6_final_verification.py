"""Phase 06 — Comprehensive Verification & Regression Test Suite for Retinexformer V6 Research Software."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from core.image_io import compute_sha256, float32_to_uint8, load_image_rgb_float, save_image_rgb, uint8_to_float32
from core.metrics import (
    MU,
    REFERENCE,
    SIGMA,
    compute_ag,
    compute_ci,
    compute_entropy_from_u8,
    compute_mli,
    compute_z_reference,
    evaluate_image,
)
from core.v6_engine import (
    CANONICAL_METHODS,
    EXPECTED_FUSION_PARAMS,
    EXPECTED_V4_PARAMS,
    EXPECTED_V4_SHA256,
    PRESETS,
    V6InferenceEngine,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Asset & Integrity Tests
# ---------------------------------------------------------------------------
def test_canonical_asset_registry_and_checksums():
    reg_path = REPO_ROOT / "configs" / "v6_asset_registry.json"
    assert reg_path.exists()
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["V4_best_z.pth"]["sha256"] == EXPECTED_V4_SHA256

    v4_ckpt = REPO_ROOT / "models" / "checkpoints" / "V4_best_z.pth"
    assert v4_ckpt.exists()
    assert compute_sha256(v4_ckpt) == EXPECTED_V4_SHA256

    for name in ("B_iter_500.pt", "C_iter_500.pt", "D_iter_500.pt", "E_iter_250.pt"):
        p = REPO_ROOT / "models" / "checkpoints" / name
        assert p.exists(), f"Missing {p}"
        assert compute_sha256(p) == reg[name]["sha256"]


def test_frozen_configs_and_license():
    assert (REPO_ROOT / "models" / "RETINEXFORMER_LICENSE.txt").exists()
    d04 = json.loads((REPO_ROOT / "configs" / "v6_frozen" / "D04_config.json").read_text(encoding="utf-8"))
    assert d04["clip_limit"] == 6.0
    assert d04["alpha"] == 1.0
    assert d04["contrast_min_weight"] == 0.3
    assert d04["gains"] == [12.0, 6.0, 0.5]
    assert d04["noise_strength"] == 1.0
    assert d04["min_gain"] == 0.1
    assert d04["structure_gamma"] == 0.8
    assert d04["detail_mix"] == 0.25
    assert d04["fusion_mode"] == "parallel"
    assert d04["gamma"] == 0.95
    assert d04["sigmas"] == [0.7, 1.5, 3.0]


def test_strict_checkpoint_loading_and_parameter_counts():
    engine = V6InferenceEngine(project_root=REPO_ROOT)
    ok, missing = engine.check_assets_ready()
    assert ok, f"Missing V6 assets: {missing}"

    v4 = engine._load_v4(torch.device("cpu"))
    assert sum(p.numel() for p in v4.parameters()) == EXPECTED_V4_PARAMS
    assert not any(p.requires_grad for p in v4.parameters())
    assert not v4.training

    for spec in CANONICAL_METHODS:
        if spec.fusion_ckpt:
            fmodel = engine._load_fusion(spec, torch.device("cpu"))
            assert sum(p.numel() for p in fmodel.parameters()) == EXPECTED_FUSION_PARAMS
            assert not any(p.requires_grad for p in fmodel.parameters())
            assert not fmodel.training


# ---------------------------------------------------------------------------
# 2. Numerical & Metric Parity Tests
# ---------------------------------------------------------------------------
def test_metric_exact_parity_with_competition_metrics():
    sys.path.insert(0, str(REPO_ROOT / "algorithms" / "v6_research"))
    from competition_metrics import calculate_metrics

    rng = np.random.default_rng(12345)
    img = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    gt = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)

    ref = calculate_metrics(img, gt=gt)
    rep = evaluate_image(img, gt_rgb=gt)

    assert rep.evaluator_parity_verified is True
    assert abs(rep.mli - ref["MLI"]) < 1e-12
    assert abs(rep.ci - ref["CI"]) < 1e-12
    assert abs(rep.entropy - ref["Entropy"]) < 1e-12
    assert abs(rep.ag - ref["AG"]) < 1e-12
    assert abs(rep.psnr - ref["PSNR"]) < 1e-12
    assert abs(rep.ssim - ref["SSIM"]) < 1e-12
    assert abs(rep.mae - ref["MAE"]) < 1e-12
    assert abs(rep.mse - ref["MSE"]) < 1e-12

    # Verify Z-Reference exact formula against fixed 5x4 REFERENCE matrix
    vals = np.array([ref["MLI"], ref["CI"], ref["Entropy"], ref["AG"]], dtype=np.float64)
    expected_z = float(np.mean((vals - MU) / SIGMA))
    assert abs(rep.z_reference - expected_z) < 1e-12


def test_metrics_edge_cases():
    # Identical image -> PSNR inf, SSIM 1.0, MAE 0, MSE 0
    rng = np.random.default_rng(7)
    img = rng.integers(10, 240, size=(32, 32, 3), dtype=np.uint8)
    rep_id = evaluate_image(img, gt_rgb=img.copy())
    assert math.isinf(rep_id.psnr)
    assert abs(rep_id.ssim - 1.0) < 1e-9
    assert rep_id.mae == 0.0
    assert rep_id.mse == 0.0

    # Constant image -> CI == 0, AG == 0, Entropy == 0
    const = np.full((32, 32, 3), 128, dtype=np.uint8)
    rep_const = evaluate_image(const, gt_rgb=None)
    assert np.isclose(rep_const.ci, 0.0, atol=1e-12)
    assert np.isclose(rep_const.ag, 0.0, atol=1e-12)
    assert np.isclose(rep_const.entropy, 0.0, atol=1e-12)
    assert rep_const.has_ground_truth is False
    assert rep_const.psnr is None
    assert rep_const.ssim is None
    assert rep_const.mae is None
    assert rep_const.mse is None

    # Invalid input shape raises ValueError
    with pytest.raises(ValueError):
        evaluate_image(np.zeros((16, 16), dtype=np.uint8))


def test_rgb_float_uint8_roundtrip():
    rng = np.random.default_rng(99)
    u8 = rng.integers(0, 256, size=(24, 30, 3), dtype=np.uint8)
    f32 = uint8_to_float32(u8)
    back = float32_to_uint8(f32)
    assert np.array_equal(u8, back)


# ---------------------------------------------------------------------------
# 3. Pipeline Tests — 10/10 Methods, Odd Dimensions, Determinism, CUDA & CPU
# ---------------------------------------------------------------------------
def test_all_10_pipelines_cpu_and_v4_reuse():
    engine = V6InferenceEngine(project_root=REPO_ROOT)
    # Odd dimensions (37 x 53) to verify reflect padding + exact crop
    rng = np.random.default_rng(2026)
    low = rng.integers(5, 65, size=(37, 53, 3), dtype=np.uint8)
    gt = rng.integers(80, 220, size=(37, 53, 3), dtype=np.uint8)

    v4_before_sha = compute_sha256(REPO_ROOT / "models" / "checkpoints" / "V4_best_z.pth")
    all_ids = [m.id for m in CANONICAL_METHODS]
    v4_u8, v4_ms, results = engine.compare_methods(low, all_ids, gt_rgb=gt, device_preference="cpu")

    assert v4_u8.shape == low.shape and v4_u8.dtype == np.uint8
    assert v4_ms > 0.0
    assert len(results) == 10

    for res in results:
        assert res.v4_reused is True
        assert res.output_u8.shape == low.shape
        assert res.output_u8.dtype == np.uint8
        assert np.isfinite(res.metrics.z_reference)
        assert res.metrics.has_ground_truth is True
        assert np.isfinite(res.metrics.ssim)

    # Repeated inference determinism on M05
    res_a = engine.run_method("M05", low, v4_u8=v4_u8, device_preference="cpu")
    res_b = engine.run_method("M05", low, v4_u8=v4_u8, device_preference="cpu")
    assert np.array_equal(res_a.output_u8, res_b.output_u8)

    # Checkpoint untouched
    assert compute_sha256(REPO_ROOT / "models" / "checkpoints" / "V4_best_z.pth") == v4_before_sha


def test_tiny_image_rejected_without_silent_resize():
    engine = V6InferenceEngine(project_root=REPO_ROOT)
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        engine.run_v4_backbone(tiny, device_preference="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_inference_m05_and_m09():
    engine = V6InferenceEngine(project_root=REPO_ROOT)
    low = load_image_rgb_float(REPO_ROOT / "samples" / "low" / "scene_01_low.png")
    gt = load_image_rgb_float(REPO_ROOT / "samples" / "gt" / "scene_01_gt.png")
    v4_u8, v4_ms, results = engine.compare_methods(low, ["M05", "M09"], gt_rgb=gt, device_preference="cuda")
    assert len(results) == 2
    assert "CUDA" in results[0].device_str
    assert v4_u8.shape == low.shape


# ---------------------------------------------------------------------------
# 4. Saved Kaggle Research Benchmark CSV Integrity Tests
# ---------------------------------------------------------------------------
def test_saved_kaggle_benchmark_csvs_present():
    fb = REPO_ROOT / "research" / "final_benchmark"
    for fname in (
        "FINAL_RESULTS.csv",
        "candidate_registry.csv",
        "validation_regression_summary.csv",
        "test_metrics_per_image.csv",
        "paired_bootstrap.csv",
        "pareto.csv",
        "runtime_summary.csv",
    ):
        assert (fb / fname).exists(), f"Missing {fname}"
    assert len(list((fb / "figures").glob("*.png"))) >= 10
