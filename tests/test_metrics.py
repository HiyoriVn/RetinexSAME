"""Numerical verification tests for core/metrics.py."""

from __future__ import annotations

import math
import numpy as np
import pytest

from core.metrics import (
    ZReferenceConfig,
    compute_ag,
    compute_ci,
    compute_entropy_from_u8,
    compute_mae,
    compute_mli,
    compute_mse,
    compute_psnr,
    compute_ssim,
    compute_z_reference,
    evaluate_image,
)


def test_constant_image_metrics() -> None:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    rep = evaluate_image(img, gt_rgb=None)
    assert rep.has_ground_truth is False
    assert rep.psnr is None
    assert rep.ssim is None
    assert np.isclose(rep.ci, 0.0, atol=1e-12)
    assert np.isclose(rep.entropy, 0.0, atol=1e-12)
    assert np.isclose(rep.ag, 0.0, atol=1e-12)
    assert 0.4 < rep.mli < 0.7


def test_identical_image_psnr_ssim() -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)
    rep = evaluate_image(img, gt_rgb=img)
    assert rep.has_ground_truth is True
    assert math.isinf(rep.psnr)
    assert np.isclose(rep.ssim, 1.0, atol=1e-6)
    assert np.isclose(rep.mse, 0.0, atol=1e-12)
    assert np.isclose(rep.mae, 0.0, atol=1e-12)
    assert rep.error_map is not None
    assert np.allclose(rep.error_map, 0.0)


def test_entropy_known_distributions() -> None:
    # Constant -> 0 bits
    const = np.full((16, 16), 42, dtype=np.uint8)
    assert np.isclose(compute_entropy_from_u8(const), 0.0)

    # 2 equiprobable values -> 1.0 bit
    half = np.zeros((16, 16), dtype=np.uint8)
    half[:, 8:] = 255
    assert np.isclose(compute_entropy_from_u8(half), 1.0, atol=1e-12)

    # 256 equiprobable values -> 8.0 bits
    uniform = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.isclose(compute_entropy_from_u8(uniform), 8.0, atol=1e-12)


def test_ag_known_matrix_upper_left_finite_differences() -> None:
    # Matrix L = [[0.0, 0.2, 0.4],
    #             [0.3, 0.5, 0.7]]
    # dx = [[0.2, 0.2]], dy = [[0.3, 0.3]]
    # Canonical competition_metrics.py: AG = mean(sqrt(dx^2 + dy^2)) (no sqrt(2) divisor)
    l_mat = np.array([[0.0, 0.2, 0.4], [0.3, 0.5, 0.7]], dtype=np.float64)
    expected = math.sqrt(0.2**2 + 0.3**2)
    assert np.isclose(compute_ag(l_mat), expected, atol=1e-12)


def test_ci_population_std_ddof_zero() -> None:
    arr = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    assert np.isclose(compute_mli(arr), 0.5, atol=1e-12)
    assert np.isclose(compute_ci(arr), 0.5, atol=1e-12)  # population std = 0.5 (sample std would be 0.57735)


def test_z_score_calculation() -> None:
    cfg = ZReferenceConfig(
        reference_stats={
            "MLI": {"mean": 0.5, "std": 0.1},
            "CI": {"mean": 0.2, "std": 0.05},
            "Entropy": {"mean": 7.0, "std": 0.5},
            "AG": {"mean": 0.1, "std": 0.02},
        },
        weights={"MLI": 1.0, "CI": 1.0, "Entropy": 1.0, "AG": 1.0},
    )
    z_total, parts = compute_z_reference(0.6, 0.25, 7.5, 0.12, cfg)
    assert parts is not None
    assert np.isclose(parts["MLI"], 1.0)
    assert np.isclose(parts["CI"], 1.0)
    assert np.isclose(parts["Entropy"], 1.0)
    assert np.isclose(parts["AG"], 1.0)
    assert np.isclose(z_total, 4.0)


def test_psnr_known_mse() -> None:
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = np.full((16, 16, 3), 51, dtype=np.uint8)  # 51/255 = 0.2 exactly
    assert np.isclose(compute_mse(a, b), 0.04, atol=1e-6)
    assert np.isclose(compute_mae(a, b), 0.2, atol=1e-6)
    assert np.isclose(compute_psnr(a, b), 10.0 * math.log10(25.0), atol=1e-4)
    assert 0.0 <= compute_ssim(a, b) <= 1.0


def test_skimage_rgb2lab_convention_and_parity_flag() -> None:
    from skimage.color import rgb2lab as skimage_rgb2lab
    from core.metrics import extract_lab_luminance

    rng = np.random.default_rng(7)
    rgb_u8 = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    l_u8, l_norm = extract_lab_luminance(rgb_u8)
    expected_l = np.clip(skimage_rgb2lab(rgb_u8.astype(np.float64) / 255.0)[:, :, 0] / 100.0, 0.0, 1.0)
    assert np.allclose(l_norm, expected_l, atol=1e-12)
    assert l_u8.dtype == np.uint8

    rep = evaluate_image(rgb_u8, gt_rgb=None)
    assert "skimage.color.rgb2lab" in rep.lab_backend
    assert rep.evaluator_parity_verified is True

