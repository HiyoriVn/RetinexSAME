"""Scientific image quality metrics evaluator — Canonical V6 Research Engine.

Uses the exact exported `algorithms/v6_research/competition_metrics.py` evaluator:
- Input: RGB uint8 HWC (float32 [0,1] inputs are quantized via rint(clip(x*255, 0, 255)) to uint8).
- Reference-free metrics (MLI, CI, Entropy, AG, Z-Reference):
  - CIELAB L* normalized to [0, 1] via `skimage.color.rgb2lab(rgb_f64)[:, :, 0] / 100.0`, clipped to [0, 1].
  - MLI = mean(L)
  - CI = std(L, ddof=0) (population standard deviation)
  - Entropy = base-2 Shannon entropy of 256-bin histogram of rint(L * 255).astype(uint8)
  - AG = mean(sqrt(dx^2 + dy^2)) on shared forward difference domain (NO division by sqrt(2))
  - Z-Reference = mean of the 4 standardized metrics [MLI, CI, Entropy, AG] using the fixed 5x4 REFERENCE matrix.
    MU and SIGMA are NEVER recomputed from user images or test sets.
- Full-reference metrics (PSNR, SSIM, MAE, MSE, error_map) are computed ONLY when Ground Truth is supplied
  with identical shape; otherwise they remain None (displayed as N/A).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from skimage.color import rgb2lab as skimage_rgb2lab
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim

from core.image_io import float32_to_uint8, uint8_to_float32


# Canonical frozen 5x4 reference matrix from V6 Final Benchmark
REFERENCE = np.array(
    [
        [0.3317, 0.1963, 7.2184, 0.1052],
        [0.2259, 0.2085, 6.8703, 0.0793],
        [0.2425, 0.1192, 6.5764, 0.0240],
        [0.1948, 0.1273, 6.4399, 0.0647],
        [0.2724, 0.0922, 6.2910, 0.0207],
    ],
    dtype=np.float64,
)
MU = REFERENCE.mean(axis=0)
SIGMA = REFERENCE.std(axis=0, ddof=0)


def _get_authoritative_calculate_metrics():
    """Import canonical `calculate_metrics` from `algorithms/v6_research/competition_metrics.py`."""
    v6_dir = Path(__file__).resolve().parent.parent / "algorithms" / "v6_research"
    if v6_dir.exists() and str(v6_dir) not in sys.path:
        sys.path.insert(0, str(v6_dir))
    try:
        from competition_metrics import calculate_metrics
        return calculate_metrics
    except Exception:
        return None


def _ensure_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    return float32_to_uint8(uint8_to_float32(arr))


@dataclass
class ZReferenceConfig:
    """Configuration for fixed-reference Z-Reference calculation."""

    label: str = "Z-Reference (Fixed-Reference Research Score — Unconfirmed Official Leaderboard)"
    is_official_confirmed: bool = False
    reference_stats: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "MLI": {"mean": float(MU[0]), "std": float(SIGMA[0])},
            "CI": {"mean": float(MU[1]), "std": float(SIGMA[1])},
            "Entropy": {"mean": float(MU[2]), "std": float(SIGMA[2])},
            "AG": {"mean": float(MU[3]), "std": float(SIGMA[3])},
        }
    )
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "MLI": 0.25,
            "CI": 0.25,
            "Entropy": 0.25,
            "AG": 0.25,
        }
    )

    @classmethod
    def from_json(cls, path: str | Path) -> "ZReferenceConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            label=data.get("label", cls.label),
            is_official_confirmed=bool(data.get("is_official_confirmed", False)),
            reference_stats=data.get("reference_stats", cls().reference_stats),
            weights=data.get("weights", {"MLI": 0.25, "CI": 0.25, "Entropy": 0.25, "AG": 0.25}),
        )


@dataclass
class MetricReport:
    """Structured output of reference-free and optional full-reference evaluation."""

    mli: float
    ci: float
    entropy: float
    ag: float
    z_reference: Optional[float] = None
    z_components: Optional[Dict[str, float]] = None
    z_label: str = "Z-Reference (Fixed-Reference Research Score — Unconfirmed Official Leaderboard)"
    # Full-reference metrics (None when no ground truth is supplied)
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    mae: Optional[float] = None
    mse: Optional[float] = None
    error_map: Optional[np.ndarray] = None
    has_ground_truth: bool = False
    lab_backend: str = "competition_metrics.py (skimage.color.rgb2lab uint8/255 -> L*/100)"
    evaluator_parity_verified: bool = True

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "MLI": self.mli,
            "CI": self.ci,
            "Entropy": self.entropy,
            "AG": self.ag,
            "Z_Reference": self.z_reference,
            "Z_Label": self.z_label,
            "has_ground_truth": self.has_ground_truth,
            "lab_backend": self.lab_backend,
            "evaluator_parity_verified": self.evaluator_parity_verified,
            "PSNR": self.psnr if self.has_ground_truth else None,
            "SSIM": self.ssim if self.has_ground_truth else None,
            "MAE": self.mae if self.has_ground_truth else None,
            "MSE": self.mse if self.has_ground_truth else None,
        }
        return out


def extract_lab_luminance(image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CIE Lab luminance via skimage.color.rgb2lab on uint8 RGB / 255.0.

    Returns:
        (L_u8 quantized in [0, 255], L_norm float64 in [0.0, 1.0])
    """
    u8 = _ensure_uint8_rgb(image_rgb)
    rgb_f64 = u8.astype(np.float64) / 255.0
    lab = skimage_rgb2lab(rgb_f64)
    l_norm = np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0)
    l_u8 = np.rint(l_norm * 255.0).astype(np.uint8)
    return l_u8, l_norm


def compute_mli(l_norm: np.ndarray) -> float:
    """Mean Light Intensity: mean(L) with L in [0, 1]."""
    return float(np.mean(l_norm, dtype=np.float64))


def compute_ci(l_norm: np.ndarray) -> float:
    """Contrast Index: population standard deviation (ddof=0) of L in [0, 1]."""
    return float(np.std(l_norm, ddof=0, dtype=np.float64))


def compute_entropy_from_u8(l_u8: np.ndarray) -> float:
    """Shannon entropy (bits, base 2) of 256-bin quantized luminance histogram."""
    hist = np.bincount(l_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def compute_ag(l_norm: np.ndarray) -> float:
    """Average Gradient matching canonical competition_metrics.py (NO sqrt(2) divisor).

    dx = L[:-1, 1:] - L[:-1, :-1]
    dy = L[1:, :-1] - L[:-1, :-1]
    AG = mean(sqrt(dx^2 + dy^2))
    """
    if l_norm.ndim != 2:
        raise ValueError(f"Expected 2D luminance array, got shape {l_norm.shape}")
    h, w = l_norm.shape
    if h < 2 or w < 2:
        return 0.0
    arr = l_norm.astype(np.float64, copy=False)
    dx = arr[:-1, 1:] - arr[:-1, :-1]
    dy = arr[1:, :-1] - arr[:-1, :-1]
    grad_mag = np.sqrt(dx * dx + dy * dy)
    return float(np.mean(grad_mag, dtype=np.float64))


def compute_z_reference(
    mli: float,
    ci: float,
    entropy: float,
    ag: float,
    config: Optional[ZReferenceConfig] = None,
) -> Tuple[Optional[float], Optional[Dict[str, float]]]:
    """Compute Z-Reference as the mean of 4 standardized metrics [MLI, CI, Entropy, AG]."""
    if config is None:
        vals = np.array([mli, ci, entropy, ag], dtype=np.float64)
        z_vec = (vals - MU) / SIGMA
        z_parts = {
            "MLI": float(z_vec[0]),
            "CI": float(z_vec[1]),
            "Entropy": float(z_vec[2]),
            "AG": float(z_vec[3]),
        }
        return float(np.mean(z_vec)), z_parts

    if not config.reference_stats:
        return None, None
    values = {"MLI": mli, "CI": ci, "Entropy": entropy, "AG": ag}
    z_parts = {}
    total = 0.0
    for key, val in values.items():
        stats = config.reference_stats.get(key)
        if not stats or stats.get("std", 0.0) <= 0.0:
            return None, None
        z_val = (val - float(stats["mean"])) / float(stats["std"])
        z_parts[key] = float(z_val)
        weight = float(config.weights.get(key, 0.25))
        total += weight * z_val
    return float(total), z_parts


def compute_mse(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Mean Squared Error in [0, 1] float64 RGB space (quantized uint8/255)."""
    p = _ensure_uint8_rgb(pred_rgb).astype(np.float64) / 255.0
    g = _ensure_uint8_rgb(gt_rgb).astype(np.float64) / 255.0
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return float(np.mean((p - g) ** 2))


def compute_mae(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Mean Absolute Error in [0, 1] float64 RGB space (quantized uint8/255)."""
    p = _ensure_uint8_rgb(pred_rgb).astype(np.float64) / 255.0
    g = _ensure_uint8_rgb(gt_rgb).astype(np.float64) / 255.0
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return float(np.mean(np.abs(p - g)))


def compute_psnr(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) on uint8 RGB (data_range=255), returning inf if identical."""
    p_u8 = _ensure_uint8_rgb(pred_rgb)
    g_u8 = _ensure_uint8_rgb(gt_rgb)
    if p_u8.shape != g_u8.shape:
        raise ValueError(f"Shape mismatch: pred {p_u8.shape} vs gt {g_u8.shape}")
    if np.array_equal(p_u8, g_u8):
        return float("inf")
    return float(skimage_psnr(g_u8, p_u8, data_range=255))


def compute_ssim(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) on uint8 RGB (data_range=255)."""
    p_u8 = _ensure_uint8_rgb(pred_rgb)
    g_u8 = _ensure_uint8_rgb(gt_rgb)
    if p_u8.shape != g_u8.shape:
        raise ValueError(f"Shape mismatch: pred {p_u8.shape} vs gt {g_u8.shape}")
    min_side = min(p_u8.shape[0], p_u8.shape[1])
    if min_side >= 7:
        return float(skimage_ssim(g_u8, p_u8, channel_axis=-1, data_range=255))
    win_size = min_side if min_side % 2 == 1 else max(1, min_side - 1)
    if win_size < 3:
        return 1.0 if np.array_equal(p_u8, g_u8) else 0.0
    return float(skimage_ssim(g_u8, p_u8, channel_axis=-1, data_range=255, win_size=win_size))


def compute_error_map(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> np.ndarray:
    """Per-pixel mean absolute RGB error map in [0, 1], shape (H, W) float32."""
    p = _ensure_uint8_rgb(pred_rgb).astype(np.float32) / 255.0
    g = _ensure_uint8_rgb(gt_rgb).astype(np.float32) / 255.0
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return np.mean(np.abs(p - g), axis=2).astype(np.float32)


def evaluate_image(
    pred_rgb: np.ndarray,
    gt_rgb: Optional[np.ndarray] = None,
    z_config: Optional[ZReferenceConfig] = None,
) -> MetricReport:
    """Evaluate reference-free and (only if gt_rgb provided) full-reference metrics via competition_metrics.py."""
    pred_u8 = _ensure_uint8_rgb(pred_rgb)
    gt_u8 = _ensure_uint8_rgb(gt_rgb) if gt_rgb is not None else None
    if gt_u8 is not None and pred_u8.shape != gt_u8.shape:
        raise ValueError(f"Shape mismatch: pred {pred_u8.shape} vs gt {gt_u8.shape}")

    calc_fn = _get_authoritative_calculate_metrics()
    min_side = min(pred_u8.shape[0], pred_u8.shape[1])

    if calc_fn is not None and min_side >= 7:
        raw = calc_fn(pred_u8, gt=gt_u8)
        mli = float(raw["MLI"])
        ci = float(raw["CI"])
        entropy = float(raw["Entropy"])
        ag = float(raw["AG"])
        parity_ok = True
        if gt_u8 is not None:
            psnr = float("inf") if np.array_equal(pred_u8, gt_u8) else float(raw["PSNR"])
            ssim = float(raw["SSIM"])
            mae = float(raw["MAE"])
            mse = float(raw["MSE"])
        else:
            psnr = ssim = mae = mse = None
    else:
        l_u8, l_norm = extract_lab_luminance(pred_u8)
        mli = compute_mli(l_norm)
        ci = compute_ci(l_norm)
        entropy = compute_entropy_from_u8(l_u8)
        ag = compute_ag(l_norm)
        parity_ok = calc_fn is not None
        if gt_u8 is not None:
            mse = compute_mse(pred_u8, gt_u8)
            mae = compute_mae(pred_u8, gt_u8)
            psnr = compute_psnr(pred_u8, gt_u8)
            ssim = compute_ssim(pred_u8, gt_u8)
        else:
            psnr = ssim = mae = mse = None

    z_ref, z_parts = compute_z_reference(mli, ci, entropy, ag, z_config)
    z_label = (
        z_config.label
        if z_config is not None
        else "Z-Reference (Fixed-Reference Research Score — Unconfirmed Official Leaderboard)"
    )

    if gt_u8 is None:
        return MetricReport(
            mli=mli,
            ci=ci,
            entropy=entropy,
            ag=ag,
            z_reference=z_ref,
            z_components=z_parts,
            z_label=z_label,
            has_ground_truth=False,
            evaluator_parity_verified=parity_ok,
        )

    err_map = compute_error_map(pred_u8, gt_u8)
    return MetricReport(
        mli=mli,
        ci=ci,
        entropy=entropy,
        ag=ag,
        z_reference=z_ref,
        z_components=z_parts,
        z_label=z_label,
        psnr=psnr,
        ssim=ssim,
        mae=mae,
        mse=mse,
        error_map=err_map,
        has_ground_truth=True,
        evaluator_parity_verified=parity_ok,
    )
