"""Scientific image quality metrics evaluator for Low-Light Image Enhancement Studio.

Conventions (aligned with authoritative Kaggle evaluator specification; numerical parity
is NOT claimed until `competition_metrics.py` is supplied and equivalence-tested):
- Reference-free metrics (MLI, CI, Entropy, AG) operate on CIE Lab luminance via
  `skimage.color.rgb2lab` on RGB images normalized to [0.0, 1.0]:
  - L_norm = np.clip(rgb2lab(rgb_f64)[:, :, 0] / 100.0, 0.0, 1.0)
  - L_u8 = np.rint(L_norm * 255.0).astype(np.uint8) for 256-bin histogram entropy
- MLI (Mean Luminance Index): mean(L_norm)
- CI (Contrast Index): population standard deviation of L_norm (ddof=0)
- Entropy: Shannon entropy (bits) of 256-bin histogram of quantized luminance L_u8
- AG (Average Gradient): mean of sqrt((dx^2 + dy^2) / 2) using shared upper-left finite differences:
    dx = L_norm[:-1, 1:] - L_norm[:-1, :-1]
    dy = L_norm[1:, :-1] - L_norm[:-1, :-1]
- Full-reference metrics (PSNR, SSIM, MAE, MSE, error_map) are computed ONLY when ground truth is supplied.
- Z-Reference is explicitly labelled as a fixed-reference research score unless official competition
  normalization statistics are confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from skimage.color import rgb2lab as skimage_rgb2lab
from skimage.metrics import structural_similarity as skimage_ssim

from core.image_io import uint8_to_float32


@dataclass
class ZReferenceConfig:
    """Configuration for fixed-reference Z-Reference calculation."""

    label: str = "Z-Reference (Fixed-Reference Research Score)"
    is_official_confirmed: bool = False
    reference_stats: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "MLI": {"mean": 0.45, "std": 0.12},
            "CI": {"mean": 0.20, "std": 0.06},
            "Entropy": {"mean": 7.00, "std": 0.50},
            "AG": {"mean": 0.05, "std": 0.02},
        }
    )
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "MLI": 1.0,
            "CI": 1.0,
            "Entropy": 1.0,
            "AG": 1.0,
        }
    )

    @classmethod
    def from_json(cls, path: str | Path) -> "ZReferenceConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            label=data.get("label", cls.label),
            is_official_confirmed=bool(data.get("is_official_confirmed", False)),
            reference_stats=data.get("reference_stats", {}),
            weights=data.get("weights", {"MLI": 1.0, "CI": 1.0, "Entropy": 1.0, "AG": 1.0}),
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
    z_label: str = "Z-Reference (Fixed-Reference Research Score — Unconfirmed Official Stats)"
    # Full-reference metrics (None when no ground truth is supplied)
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    mae: Optional[float] = None
    mse: Optional[float] = None
    error_map: Optional[np.ndarray] = None
    has_ground_truth: bool = False
    lab_backend: str = "skimage.color.rgb2lab (RGB [0,1] -> L*/100)"
    evaluator_parity_verified: bool = False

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
        }
        if self.has_ground_truth:
            out.update(
                {
                    "PSNR": self.psnr,
                    "SSIM": self.ssim,
                    "MAE": self.mae,
                    "MSE": self.mse,
                }
            )
        return out


def extract_lab_luminance(image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract CIE Lab luminance via skimage.color.rgb2lab on RGB normalized to [0, 1].

    Returns:
        (L_u8 quantized in [0, 255], L_norm float64 in [0.0, 1.0])
    """
    rgb_f64 = uint8_to_float32(image_rgb).astype(np.float64)
    if rgb_f64.ndim != 3 or rgb_f64.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_f64.shape}")
    lab = skimage_rgb2lab(np.clip(rgb_f64, 0.0, 1.0))
    l_norm = np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0)
    l_u8 = np.rint(l_norm * 255.0).astype(np.uint8)
    return l_u8, l_norm


def compute_mli(l_norm: np.ndarray) -> float:
    """Mean Luminance Index: mean(L) with L in [0, 1]."""
    return float(np.mean(l_norm, dtype=np.float64))


def compute_ci(l_norm: np.ndarray) -> float:
    """Contrast Index: population standard deviation (ddof=0) of L in [0, 1]."""
    return float(np.std(l_norm, ddof=0, dtype=np.float64))


def compute_entropy_from_u8(l_u8: np.ndarray) -> float:
    """Shannon entropy (bits) of 256-bin quantized luminance histogram."""
    hist = np.bincount(l_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def compute_ag(l_norm: np.ndarray) -> float:
    """Average Gradient using shared upper-left finite differences on L in [0, 1].

    dx = L[:-1, 1:] - L[:-1, :-1]
    dy = L[1:, :-1] - L[:-1, :-1]
    AG = mean(sqrt((dx^2 + dy^2) / 2))
    """
    if l_norm.ndim != 2:
        raise ValueError(f"Expected 2D luminance array, got shape {l_norm.shape}")
    h, w = l_norm.shape
    if h < 2 or w < 2:
        return 0.0
    arr = l_norm.astype(np.float64, copy=False)
    dx = arr[:-1, 1:] - arr[:-1, :-1]
    dy = arr[1:, :-1] - arr[:-1, :-1]
    grad_mag = np.sqrt(0.5 * (dx * dx + dy * dy))
    return float(np.mean(grad_mag, dtype=np.float64))


def compute_z_reference(
    mli: float,
    ci: float,
    entropy: float,
    ag: float,
    config: Optional[ZReferenceConfig] = None,
) -> Tuple[Optional[float], Optional[Dict[str, float]]]:
    """Compute Z-Reference from configured fixed reference mean/std statistics."""
    if config is None or not config.reference_stats:
        return None, None
    values = {"MLI": mli, "CI": ci, "Entropy": entropy, "AG": ag}
    z_parts: Dict[str, float] = {}
    total = 0.0
    for key, val in values.items():
        stats = config.reference_stats.get(key)
        if not stats or stats.get("std", 0.0) <= 0.0:
            return None, None
        z_val = (val - float(stats["mean"])) / float(stats["std"])
        z_parts[key] = float(z_val)
        weight = float(config.weights.get(key, 1.0))
        total += weight * z_val
    return float(total), z_parts


def compute_mse(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Mean Squared Error in [0, 1] float64 RGB space."""
    p = uint8_to_float32(pred_rgb).astype(np.float64)
    g = uint8_to_float32(gt_rgb).astype(np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return float(np.mean((p - g) ** 2))


def compute_mae(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Mean Absolute Error in [0, 1] float64 RGB space."""
    p = uint8_to_float32(pred_rgb).astype(np.float64)
    g = uint8_to_float32(gt_rgb).astype(np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return float(np.mean(np.abs(p - g)))


def compute_psnr(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) on [0, 1] RGB images."""
    mse = compute_mse(pred_rgb, gt_rgb)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    """Structural Similarity Index (SSIM) on [0, 1] RGB images."""
    p = uint8_to_float32(pred_rgb).astype(np.float64)
    g = uint8_to_float32(gt_rgb).astype(np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    min_side = min(p.shape[0], p.shape[1])
    win_size = min(7, min_side if min_side % 2 == 1 else max(1, min_side - 1))
    if win_size < 3:
        # Degenerate tiny patch (<3x3): fall back to luminance correlation proxy
        return 1.0 if np.allclose(p, g) else 0.0
    return float(skimage_ssim(p, g, data_range=1.0, channel_axis=2, win_size=win_size))


def compute_error_map(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> np.ndarray:
    """Per-pixel mean absolute RGB error map in [0, 1], shape (H, W) float32."""
    p = uint8_to_float32(pred_rgb)
    g = uint8_to_float32(gt_rgb)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")
    return np.mean(np.abs(p - g), axis=2).astype(np.float32)


def evaluate_image(
    pred_rgb: np.ndarray,
    gt_rgb: Optional[np.ndarray] = None,
    z_config: Optional[ZReferenceConfig] = None,
) -> MetricReport:
    """Evaluate reference-free metrics and (only if gt_rgb is provided) full-reference metrics."""
    l_u8, l_norm = extract_lab_luminance(pred_rgb)
    mli = compute_mli(l_norm)
    ci = compute_ci(l_norm)
    entropy = compute_entropy_from_u8(l_u8)
    ag = compute_ag(l_norm)
    z_ref, z_parts = compute_z_reference(mli, ci, entropy, ag, z_config)
    z_label = (
        z_config.label
        if z_config is not None
        else "Z-Reference (Not configured)"
    )

    if gt_rgb is None:
        return MetricReport(
            mli=mli,
            ci=ci,
            entropy=entropy,
            ag=ag,
            z_reference=z_ref,
            z_components=z_parts,
            z_label=z_label,
            has_ground_truth=False,
        )

    mse = compute_mse(pred_rgb, gt_rgb)
    mae = compute_mae(pred_rgb, gt_rgb)
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
    ssim = compute_ssim(pred_rgb, gt_rgb)
    err_map = compute_error_map(pred_rgb, gt_rgb)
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
    )
