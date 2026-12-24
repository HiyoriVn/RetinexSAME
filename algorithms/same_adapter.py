"""SAME / SAME V2.1 D04 adapter with external authoritative module hook and reference prototype.

SCIENTIFIC INTEGRITY NOTE:
- When an authoritative external SAME Python module is supplied via `authoritative_source_path`,
  this adapter dynamically loads and delegates execution to it.
- When no external authoritative module is present in the workspace, this adapter executes a
  transparent, clearly labelled Reference Prototype implementing the documented D04 parameters:
    - CLAHE clip limit: 6.0
    - Multiscale gains: (12.0, 6.0, 0.5)
    - Detail mix: 0.25
    - Gamma: 0.95
    - Fusion mode: 'parallel' (or 'sequential')
    - Alpha: 1.0
  Every intermediate map returned is genuinely computed by the executed pipeline.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from algorithms.base import EnhancementAlgorithm, EnhancementResult
from core.image_io import float32_to_uint8, uint8_to_float32


def _soft_luminance_limit(l_channel: np.ndarray, knee: float = 0.85) -> np.ndarray:
    """Smoothly compress highlights above `knee` into [knee, 1.0] to prevent clipping artifacts."""
    knee = float(np.clip(knee, 0.5, 0.99))
    out = np.maximum(l_channel, 0.0).astype(np.float32)
    mask = out > knee
    if np.any(mask):
        excess = out[mask] - knee
        span = 1.0 - knee
        out[mask] = knee + span * np.tanh(excess / (span + 1e-6))
    return np.clip(out, 0.0, 1.0)


class SameAdapter(EnhancementAlgorithm):
    """Structure-Aware Multiscale Enhancement (SAME / SAME V2.1 D04) adapter."""

    algorithm_id = "same_d04"
    display_name = "SAME V2.1 D04 (Parallel Fusion — Reference Prototype)"
    description = (
        "Structure-Aware Multiscale Enhancement với nhánh CLAHE + tách chi tiết đa tỷ lệ "
        "có trọng số độ tin cậy cấu trúc, trộn song song/tuần tự và giới hạn sáng mềm."
    )

    def __init__(self, authoritative_source_path: Optional[str | Path] = None) -> None:
        self.authoritative_source_path = (
            Path(authoritative_source_path) if authoritative_source_path else None
        )
        self._external_fn = None
        if self.authoritative_source_path and self.authoritative_source_path.exists():
            self._load_external_module(self.authoritative_source_path)

    def _load_external_module(self, path: Path) -> None:
        spec = importlib.util.spec_from_file_location("authoritative_same", str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load authoritative SAME module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for fn_name in ("apply_same", "same_enhance", "enhance"):
            if hasattr(module, fn_name):
                self._external_fn = getattr(module, fn_name)
                return
        raise AttributeError(
            f"Authoritative SAME module {path} must expose one of: apply_same, same_enhance, enhance"
        )

    def default_params(self) -> Dict[str, Any]:
        return {
            "clahe_clip_limit": 6.0,
            "clahe_tile_grid_size": 8,
            "gain_fine": 12.0,
            "gain_medium": 6.0,
            "gain_coarse": 0.5,
            "detail_mix": 0.25,
            "gamma": 0.95,
            "fusion_mode": "parallel",
            "alpha": 1.0,
            "soft_limit_knee": 0.85,
        }

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}

        if self._external_fn is not None:
            ext_out = self._external_fn(uint8_to_float32(image_rgb), **cfg)
            if isinstance(ext_out, EnhancementResult):
                return ext_out
            out_arr = uint8_to_float32(np.asarray(ext_out))
            return EnhancementResult(
                output_rgb=out_arr,
                algorithm_id=self.algorithm_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                params_used=cfg,
                intermediates={"final_output": out_arr},
                is_authoritative_verified=True,
            )

        # Reference Prototype SAME V2.1 D04
        clip_limit = max(0.1, float(cfg["clahe_clip_limit"]))
        tile = max(2, int(cfg["clahe_tile_grid_size"]))
        gain_fine = float(cfg["gain_fine"])
        gain_medium = float(cfg["gain_medium"])
        gain_coarse = float(cfg["gain_coarse"])
        detail_mix = float(np.clip(cfg["detail_mix"], 0.0, 2.0))
        gamma = max(0.1, float(cfg["gamma"]))
        fusion_mode = str(cfg["fusion_mode"]).strip().lower()
        if fusion_mode not in ("parallel", "sequential"):
            fusion_mode = "parallel"
        alpha = float(np.clip(cfg["alpha"], 0.0, 1.0))
        knee = float(cfg["soft_limit_knee"])

        inp_f = uint8_to_float32(image_rgb)
        inp_u8 = float32_to_uint8(inp_f)
        lab = cv2.cvtColor(inp_u8, cv2.COLOR_RGB2LAB)
        l_in = lab[:, :, 0].astype(np.float32) / 255.0

        # 1. Structure & noise estimation on luminance L
        gx = cv2.Sobel(l_in, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l_in, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)

        # High-frequency residual for local noise estimation
        l_smooth = cv2.GaussianBlur(l_in, (3, 3), sigmaX=0.8)
        residual = np.abs(l_in - l_smooth)
        noise_est = cv2.GaussianBlur(residual, (7, 7), sigmaX=1.5)
        global_sigma = float(np.median(residual) / 0.6745) + 1e-4

        # Structure confidence in [0, 1]: suppresses amplification in flat noisy regions
        snr_proxy = grad_mag / (noise_est + global_sigma + 1e-4)
        structure_conf = np.clip(snr_proxy / (snr_proxy + 1.5), 0.0, 1.0).astype(np.float32)

        # 2. CLAHE branch on Lab L
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
        l_clahe_u8 = clahe.apply(lab[:, :, 0])
        l_clahe = l_clahe_u8.astype(np.float32) / 255.0
        lab_clahe = lab.copy()
        lab_clahe[:, :, 0] = l_clahe_u8
        clahe_rgb = uint8_to_float32(cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB))

        # 3. Multiscale Gaussian detail decomposition
        detail_base_l = l_clahe if fusion_mode == "sequential" else l_in
        g_fine = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=1.0)
        g_med = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=3.0)
        g_coarse = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=9.0)

        detail_fine = detail_base_l - g_fine
        detail_medium = g_fine - g_med
        detail_coarse = g_med - g_coarse

        # Normalize multiscale gain combination to prevent runaway saturation
        norm_factor = max(1.0, abs(gain_fine) + abs(gain_medium) + abs(gain_coarse))
        raw_detail = (
            gain_fine * detail_fine
            + gain_medium * detail_medium
            + gain_coarse * detail_coarse
        ) / norm_factor

        # Structure-aware gated detail boost
        gated_detail = structure_conf * raw_detail

        # 4. Fusion (parallel vs sequential)
        if fusion_mode == "parallel":
            l_detail_branch = np.clip(l_in + gated_detail, 0.0, 1.2)
            l_fused = (1.0 - detail_mix) * l_clahe + detail_mix * l_detail_branch
        else:
            l_fused = l_clahe + detail_mix * gated_detail

        # 5. Gamma & soft luminance limiting
        l_gamma = np.power(np.clip(l_fused, 1e-6, 1.5), gamma)
        l_limited = _soft_luminance_limit(l_gamma, knee=knee)

        # Reconstruct RGB via Lab to preserve chrominance stability
        lab_detail = lab.copy()
        lab_detail[:, :, 0] = float32_to_uint8(np.clip(l_fused, 0.0, 1.0))
        detail_fusion_rgb = uint8_to_float32(cv2.cvtColor(lab_detail, cv2.COLOR_LAB2RGB))

        lab_soft = lab.copy()
        lab_soft[:, :, 0] = float32_to_uint8(l_limited)
        soft_limit_rgb = uint8_to_float32(cv2.cvtColor(lab_soft, cv2.COLOR_LAB2RGB))

        # 6. Alpha blend with input
        final_rgb = np.clip((1.0 - alpha) * inp_f + alpha * soft_limit_rgb, 0.0, 1.0).astype(np.float32)

        return EnhancementResult(
            output_rgb=final_rgb,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={
                "clahe_clip_limit": clip_limit,
                "clahe_tile_grid_size": tile,
                "gain_fine": gain_fine,
                "gain_medium": gain_medium,
                "gain_coarse": gain_coarse,
                "detail_mix": detail_mix,
                "gamma": gamma,
                "fusion_mode": fusion_mode,
                "alpha": alpha,
                "soft_limit_knee": knee,
            },
            intermediates={
                "luminance": l_in,
                "gradient_magnitude": grad_mag,
                "structure_confidence": structure_conf,
                "noise_estimate": noise_est,
                "clahe_result": clahe_rgb,
                "detail_fine": detail_fine,
                "detail_medium": detail_medium,
                "detail_coarse": detail_coarse,
                "detail_fusion": detail_fusion_rgb,
                "soft_limiting": soft_limit_rgb,
                "final_output": final_rgb,
            },
            warnings=[
                "Đang chạy SAME D04 ở chế độ Reference Prototype (chưa nạp tệp mã nguồn SAME gốc của nghiên cứu). "
                "Cấu hình tham số khớp D04 (clip=6, gains=(12,6,0.5), detail_mix=0.25, gamma=0.95, parallel, alpha=1.0)."
            ],
            is_authoritative_verified=False,
        )
