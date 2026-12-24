"""Verified classical low-light enhancement baselines (No-op, CLAHE, Gamma, HistEq, MSR)."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from algorithms.base import EnhancementAlgorithm, EnhancementResult
from core.image_io import float32_to_uint8, uint8_to_float32


class NoOpEnhancement(EnhancementAlgorithm):
    """Pass-through algorithm returning the backbone output unchanged."""

    algorithm_id = "none"
    display_name = "Không hậu xử lý (Backbone Only)"
    description = "Giữ nguyên đầu ra từ backbone, không áp dụng thuật toán hậu xử lý."

    def default_params(self) -> Dict[str, Any]:
        return {}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        out = uint8_to_float32(image_rgb).copy()
        lab = cv2.cvtColor(float32_to_uint8(out), cv2.COLOR_RGB2LAB)
        lum = lab[:, :, 0].astype(np.float32) / 255.0
        return EnhancementResult(
            output_rgb=out,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={},
            intermediates={
                "luminance": lum,
                "final_output": out,
            },
            is_authoritative_verified=True,
        )


class ClaheLabEnhancement(EnhancementAlgorithm):
    """CLAHE applied to the L channel in CIE Lab color space."""

    algorithm_id = "classical_clahe"
    display_name = "CLAHE (Lab Luminance)"
    description = "Contrast Limited Adaptive Histogram Equalization trên kênh độ sáng L (CIE Lab)."

    def default_params(self) -> Dict[str, Any]:
        return {"clip_limit": 3.0, "tile_grid_size": 8}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}
        clip_limit = max(0.1, float(cfg["clip_limit"]))
        tile = max(2, int(cfg["tile_grid_size"]))

        u8 = float32_to_uint8(image_rgb)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        l_in = lab[:, :, 0].astype(np.float32) / 255.0
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
        lab_out = lab.copy()
        lab_out[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = uint8_to_float32(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB))

        return EnhancementResult(
            output_rgb=out,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={"clip_limit": clip_limit, "tile_grid_size": tile},
            intermediates={
                "luminance": l_in,
                "clahe_result": out,
                "final_output": out,
            },
            is_authoritative_verified=True,
        )


class GammaCorrectionEnhancement(EnhancementAlgorithm):
    """Power-law Gamma Correction: I_out = I_in ^ gamma."""

    algorithm_id = "classical_gamma"
    display_name = "Gamma Correction"
    description = "Biến đổi hàm mũ I_out = I_in^gamma (gamma < 1 làm sáng vùng tối)."

    def default_params(self) -> Dict[str, Any]:
        return {"gamma": 0.5}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}
        gamma = max(0.05, float(cfg["gamma"]))

        inp = uint8_to_float32(image_rgb)
        out = np.clip(np.power(np.clip(inp, 1e-6, 1.0), gamma), 0.0, 1.0).astype(np.float32)
        lab = cv2.cvtColor(float32_to_uint8(inp), cv2.COLOR_RGB2LAB)
        lum = lab[:, :, 0].astype(np.float32) / 255.0

        return EnhancementResult(
            output_rgb=out,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={"gamma": gamma},
            intermediates={
                "luminance": lum,
                "final_output": out,
            },
            is_authoritative_verified=True,
        )


class HistogramEqualizationEnhancement(EnhancementAlgorithm):
    """Global Histogram Equalization on CIE Lab L channel."""

    algorithm_id = "classical_hist_eq"
    display_name = "Histogram Equalization (Lab Luminance)"
    description = "Cân bằng lược đồ xám toàn cục trên kênh L (CIE Lab)."

    def default_params(self) -> Dict[str, Any]:
        return {}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        u8 = float32_to_uint8(image_rgb)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        l_in = lab[:, :, 0].astype(np.float32) / 255.0
        lab_out = lab.copy()
        lab_out[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        out = uint8_to_float32(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB))
        return EnhancementResult(
            output_rgb=out,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={},
            intermediates={
                "luminance": l_in,
                "final_output": out,
            },
            is_authoritative_verified=True,
        )


class MultiScaleRetinexEnhancement(EnhancementAlgorithm):
    """Classical Multi-Scale Retinex (MSR) with percentile normalization."""

    algorithm_id = "classical_msr"
    display_name = "Multi-Scale Retinex (MSR)"
    description = "Tách thành phần phản xạ đa tỷ lệ bằng lọc Gaussian: sum_k w_k [log(I) - log(G_k * I)]."

    def default_params(self) -> Dict[str, Any]:
        return {"sigma_fine": 15.0, "sigma_medium": 80.0, "sigma_coarse": 250.0}

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}
        sigmas = [
            max(1.0, float(cfg["sigma_fine"])),
            max(1.0, float(cfg["sigma_medium"])),
            max(1.0, float(cfg["sigma_coarse"])),
        ]

        inp = uint8_to_float32(image_rgb).astype(np.float32)
        log_i = np.log(inp + 1e-3)
        msr = np.zeros_like(inp, dtype=np.float32)
        illu_acc = np.zeros(inp.shape[:2], dtype=np.float32)

        for sigma in sigmas:
            blur = cv2.GaussianBlur(inp, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
            msr += (log_i - np.log(blur + 1e-3)) / len(sigmas)
            illu_acc += np.mean(blur, axis=2) / len(sigmas)

        # Robust 1%-99% contrast stretch per channel
        out = np.empty_like(msr)
        for c in range(3):
            ch = msr[:, :, c]
            lo, hi = np.percentile(ch, [1.0, 99.0])
            if hi - lo < 1e-6:
                out[:, :, c] = np.clip(inp[:, :, c], 0.0, 1.0)
            else:
                out[:, :, c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)

        lab = cv2.cvtColor(float32_to_uint8(inp), cv2.COLOR_RGB2LAB)
        lum = lab[:, :, 0].astype(np.float32) / 255.0

        return EnhancementResult(
            output_rgb=out.astype(np.float32),
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used={
                "sigma_fine": sigmas[0],
                "sigma_medium": sigmas[1],
                "sigma_coarse": sigmas[2],
            },
            intermediates={
                "luminance": lum,
                "illumination_map": illu_acc,
                "final_output": out.astype(np.float32),
            },
            is_authoritative_verified=True,
        )
