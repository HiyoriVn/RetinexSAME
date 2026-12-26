"""Authoritative SAME V2.1 D04 adapter strictly separated from the non-authoritative Reference Prototype.

SCIENTIFIC INTEGRITY SEPARATION:
1. `AuthoritativeSameD04` (algorithm_id = "same_d04"):
   - Binds ONLY to the authoritative research files (`same_enhancement.py` / `same_v21.py`)
     imported from the Kaggle deployment bundle into `algorithms/authoritative/` (or configured path).
   - NEVER silently falls back to the reference prototype. If the authoritative source files are
     missing, it explicitly reports unavailable / raises FileNotFoundError.
2. `SameReferencePrototype` (algorithm_id = "same_reference_prototype"):
   - Standalone educational / engineering prototype with D04-like parameters.
   - Explicitly labelled as NOT the final research implementation (`is_authoritative_verified=False`).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from algorithms.base import EnhancementAlgorithm, EnhancementResult
from core.image_io import float32_to_uint8, uint8_to_float32


SAME_D04_DEFAULT_PARAMS: Dict[str, Any] = {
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


def _soft_luminance_limit(l_channel: np.ndarray, knee: float = 0.85) -> np.ndarray:
    """Smoothly compress highlights above `knee` into [knee, 1.0]."""
    knee = float(np.clip(knee, 0.5, 0.99))
    out = np.maximum(l_channel, 0.0).astype(np.float32)
    mask = out > knee
    if np.any(mask):
        excess = out[mask] - knee
        span = 1.0 - knee
        out[mask] = knee + span * np.tanh(excess / (span + 1e-6))
    return np.clip(out, 0.0, 1.0)


class AuthoritativeSameD04(EnhancementAlgorithm):
    """Authoritative SAME / SAME V2.1 D04 adapter bound strictly to supplied Kaggle research source."""

    algorithm_id = "same_d04"
    display_name = "SAME V2.1 D04 (Authoritative Research — Kaggle Bundle)"
    description = (
        "Thuật toán SAME V2.1 D04 chính thức từ nghiên cứu (same_enhancement.py / same_v21.py). "
        "Yêu cầu nạp gói tài sản Kaggle; không bao giờ tự thay thế bằng Reference Prototype."
    )

    def __init__(
        self,
        authoritative_dir: Optional[str | Path] = None,
        authoritative_source_path: Optional[str | Path] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self._explicit_dir = authoritative_dir is not None
        self.authoritative_dir = (
            Path(authoritative_dir)
            if authoritative_dir
            else (self.project_root / "algorithms" / "authoritative")
        )
        self.authoritative_source_path = (
            Path(authoritative_source_path) if authoritative_source_path else None
        )
        self._callable: Optional[Callable[..., Any]] = None
        self._loaded_file: Optional[Path] = None

    def default_params(self) -> Dict[str, Any]:
        return dict(SAME_D04_DEFAULT_PARAMS)

    def _locate_source_files(self) -> List[Path]:
        candidates: List[Path] = []
        if self.authoritative_source_path:
            p = (
                self.authoritative_source_path
                if self.authoritative_source_path.is_absolute()
                else self.project_root / self.authoritative_source_path
            )
            if p.exists():
                candidates.append(p)
        search_dirs = [self.authoritative_dir]
        if not self._explicit_dir:
            search_dirs.append(self.project_root / "algorithms" / "v6_research")
        for base_dir in search_dirs:
            for name in ("same_v21.py", "same_enhancement.py"):
                p = base_dir / name
                if p.exists() and p not in candidates:
                    candidates.append(p)
        return candidates

    def check_availability(self) -> Tuple[bool, str]:
        files = self._locate_source_files()
        if not files:
            return (
                False,
                f"Chưa nạp mã nguồn SAME chính thức (same_v21.py / same_enhancement.py) vào {self.authoritative_dir}.",
            )
        return True, f"Đã phát hiện mã nguồn SAME chính thức: {', '.join(f.name for f in files)}"

    def _load_authoritative_callable(self) -> Callable[..., Any]:
        if self._callable is not None and self._loaded_file is not None and self._loaded_file.exists():
            return self._callable

        files = self._locate_source_files()
        if not files:
            raise FileNotFoundError(
                "Không tìm thấy mã nguồn SAME D04 chính thức (same_v21.py / same_enhancement.py) trong "
                f"{self.authoritative_dir}. Hãy nhập gói tài sản Kaggle (.zip) hoặc chọn riêng "
                "'SAME Reference Prototype (Non-Authoritative)'."
            )

        # Ensure authoritative_dir is on sys.path so same_v21.py can import same_enhancement.py
        auth_dir_str = str(files[0].parent)
        if auth_dir_str not in sys.path:
            sys.path.insert(0, auth_dir_str)

        entry_names = (
            "same_v21",
            "apply_same_v21",
            "apply_same_d04",
            "apply_same",
            "same_enhance",
            "enhance",
        )
        for path in files:
            spec = importlib.util.spec_from_file_location(f"authoritative_{path.stem}", str(path))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for fn_name in entry_names:
                fn = getattr(mod, fn_name, None)
                if callable(fn):
                    self._callable = fn
                    self._loaded_file = path
                    return fn

        raise AttributeError(
            f"Đã tìm thấy {[f.name for f in files]} nhưng không có hàm đầu vào chuẩn "
            f"({', '.join(entry_names)})."
        )

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}
        fn = self._load_authoritative_callable()

        inp = uint8_to_float32(image_rgb)
        if getattr(fn, "__name__", "") == "same_v21":
            inp_u8 = float32_to_uint8(inp)
            same_v21_kwargs = {
                "clip_limit": float(cfg.get("clip_limit", cfg.get("clahe_clip_limit", 6.0))),
                "alpha": float(cfg.get("alpha", 1.0)),
                "contrast_min_weight": float(cfg.get("contrast_min_weight", 0.3)),
                "gains": list(
                    cfg.get(
                        "gains",
                        [
                            float(cfg.get("gain_fine", 12.0)),
                            float(cfg.get("gain_medium", 6.0)),
                            float(cfg.get("gain_coarse", 0.5)),
                        ],
                    )
                ),
                "noise_strength": float(cfg.get("noise_strength", 1.0)),
                "min_gain": float(cfg.get("min_gain", 0.1)),
                "structure_gamma": float(cfg.get("structure_gamma", 0.8)),
                "detail_mix": float(cfg.get("detail_mix", 0.25)),
                "fusion_mode": str(cfg.get("fusion_mode", "parallel")),
                "gamma": float(cfg.get("gamma", 0.95)),
                "sigmas": list(cfg.get("sigmas", [0.7, 1.5, 3.0])),
                "return_maps": True,
            }
            raw_out = fn(inp_u8, **same_v21_kwargs)
        else:
            try:
                raw_out = fn(inp, **cfg)
            except TypeError:
                raw_out = fn(inp)

        if isinstance(raw_out, EnhancementResult):
            return raw_out

        intermediates: Dict[str, Optional[np.ndarray]] = {}
        if isinstance(raw_out, dict):
            out_arr = uint8_to_float32(np.asarray(raw_out.get("output_rgb", raw_out.get("output"))))
            for k, v in raw_out.items():
                if k not in ("output_rgb", "output") and isinstance(v, np.ndarray):
                    intermediates[k] = v
        elif isinstance(raw_out, tuple):
            out_arr = uint8_to_float32(np.asarray(raw_out[0]))
            if len(raw_out) > 1 and isinstance(raw_out[1], dict):
                raw_maps = raw_out[1]
                intermediates.update(raw_maps)
                # Normalize canonical UI visualization keys
                if "L_input" in raw_maps:
                    intermediates["luminance"] = np.asarray(raw_maps["L_input"], dtype=np.float32)
                if "Structure" in raw_maps:
                    intermediates["structure_confidence"] = np.asarray(raw_maps["Structure"], dtype=np.float32)
                if "L_contrast" in raw_maps:
                    intermediates["clahe_result"] = np.asarray(raw_maps["L_contrast"], dtype=np.float32)
                if "Total_delta" in raw_maps:
                    intermediates["detail_fusion"] = np.asarray(raw_maps["Total_delta"], dtype=np.float32)
                if "L_output" in raw_maps:
                    intermediates["soft_limiting"] = np.asarray(raw_maps["L_output"], dtype=np.float32)
        else:
            out_arr = uint8_to_float32(np.asarray(raw_out))

        intermediates.setdefault("final_output", out_arr)
        return EnhancementResult(
            output_rgb=out_arr,
            algorithm_id=self.algorithm_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            params_used=cfg,
            intermediates=intermediates,
            warnings=[],
            is_authoritative_verified=True,
        )


class SameReferencePrototype(EnhancementAlgorithm):
    """Non-authoritative Reference Prototype kept strictly separated from AuthoritativeSameD04."""

    algorithm_id = "same_reference_prototype"
    display_name = "SAME Reference Prototype (KHÔNG phải bản nghiên cứu chính thức)"
    description = (
        "Bản triển khai tham chiếu tạm thời (Non-Authoritative Prototype) mô phỏng các tham số D04 "
        "khi chưa nạp same_enhancement.py / same_v21.py từ Kaggle."
    )

    def default_params(self) -> Dict[str, Any]:
        return dict(SAME_D04_DEFAULT_PARAMS)

    def enhance(
        self,
        image_rgb: np.ndarray,
        params: Optional[Dict[str, Any]] = None,
        original_input_rgb: Optional[np.ndarray] = None,
    ) -> EnhancementResult:
        t0 = time.perf_counter()
        cfg = {**self.default_params(), **(params or {})}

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

        gx = cv2.Sobel(l_in, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l_in, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)

        l_smooth = cv2.GaussianBlur(l_in, (3, 3), sigmaX=0.8)
        residual = np.abs(l_in - l_smooth)
        noise_est = cv2.GaussianBlur(residual, (7, 7), sigmaX=1.5)
        global_sigma = float(np.median(residual) / 0.6745) + 1e-4

        snr_proxy = grad_mag / (noise_est + global_sigma + 1e-4)
        structure_conf = np.clip(snr_proxy / (snr_proxy + 1.5), 0.0, 1.0).astype(np.float32)

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
        l_clahe_u8 = clahe.apply(lab[:, :, 0])
        l_clahe = l_clahe_u8.astype(np.float32) / 255.0
        lab_clahe = lab.copy()
        lab_clahe[:, :, 0] = l_clahe_u8
        clahe_rgb = uint8_to_float32(cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB))

        detail_base_l = l_clahe if fusion_mode == "sequential" else l_in
        g_fine = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=1.0)
        g_med = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=3.0)
        g_coarse = cv2.GaussianBlur(detail_base_l, (0, 0), sigmaX=9.0)

        detail_fine = detail_base_l - g_fine
        detail_medium = g_fine - g_med
        detail_coarse = g_med - g_coarse

        norm_factor = max(1.0, abs(gain_fine) + abs(gain_medium) + abs(gain_coarse))
        raw_detail = (
            gain_fine * detail_fine
            + gain_medium * detail_medium
            + gain_coarse * detail_coarse
        ) / norm_factor

        gated_detail = structure_conf * raw_detail

        if fusion_mode == "parallel":
            l_detail_branch = np.clip(l_in + gated_detail, 0.0, 1.2)
            l_fused = (1.0 - detail_mix) * l_clahe + detail_mix * l_detail_branch
        else:
            l_fused = l_clahe + detail_mix * gated_detail

        l_gamma = np.power(np.clip(l_fused, 1e-6, 1.5), gamma)
        l_limited = _soft_luminance_limit(l_gamma, knee=knee)

        lab_detail = lab.copy()
        lab_detail[:, :, 0] = float32_to_uint8(np.clip(l_fused, 0.0, 1.0))
        detail_fusion_rgb = uint8_to_float32(cv2.cvtColor(lab_detail, cv2.COLOR_LAB2RGB))

        lab_soft = lab.copy()
        lab_soft[:, :, 0] = float32_to_uint8(l_limited)
        soft_limit_rgb = uint8_to_float32(cv2.cvtColor(lab_soft, cv2.COLOR_LAB2RGB))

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
                "NON-AUTHORITATIVE PROTOTYPE: Đây là SAME Reference Prototype (tách biệt với SAME V2.1 D04 chính thức). "
                "Không sử dụng kết quả này thay cho same_enhancement.py / same_v21.py từ gói nghiên cứu Kaggle."
            ],
            is_authoritative_verified=False,
        )
