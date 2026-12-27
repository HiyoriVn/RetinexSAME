"""Frozen V6 Research Inference Engine — Canonical 10-Method Registry (M01–M10).

Implements the exact frozen Kaggle Final Benchmark V6 inference pipelines:
- Backbone: Retinexformer V4 (V4_best_z.pth, 1,605,701 frozen params, strict weights_only=True)
- Analytical V6: Tone_pilot, SAME_F, SAME_D from `algorithms/v6_research/v6_analytical.py`
- SAME V2.1 D04: Frozen `configs/v6_frozen/D04_config.json` via `same_v21.py`
- Learnable Fusion: V6LearnableFusion (B/500, C/500) & CapacityFusion (D/500 tone_bound=0.04, E/250 tone_bound=0.08),
  each 26,642 frozen params, strict weights_only=True, uint8 RGB quantization before SAME or evaluator.
- Backbone Output Reuse: When comparing multiple methods on the same input image, V4 is executed ONCE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from core.device_manager import DeviceManager
from core.image_io import compute_sha256, float32_to_uint8, uint8_to_float32
from core.metrics import MetricReport, evaluate_image
from models.retinexformer_arch import RetinexFormer


EXPECTED_V4_SHA256 = "fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe"
EXPECTED_V4_PARAMS = 1_605_701
EXPECTED_FUSION_PARAMS = 26_642


@dataclass(frozen=True)
class MethodSpec:
    """Metadata for one of the 10 canonical V6 research methods."""

    id: str
    short_name: str
    display_name: str
    pipeline_desc: str
    category: str  # backbone, same, analytical, fusion
    uses_same_d04: bool
    fusion_ckpt: Optional[str] = None
    fusion_cls: Optional[str] = None  # "V6LearnableFusion" or "CapacityFusion"
    tone_bound: Optional[float] = None
    analytical_name: Optional[str] = None
    preset: Optional[str] = None


CANONICAL_METHODS: Tuple[MethodSpec, ...] = (
    MethodSpec(
        id="M01",
        short_name="V4",
        display_name="M01 — V4 (Retinexformer Backbone)",
        pipeline_desc="Retinexformer V4 (frozen)",
        category="backbone",
        uses_same_d04=False,
    ),
    MethodSpec(
        id="M02",
        short_name="D04",
        display_name="M02 — V4 → SAME D04",
        pipeline_desc="V4 → SAME V2.1 D04 (frozen)",
        category="same",
        uses_same_d04=True,
    ),
    MethodSpec(
        id="M03",
        short_name="Tone_pilot",
        display_name="M03 — Analytical Tone_pilot",
        pipeline_desc='analytical.render("Tone_pilot", low, v4)',
        category="analytical",
        uses_same_d04=False,
        analytical_name="Tone_pilot",
    ),
    MethodSpec(
        id="M04",
        short_name="SAME_F",
        display_name="M04 — SAME F [Balanced Mode]",
        pipeline_desc='analytical.render("SAME_F", low, v4)',
        category="analytical",
        uses_same_d04=True,
        analytical_name="SAME_F",
        preset="balanced",
    ),
    MethodSpec(
        id="M05",
        short_name="SAME_D",
        display_name="M05 — SAME D [Competition Mode]",
        pipeline_desc='analytical.render("SAME_D", low, v4)',
        category="analytical",
        uses_same_d04=True,
        analytical_name="SAME_D",
        preset="competition",
    ),
    MethodSpec(
        id="M06",
        short_name="B/500",
        display_name="M06 — Learnable Fusion B/500",
        pipeline_desc="V6LearnableFusion(B/500)",
        category="fusion",
        uses_same_d04=False,
        fusion_ckpt="models/checkpoints/B_iter_500.pt",
        fusion_cls="V6LearnableFusion",
    ),
    MethodSpec(
        id="M07",
        short_name="C/500+D04",
        display_name="M07 — Learnable Fusion C/500 → D04",
        pipeline_desc="V6LearnableFusion(C/500) → SAME D04",
        category="fusion",
        uses_same_d04=True,
        fusion_ckpt="models/checkpoints/C_iter_500.pt",
        fusion_cls="V6LearnableFusion",
    ),
    MethodSpec(
        id="M08",
        short_name="D/500+D04",
        display_name="M08 — Capacity Fusion D/500 → D04",
        pipeline_desc="CapacityFusion(D/500, tone_bound=0.04) → SAME D04",
        category="fusion",
        uses_same_d04=True,
        fusion_ckpt="models/checkpoints/D_iter_500.pt",
        fusion_cls="CapacityFusion",
        tone_bound=0.04,
    ),
    MethodSpec(
        id="M09",
        short_name="E/250",
        display_name="M09 — Capacity Fusion E/250 [Restoration Mode]",
        pipeline_desc="CapacityFusion(E/250, tone_bound=0.08)",
        category="fusion",
        uses_same_d04=False,
        fusion_ckpt="models/checkpoints/E_iter_250.pt",
        fusion_cls="CapacityFusion",
        tone_bound=0.08,
        preset="restoration",
    ),
    MethodSpec(
        id="M10",
        short_name="E/250+D04",
        display_name="M10 — Capacity Fusion E/250 → D04",
        pipeline_desc="CapacityFusion(E/250, tone_bound=0.08) → SAME D04",
        category="fusion",
        uses_same_d04=True,
        fusion_ckpt="models/checkpoints/E_iter_250.pt",
        fusion_cls="CapacityFusion",
        tone_bound=0.08,
    ),
)

METHOD_BY_ID: Dict[str, MethodSpec] = {m.id: m for m in CANONICAL_METHODS}

PRESETS: Dict[str, Dict[str, str]] = {
    "competition": {
        "method_id": "M05",
        "label": "Competition Mode — M05 SAME D",
        "description": "Validation-selected highest Z-Reference candidate (Z=3.921, PSNR=12.06 dB, SSIM=0.345 on Kaggle test).",
    },
    "balanced": {
        "method_id": "M04",
        "label": "Balanced Mode — M04 SAME F",
        "description": "Relative balance within the Z-oriented group (Z=3.685, PSNR=12.60 dB, SSIM=0.396 on Kaggle test).",
    },
    "restoration": {
        "method_id": "M09",
        "label": "Restoration Mode — M09 Fusion E/250",
        "description": "Highest fidelity restoration candidate (PSNR=18.06 dB, SSIM=0.797, Z=2.049 on Kaggle test).",
    },
}


@dataclass
class V6MethodResult:
    """Result of running a single canonical V6 method."""

    method_id: str
    short_name: str
    display_name: str
    input_u8: np.ndarray
    v4_u8: np.ndarray
    output_u8: np.ndarray
    gt_u8: Optional[np.ndarray]
    metrics: MetricReport
    device_str: str
    v4_ms: float
    method_ms: float
    total_ms: float
    v4_reused: bool = False
    warnings: List[str] = field(default_factory=list)


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    return float32_to_uint8(uint8_to_float32(arr))


def _extract_state_dict_strict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")
    for key in ("params_ema", "params", "state_dict", "model_state_dict", "model", "net_g"):
        if key in ckpt and isinstance(ckpt[key], dict):
            sd = ckpt[key]
            break
    else:
        sd = ckpt
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in sd.items()
        if isinstance(v, torch.Tensor)
    }


def _tensor_to_u8(tensor_nchw: torch.Tensor) -> np.ndarray:
    """Exact frozen quantization: clamp [0,1] -> *255 -> rint -> uint8 HWC."""
    arr = tensor_nchw.detach().float().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return np.rint(arr * 255.0).astype(np.uint8)


class V6InferenceEngine:
    """Frozen V6 inference engine supporting all 10 canonical methods and V4 backbone reuse."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.research_dir = self.project_root / "algorithms" / "v6_research"
        self.frozen_cfg_dir = self.project_root / "configs" / "v6_frozen"

        if str(self.research_dir) not in sys.path:
            sys.path.insert(0, str(self.research_dir))

        self._d04_config: Dict[str, Any] = self._load_d04_config()
        self._v4_model: Optional[RetinexFormer] = None
        self._v4_device: Optional[torch.device] = None
        self._fusion_cache: Dict[Tuple[str, str], torch.nn.Module] = {}

    def _load_d04_config(self) -> Dict[str, Any]:
        p = self.frozen_cfg_dir / "D04_config.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen SAME D04 config: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    @property
    def d04_config(self) -> Dict[str, Any]:
        return dict(self._d04_config)

    def _load_v4(self, device: torch.device) -> RetinexFormer:
        if self._v4_model is not None and self._v4_device == device:
            return self._v4_model

        ckpt_path = self.project_root / "models" / "checkpoints" / "V4_best_z.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Missing frozen V4 checkpoint: {ckpt_path} (expected SHA256 {EXPECTED_V4_SHA256})"
            )

        actual_sha = compute_sha256(ckpt_path)
        if actual_sha.lower() != EXPECTED_V4_SHA256.lower():
            raise ValueError(
                f"V4 checkpoint SHA256 mismatch: expected {EXPECTED_V4_SHA256}, got {actual_sha}"
            )

        model = RetinexFormer(
            in_channels=3,
            out_channels=3,
            n_feat=40,
            stage=1,
            num_blocks=[1, 2, 2],
        )
        n_params = sum(p.numel() for p in model.parameters())
        if n_params != EXPECTED_V4_PARAMS:
            raise RuntimeError(
                f"Unexpected RetinexFormer parameter count: {n_params} != {EXPECTED_V4_PARAMS}"
            )

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = _extract_state_dict_strict(raw)
        model.load_state_dict(sd, strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval().to(device)

        self._v4_model = model
        self._v4_device = device
        return model

    def _load_fusion(self, spec: MethodSpec, device: torch.device) -> torch.nn.Module:
        cache_key = (spec.id, str(device))
        if cache_key in self._fusion_cache:
            return self._fusion_cache[cache_key]

        assert spec.fusion_ckpt is not None
        ckpt_path = self.project_root / spec.fusion_ckpt
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing frozen Fusion checkpoint for {spec.id}: {ckpt_path}")

        if spec.fusion_cls == "V6LearnableFusion":
            from v6_learnable_fusion import V6LearnableFusion
            model: torch.nn.Module = V6LearnableFusion()
        elif spec.fusion_cls == "CapacityFusion":
            from capacity_fusion import CapacityFusion
            model = CapacityFusion(tone_bound=float(spec.tone_bound or 0.04))
        else:
            raise ValueError(f"Unknown fusion_cls: {spec.fusion_cls}")

        n_params = sum(p.numel() for p in model.parameters())
        if n_params != EXPECTED_FUSION_PARAMS:
            raise RuntimeError(
                f"Unexpected Fusion parameter count for {spec.id}: {n_params} != {EXPECTED_FUSION_PARAMS}"
            )

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = _extract_state_dict_strict(raw)
        model.load_state_dict(sd, strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval().to(device)

        self._fusion_cache[cache_key] = model
        return model

    def check_assets_ready(self) -> Tuple[bool, List[str]]:
        missing: List[str] = []
        v4_p = self.project_root / "models" / "checkpoints" / "V4_best_z.pth"
        if not v4_p.exists():
            missing.append(str(v4_p))
        for m in CANONICAL_METHODS:
            if m.fusion_ckpt:
                fp = self.project_root / m.fusion_ckpt
                if not fp.exists():
                    missing.append(str(fp))
        for fname in ("same_v21.py", "same_enhancement.py", "amm_enhancement.py", "v6_analytical.py", "v6_learnable_fusion.py", "capacity_fusion.py", "competition_metrics.py"):
            if not (self.research_dir / fname).exists():
                missing.append(str(self.research_dir / fname))
        return len(missing) == 0, missing

    @torch.inference_mode()
    def run_v4_backbone(
        self,
        low_rgb: np.ndarray,
        device_preference: str = "auto",
    ) -> Tuple[np.ndarray, float, str]:
        """Run frozen Retinexformer V4 on an RGB image. Returns (v4_u8, elapsed_ms, device_str)."""
        low_u8 = _ensure_rgb_u8(low_rgb)
        h, w = low_u8.shape[:2]
        if h < 4 or w < 4:
            raise ValueError(f"Ảnh quá nhỏ ({w}×{h}) — yêu cầu tối thiểu 4×4 pixel (không tự resize).")

        device = DeviceManager.resolve_device(device_preference)
        model = self._load_v4(device)

        inp = torch.from_numpy(low_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        if pad_h or pad_w:
            inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect")

        t0 = time.perf_counter()
        try:
            out = model(inp)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                raise MemoryError(
                    f"Thiếu bộ nhớ {device} khi suy luận V4 trên ảnh {w}×{h}. Hãy thử chạy trên CPU."
                ) from exc
            raise
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out = out[..., :h, :w]
        v4_u8 = _tensor_to_u8(out)
        return v4_u8, elapsed_ms, DeviceManager.describe_device(device)

    @torch.inference_mode()
    def _run_fusion_u8(
        self,
        spec: MethodSpec,
        low_u8: np.ndarray,
        v4_u8: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        model = self._load_fusion(spec, device)
        low_t = torch.from_numpy(low_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        v4_t = torch.from_numpy(v4_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        out_t = model(low_t, v4_t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return _tensor_to_u8(out_t)

    def _run_same_d04(self, img_u8: np.ndarray) -> np.ndarray:
        from same_v21 import same_v21
        out = same_v21(img_u8, **self._d04_config)
        return _ensure_rgb_u8(out)

    def run_method(
        self,
        method_id: str,
        low_rgb: np.ndarray,
        v4_u8: Optional[np.ndarray] = None,
        gt_rgb: Optional[np.ndarray] = None,
        device_preference: str = "auto",
    ) -> V6MethodResult:
        """Execute one canonical V6 method (M01–M10). Reuses `v4_u8` if supplied."""
        if method_id not in METHOD_BY_ID:
            raise KeyError(f"Unknown V6 method_id: {method_id}. Valid: {list(METHOD_BY_ID)}")
        spec = METHOD_BY_ID[method_id]
        low_u8 = _ensure_rgb_u8(low_rgb)
        gt_u8 = _ensure_rgb_u8(gt_rgb) if gt_rgb is not None else None
        warnings: List[str] = []

        if gt_u8 is not None and gt_u8.shape != low_u8.shape:
            warnings.append(
                f"Kích thước Ground Truth {gt_u8.shape[:2]} khác ảnh đầu vào {low_u8.shape[:2]} — bỏ qua GT."
            )
            gt_u8 = None

        device = DeviceManager.resolve_device(device_preference)
        device_str = DeviceManager.describe_device(device)

        v4_reused = v4_u8 is not None
        if v4_u8 is None:
            v4_u8, v4_ms, device_str = self.run_v4_backbone(low_u8, device_preference=device_preference)
        else:
            v4_u8 = _ensure_rgb_u8(v4_u8)
            v4_ms = 0.0

        t0 = time.perf_counter()
        if spec.id == "M01":
            out_u8 = v4_u8.copy()
        elif spec.id == "M02":
            out_u8 = self._run_same_d04(v4_u8)
        elif spec.analytical_name is not None:
            import v6_analytical
            out_u8 = _ensure_rgb_u8(v6_analytical.render(spec.analytical_name, low_u8, v4_u8))
        elif spec.fusion_ckpt is not None:
            fused_u8 = self._run_fusion_u8(spec, low_u8, v4_u8, device)
            out_u8 = self._run_same_d04(fused_u8) if spec.uses_same_d04 else fused_u8
        else:
            raise RuntimeError(f"Unhandled method spec: {spec}")
        method_ms = (time.perf_counter() - t0) * 1000.0

        metrics = evaluate_image(out_u8, gt_rgb=gt_u8)
        return V6MethodResult(
            method_id=spec.id,
            short_name=spec.short_name,
            display_name=spec.display_name,
            input_u8=low_u8,
            v4_u8=v4_u8,
            output_u8=out_u8,
            gt_u8=gt_u8,
            metrics=metrics,
            device_str=device_str,
            v4_ms=v4_ms,
            method_ms=method_ms,
            total_ms=v4_ms + method_ms,
            v4_reused=v4_reused,
            warnings=warnings,
        )

    def compare_methods(
        self,
        low_rgb: np.ndarray,
        method_ids: List[str],
        gt_rgb: Optional[np.ndarray] = None,
        device_preference: str = "auto",
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Tuple[np.ndarray, float, List[V6MethodResult]]:
        """Run multiple canonical methods on one input image, executing V4 backbone ONCE."""
        if not method_ids:
            raise ValueError("method_ids must not be empty")
        low_u8 = _ensure_rgb_u8(low_rgb)
        if progress_cb:
            progress_cb(5, "Đang suy luận Retinexformer V4 (dùng chung cho tất cả phương pháp)...")
        v4_u8, v4_ms, _ = self.run_v4_backbone(low_u8, device_preference=device_preference)

        results: List[V6MethodResult] = []
        total = len(method_ids)
        for idx, mid in enumerate(method_ids):
            if progress_cb:
                pct = 15 + int((idx / total) * 80)
                progress_cb(pct, f"[{idx + 1}/{total}] Đang chạy {mid} ({METHOD_BY_ID[mid].short_name})...")
            res = self.run_method(
                method_id=mid,
                low_rgb=low_u8,
                v4_u8=v4_u8,
                gt_rgb=gt_rgb,
                device_preference=device_preference,
            )
            results.append(res)

        if progress_cb:
            progress_cb(100, f"Hoàn tất so sánh {total} phương pháp (V4 chạy 1 lần: {v4_ms:.1f} ms).")
        return v4_u8, v4_ms, results
