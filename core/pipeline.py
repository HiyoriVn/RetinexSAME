"""End-to-end low-light enhancement pipeline: Backbone -> Enhancement -> Scientific Metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from algorithms.registry import AlgorithmRegistry
from core.image_io import uint8_to_float32
from core.inference import InferenceEngine
from core.metrics import MetricReport, ZReferenceConfig, evaluate_image
from models.registry import ModelRegistry


ProgressCallback = Callable[[int, str], None]


@dataclass
class PipelineResult:
    """Complete verifiable result of an end-to-end enhancement run."""

    original_rgb: np.ndarray
    backbone_rgb: np.ndarray
    enhanced_rgb: np.ndarray
    ground_truth_rgb: Optional[np.ndarray]
    model_id: str
    algorithm_id: str
    device_str: str
    backbone_ms: float
    enhancement_ms: float
    total_ms: float
    input_metrics: MetricReport
    backbone_metrics: MetricReport
    enhanced_metrics: MetricReport
    intermediates: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    hook_shapes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    is_live_inference: bool = True
    is_trained_weights: bool = True
    algorithm_params: Dict[str, Any] = field(default_factory=dict)


class EnhancementPipeline:
    """Coordinates backbone inference, post-processing enhancement, and metric evaluation."""

    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        algorithm_registry: Optional[AlgorithmRegistry] = None,
        z_config: Optional[ZReferenceConfig] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.model_registry = model_registry or ModelRegistry(self.project_root)
        if not self.model_registry.list_specs():
            self.model_registry.load_from_config()

        self.algorithm_registry = algorithm_registry or AlgorithmRegistry(self.project_root)
        if not self.algorithm_registry.list_algorithms():
            self.algorithm_registry.load_defaults()

        self.inference_engine = InferenceEngine(self.model_registry)
        if z_config is not None:
            self.z_config = z_config
        else:
            ref_file = self.project_root / "configs" / "metrics_reference.json"
            self.z_config = (
                ZReferenceConfig.from_json(ref_file) if ref_file.exists() else ZReferenceConfig()
            )

    def run(
        self,
        image_rgb: np.ndarray,
        model_id: str,
        algorithm_id: str,
        algorithm_params: Optional[Dict[str, Any]] = None,
        device_preference: str = "auto",
        ground_truth_rgb: Optional[np.ndarray] = None,
        capture_hooks: bool = True,
        override_checkpoint: Optional[str | Path] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> PipelineResult:
        t_start = time.perf_counter()
        orig = uint8_to_float32(image_rgb)
        gt = uint8_to_float32(ground_truth_rgb) if ground_truth_rgb is not None else None
        warnings: List[str] = []

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Tác vụ đã được hủy bởi người dùng.")

        def _progress(pct: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(pct, msg)

        _check_cancel()
        _progress(10, f"Đang chạy backbone ({model_id})...")
        inf_res = self.inference_engine.run(
            image_rgb=orig,
            model_id=model_id,
            device_preference=device_preference,
            capture_hooks=capture_hooks,
            override_checkpoint=override_checkpoint,
        )
        warnings.extend(inf_res.warnings)

        _check_cancel()
        _progress(55, f"Đang chạy thuật toán tăng cường ({algorithm_id})...")
        algo = self.algorithm_registry.get(algorithm_id)
        enh_res = algo.enhance(
            image_rgb=inf_res.output_rgb,
            params=algorithm_params,
            original_input_rgb=orig,
        )
        warnings.extend(enh_res.warnings)

        _check_cancel()
        _progress(80, "Đang tính toán các chỉ số khoa học (MLI, CI, Entropy, AG...)...")
        input_metrics = evaluate_image(orig, gt_rgb=gt, z_config=self.z_config)
        backbone_metrics = evaluate_image(inf_res.output_rgb, gt_rgb=gt, z_config=self.z_config)
        enhanced_metrics = evaluate_image(enh_res.output_rgb, gt_rgb=gt, z_config=self.z_config)

        # Build canonical intermediates dictionary — only genuinely computed maps are populated
        intermediates: Dict[str, Optional[np.ndarray]] = {
            "rgb_r": orig[:, :, 0],
            "rgb_g": orig[:, :, 1],
            "rgb_b": orig[:, :, 2],
            "luminance": enh_res.intermediates.get("luminance"),
            "illumination_map": inf_res.intermediates.get("illumination_map")
            if inf_res.intermediates.get("illumination_map") is not None
            else enh_res.intermediates.get("illumination_map"),
            "gradient_magnitude": enh_res.intermediates.get("gradient_magnitude"),
            "structure_confidence": enh_res.intermediates.get("structure_confidence"),
            "noise_estimate": enh_res.intermediates.get("noise_estimate"),
            "clahe_result": enh_res.intermediates.get("clahe_result"),
            "detail_fine": enh_res.intermediates.get("detail_fine"),
            "detail_medium": enh_res.intermediates.get("detail_medium"),
            "detail_coarse": enh_res.intermediates.get("detail_coarse"),
            "detail_fusion": enh_res.intermediates.get("detail_fusion"),
            "soft_limiting": enh_res.intermediates.get("soft_limiting"),
            "final_output": enh_res.output_rgb,
        }

        total_ms = (time.perf_counter() - t_start) * 1000.0
        _progress(100, "Hoàn tất.")

        return PipelineResult(
            original_rgb=orig,
            backbone_rgb=inf_res.output_rgb,
            enhanced_rgb=enh_res.output_rgb,
            ground_truth_rgb=gt,
            model_id=model_id,
            algorithm_id=algorithm_id,
            device_str=inf_res.device_str,
            backbone_ms=inf_res.elapsed_ms,
            enhancement_ms=enh_res.elapsed_ms,
            total_ms=total_ms,
            input_metrics=input_metrics,
            backbone_metrics=backbone_metrics,
            enhanced_metrics=enhanced_metrics,
            intermediates=intermediates,
            hook_shapes=inf_res.hook_shapes,
            warnings=warnings,
            is_live_inference=True,
            is_trained_weights=inf_res.is_trained_weights,
            algorithm_params=enh_res.params_used,
        )
