"""Numerical regression verification against Kaggle-exported reference outputs and competition_metrics.py."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core.image_io import load_image_rgb_float
from core.metrics import compute_mae, compute_psnr, compute_ssim, evaluate_image


@dataclass
class ImageRegressionItem:
    filename: str
    mae: float
    max_abs_error: float
    psnr_db: float
    ssim: float
    passed: bool


@dataclass
class EvaluatorParityItem:
    filename: str
    local_metrics: Dict[str, float]
    authoritative_metrics: Dict[str, float]
    max_abs_diff: float
    passed: bool


@dataclass
class RegressionSummary:
    status: str  # "PASSED", "FAILED", "SKIPPED_AWAITING_BUNDLE"
    image_results: List[ImageRegressionItem] = field(default_factory=list)
    evaluator_parity: List[EvaluatorParityItem] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def compare_image_arrays(
    actual_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    filename: str = "image",
    mae_tol: float = 1e-2,
    psnr_min_db: float = 40.0,
) -> ImageRegressionItem:
    """Compare live pipeline output against a Kaggle reference inference output."""
    if actual_rgb.shape != reference_rgb.shape:
        raise ValueError(
            f"Shape mismatch for {filename}: actual {actual_rgb.shape} vs reference {reference_rgb.shape}"
        )
    mae = compute_mae(actual_rgb, reference_rgb)
    max_abs = float(np.max(np.abs(actual_rgb.astype(np.float64) - reference_rgb.astype(np.float64))))
    psnr = compute_psnr(actual_rgb, reference_rgb)
    ssim = compute_ssim(actual_rgb, reference_rgb)
    passed = (mae <= mae_tol) and (psnr >= psnr_min_db)
    return ImageRegressionItem(
        filename=filename,
        mae=mae,
        max_abs_error=max_abs,
        psnr_db=psnr,
        ssim=ssim,
        passed=passed,
    )


def verify_evaluator_parity(
    competition_metrics_path: Path,
    image_paths: List[Path],
    atol: float = 1e-4,
) -> List[EvaluatorParityItem]:
    """Compare local core/metrics.py against imported authoritative competition_metrics.py."""
    spec = importlib.util.spec_from_file_location("authoritative_competition_metrics", str(competition_metrics_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {competition_metrics_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    eval_fn = None
    for candidate in ("evaluate_image", "compute_metrics", "compute_no_ref_metrics"):
        fn = getattr(mod, candidate, None)
        if callable(fn):
            eval_fn = fn
            break
    if eval_fn is None:
        raise AttributeError(
            f"{competition_metrics_path.name} must expose evaluate_image, compute_metrics, or compute_no_ref_metrics."
        )

    results: List[EvaluatorParityItem] = []
    for img_path in image_paths:
        img = load_image_rgb_float(img_path)
        local_rep = evaluate_image(img, gt_rgb=None)
        local_map = {
            "MLI": local_rep.mli,
            "CI": local_rep.ci,
            "Entropy": local_rep.entropy,
            "AG": local_rep.ag,
        }
        raw_auth = eval_fn(img)
        if not isinstance(raw_auth, dict):
            raise TypeError(f"Authoritative evaluator must return dict, got {type(raw_auth)}")
        auth_map: Dict[str, float] = {}
        diffs: List[float] = []
        for key in ("MLI", "CI", "Entropy", "AG"):
            val = raw_auth.get(key, raw_auth.get(key.lower()))
            if val is not None:
                auth_map[key] = float(val)
                diffs.append(abs(local_map[key] - float(val)))
        max_diff = max(diffs) if diffs else float("inf")
        results.append(
            EvaluatorParityItem(
                filename=img_path.name,
                local_metrics=local_map,
                authoritative_metrics=auth_map,
                max_abs_diff=max_diff,
                passed=(len(diffs) == 4 and max_diff <= atol),
            )
        )
    return results


def run_bundle_regression(
    project_root: Optional[Path] = None,
    mae_tol: float = 1e-2,
    psnr_min_db: float = 40.0,
    metric_atol: float = 1e-4,
) -> RegressionSummary:
    """Execute numerical regression against imported Kaggle reference outputs and competition_metrics.py."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    bundle_root = root / "research" / "imported_bundle"
    ref_dir = bundle_root / "reference_outputs"
    demo_dir = root / "samples" / "imported_demo"
    comp_metrics = bundle_root / "code" / "competition_metrics.py"

    if not bundle_root.exists():
        return RegressionSummary(
            status="SKIPPED_AWAITING_BUNDLE",
            notes=["No imported Kaggle bundle found under research/imported_bundle/."],
        )

    summary = RegressionSummary(status="PASSED")

    # 1. Evaluator parity if competition_metrics.py is present
    demo_images = sorted(
        p for p in demo_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if demo_dir.exists() else []
    fallback_samples = sorted((root / "samples" / "low").glob("*.png")) if (root / "samples" / "low").exists() else []
    eval_targets = demo_images[:5] if demo_images else fallback_samples[:3]

    if comp_metrics.exists() and eval_targets:
        try:
            parity = verify_evaluator_parity(comp_metrics, eval_targets, atol=metric_atol)
            summary.evaluator_parity.extend(parity)
            if not all(item.passed for item in parity):
                summary.status = "FAILED"
        except Exception as exc:
            summary.notes.append(f"Evaluator parity check error: {exc}")
            summary.status = "FAILED"
    else:
        summary.notes.append("competition_metrics.py not present — evaluator parity not verified.")

    # 2. Inference output regression if reference_outputs + V4_best_z.pth + authoritative SAME exist
    ref_images = sorted(
        p for p in ref_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if ref_dir.exists() else []

    if ref_images:
        from core.pipeline import EnhancementPipeline

        pipeline = EnhancementPipeline(project_root=root)
        v4_ok, _ = pipeline.model_registry.check_availability("retinexformer_v4")
        same_ok, _ = pipeline.algorithm_registry.check_availability("same_d04")
        if not (v4_ok and same_ok):
            summary.notes.append(
                "Reference outputs present, but V4_best_z.pth or authoritative SAME D04 is missing; "
                "trained-model inference regression cannot be verified."
            )
            if summary.status == "PASSED":
                summary.status = "SKIPPED_AWAITING_BUNDLE"
            return summary

        for ref_path in ref_images:
            # Find matching low-light input by filename in imported_demo
            matches = [p for p in demo_images if p.name == ref_path.name]
            if not matches:
                summary.notes.append(f"No matching input image found for reference output {ref_path.name}")
                continue
            low_img = load_image_rgb_float(matches[0])
            ref_img = load_image_rgb_float(ref_path)
            res = pipeline.run(
                image_rgb=low_img,
                model_id="retinexformer_v4",
                algorithm_id="same_d04",
                device_preference="auto",
                capture_hooks=False,
            )
            item = compare_image_arrays(
                res.enhanced_rgb,
                ref_img,
                filename=ref_path.name,
                mae_tol=mae_tol,
                psnr_min_db=psnr_min_db,
            )
            summary.image_results.append(item)
            if not item.passed:
                summary.status = "FAILED"
    else:
        summary.notes.append("No reference_outputs/ images present in imported bundle.")

    return summary
