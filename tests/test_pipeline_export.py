"""Integration tests for EnhancementPipeline, comparison/grid export, and benchmark CSV import."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from core.image_io import load_image_rgb_float, save_image_rgb
from core.pipeline import EnhancementPipeline
from core.visualization import compute_pareto_front, create_analysis_grid, create_side_by_side_comparison


def test_end_to_end_pipeline_and_exports(tmp_path: Path) -> None:
    pipeline = EnhancementPipeline()
    low_path = pipeline.project_root / "samples" / "low" / "scene_01_low.png"
    gt_path = pipeline.project_root / "samples" / "gt" / "scene_01_gt.png"
    low = load_image_rgb_float(low_path)
    gt = load_image_rgb_float(gt_path)

    res = pipeline.run(
        image_rgb=low,
        model_id="identity_passthrough",
        algorithm_id="same_reference_prototype",
        ground_truth_rgb=gt,
        device_preference="cpu",
    )
    assert res.enhanced_rgb.shape == low.shape
    assert res.enhanced_metrics.has_ground_truth is True
    assert res.enhanced_metrics.psnr is not None
    assert res.enhanced_metrics.ssim is not None
    assert res.enhanced_metrics.mli > res.input_metrics.mli

    out_img = save_image_rgb(res.enhanced_rgb, tmp_path / "out.png")
    assert out_img.exists()

    out_cmp = tmp_path / "cmp.png"
    cmp_arr = create_side_by_side_comparison(
        [("Original", low), ("Enhanced", res.enhanced_rgb), ("GT", gt)],
        output_path=out_cmp,
    )
    assert out_cmp.exists()
    assert cmp_arr.ndim == 3

    out_grid = create_analysis_grid(
        {
            "Luminance": res.intermediates["luminance"],
            "CLAHE": res.intermediates["clahe_result"],
            "Unavailable": None,
        },
        output_path=tmp_path / "grid.png",
        cols=3,
    )
    assert out_grid.exists()


def test_pareto_front_computation() -> None:
    pts = [(1.0, 10.0), (2.0, 12.0), (1.5, 11.0), (3.0, 9.0)]
    front = compute_pareto_front(pts)
    assert front == [1, 3]
