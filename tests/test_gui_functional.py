"""Phase 06 — Comprehensive GUI Functional & Edge-Case Tests across all 7 Workspaces."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.ui.workspace_math_lab import MATH_DEMOS
from core.image_io import load_image_rgb_float, save_image_rgb
from core.v6_engine import CANONICAL_METHODS

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_gui_edge_case_inputs_and_no_crash(qapp, tmp_path: Path) -> None:
    win = MainWindow(project_root=REPO_ROOT)

    # 1. Odd-dimension PNG & JPG
    rng = np.random.default_rng(11)
    odd_img = rng.integers(10, 90, size=(37, 53, 3), dtype=np.uint8)
    odd_png = tmp_path / "odd.png"
    odd_jpg = tmp_path / "odd.jpg"
    Image.fromarray(odd_img).save(odd_png)
    Image.fromarray(odd_img).save(odd_jpg)

    win.ws_enhancement.load_input_path(odd_png)
    assert win.ws_enhancement._input_rgb is not None
    assert win.ws_enhancement._input_rgb.shape == (37, 53, 3)

    win.ws_enhancement.load_input_path(odd_jpg)
    assert win.ws_enhancement._input_rgb.shape == (37, 53, 3)

    # 2. Grayscale image -> auto-promoted to 3-channel RGB without crash
    gray = rng.integers(0, 255, size=(32, 32), dtype=np.uint8)
    gray_p = tmp_path / "gray.png"
    Image.fromarray(gray, mode="L").save(gray_p)
    win.ws_enhancement.load_input_path(gray_p)
    assert win.ws_enhancement._input_rgb.shape == (32, 32, 3)

    # 3. Corrupted image -> raises cleanly in loader (GUI catches without crashing)
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-png")
    with pytest.raises(Exception):
        load_image_rgb_float(corrupt)

    # 4. Tiny image (<4x4) -> rejected cleanly by V6 engine without silent resize
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        win.v6_engine.run_v4_backbone(tiny, device_preference="cpu")

    # 5. Missing GT -> PSNR/SSIM/MAE/MSE displayed as N/A
    res_no_gt = win.v6_engine.run_method("M05", odd_img, gt_rgb=None, device_preference="cpu")
    assert res_no_gt.metrics.has_ground_truth is False
    assert res_no_gt.metrics.psnr is None
    win.ws_enhancement._on_v6_done(res_no_gt)
    qapp.processEvents()
    assert "N/A" in win.ws_enhancement.lbl_run_meta.text()

    # 6. Mismatched GT size -> warning emitted, GT ignored cleanly
    bad_gt = rng.integers(0, 255, size=(20, 20, 3), dtype=np.uint8)
    res_bad_gt = win.v6_engine.run_method("M01", odd_img, gt_rgb=bad_gt, device_preference="cpu")
    assert res_bad_gt.metrics.has_ground_truth is False
    assert any("Ground Truth" in w for w in res_bad_gt.warnings)

    # 7. Before/After slider, zoom/pan, pixel inspection, export PNG
    win.ws_enhancement._fit_all_views()
    win.ws_enhancement._zoom_1to1_all()
    win.ws_enhancement._on_pixel_hovered(5, 5, 100, 120, 140, 0.5)
    assert "RGB=(100, 120, 140)" in win.ws_enhancement.lbl_pixel.text()
    out_png = tmp_path / "exported.png"
    save_image_rgb(res_no_gt.output_u8, out_png)
    assert out_png.exists() and out_png.stat().st_size > 0

    # 8. All 10 methods in selector + 3 presets
    assert win.ws_enhancement.cmb_v6_method.count() == 10
    assert len(win.ws_compare._method_checks) == 10

    # 9. Compare workspace V4 reuse (1x V4 across 3 presets)
    v4_u8, v4_ms, cmp_res = win.v6_engine.compare_methods(odd_img, ["M05", "M04", "M09"], device_preference="cpu")
    assert all(r.v4_reused for r in cmp_res)
    win.ws_compare.set_shared_input(odd_img, None, label="odd.png")
    win.ws_compare._on_cmp_done({"v4_u8": v4_u8, "v4_ms": v4_ms, "results": cmp_res})
    qapp.processEvents()
    assert win.ws_compare.tbl_cmp.rowCount() == 3

    # 10. All 18 Math Lab demos compute cleanly
    for row in range(len(MATH_DEMOS)):
        win.ws_math_lab.demo_list.setCurrentRow(row)
        qapp.processEvents()
        txt = win.ws_math_lab.output_view.toPlainText()
        assert txt and not txt.startswith("Lỗi")

    # 11. Workspace 2 (Analysis) & Workspace 3 (Architecture) receive real hook shapes & intermediates
    pipe_res = win.pipeline.run(
        image_rgb=odd_img,
        model_id="retinexformer_v4",
        algorithm_id="same_d04",
        device_preference="cpu",
        capture_hooks=True,
    )
    assert len(pipe_res.hook_shapes) >= 10
    assert pipe_res.intermediates.get("illumination_map") is not None
    win._on_pipeline_completed(pipe_res)
    qapp.processEvents()

    win.close()
