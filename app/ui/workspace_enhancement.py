"""Workspace 1 — Image Enhancement (Tăng cường ảnh)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.controllers.worker import PipelineWorker, V6MethodWorker
from app.widgets.comparison_slider import BeforeAfterSliderWidget
from app.widgets.image_viewer import ImageCanvasWidget
from core.device_manager import DeviceManager
from core.image_io import load_image_rgb_float, save_image_rgb, uint8_to_float32
from core.metrics import evaluate_image
from core.pipeline import EnhancementPipeline, PipelineResult
from core.v6_engine import CANONICAL_METHODS, PRESETS, V6InferenceEngine, V6MethodResult
from core.visualization import create_side_by_side_comparison


class EnhancementWorkspace(QWidget):
    """Primary workspace for loading images, running backbone + SAME, inspecting pixels, and exporting."""

    pipelineCompleted = Signal(object)  # PipelineResult

    def __init__(
        self,
        pipeline: EnhancementPipeline,
        v6_engine: Optional[V6InferenceEngine] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.v6_engine = v6_engine or V6InferenceEngine(project_root=pipeline.project_root)
        self._input_rgb: Optional[np.ndarray] = None
        self._input_path: Optional[Path] = None
        self._gt_rgb: Optional[np.ndarray] = None
        self._gt_path: Optional[Path] = None
        self._override_ckpt: Optional[Path] = None
        self._last_result: Optional[PipelineResult] = None
        self._worker: Optional[PipelineWorker] = None
        self._v6_worker: Optional[V6MethodWorker] = None

        self._build_ui()
        self._populate_controls()

    def _build_ui(self) -> None:
        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # Left control panel (scrollable)
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setMinimumWidth(295)
        ctrl_scroll.setMaximumWidth(350)
        ctrl_container = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_container)
        ctrl_layout.setContentsMargins(4, 4, 6, 4)
        ctrl_layout.setSpacing(8)

        # 1. File I/O Group
        io_group = QGroupBox("1. Dữ liệu ảnh đầu vào")
        io_layout = QVBoxLayout(io_group)
        btn_row = QHBoxLayout()
        self.btn_open = QPushButton("Mở ảnh...")
        self.btn_open.clicked.connect(self._on_open_image)
        self.btn_open_gt = QPushButton("Mở Ground Truth...")
        self.btn_open_gt.clicked.connect(self._on_open_gt)
        btn_row.addWidget(self.btn_open)
        btn_row.addWidget(self.btn_open_gt)
        io_layout.addLayout(btn_row)

        self.btn_clear_gt = QPushButton("Xóa Ground Truth")
        self.btn_clear_gt.clicked.connect(self._on_clear_gt)
        self.btn_clear_gt.setEnabled(False)
        io_layout.addWidget(self.btn_clear_gt)

        self.lbl_input_info = QLabel("Kéo-thả ảnh vào khung xem hoặc nhấn 'Mở ảnh...'")
        self.lbl_input_info.setWordWrap(True)
        self.lbl_input_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        io_layout.addWidget(self.lbl_input_info)
        ctrl_layout.addWidget(io_group)

        # 1B. Frozen V6 Presets & 10-Method Advanced Mode
        v6_group = QGroupBox("Chế độ V6 Final Benchmark (10 phương pháp đóng băng)")
        v6_layout = QVBoxLayout(v6_group)
        preset_row = QHBoxLayout()
        self.btn_preset_comp = QPushButton("Competition\n(M05 SAME D)")
        self.btn_preset_comp.setToolTip(PRESETS["competition"]["description"])
        self.btn_preset_comp.clicked.connect(lambda: self._run_v6_preset("M05"))
        self.btn_preset_bal = QPushButton("Balanced\n(M04 SAME F)")
        self.btn_preset_bal.setToolTip(PRESETS["balanced"]["description"])
        self.btn_preset_bal.clicked.connect(lambda: self._run_v6_preset("M04"))
        self.btn_preset_rest = QPushButton("Restoration\n(M09 E/250)")
        self.btn_preset_rest.setToolTip(PRESETS["restoration"]["description"])
        self.btn_preset_rest.clicked.connect(lambda: self._run_v6_preset("M09"))
        for b in (self.btn_preset_comp, self.btn_preset_bal, self.btn_preset_rest):
            preset_row.addWidget(b)
        v6_layout.addLayout(preset_row)

        self.cmb_v6_method = QComboBox()
        self.cmb_v6_method.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_v6_method.setMinimumContentsLength(18)
        for m in CANONICAL_METHODS:
            self.cmb_v6_method.addItem(m.display_name, userData=m.id)
        self.cmb_v6_method.setCurrentIndex(4)  # M05 default
        v6_layout.addWidget(self.cmb_v6_method)

        self.btn_run_v6 = QPushButton("Chạy phương pháp V6 (Advanced)")
        self.btn_run_v6.setObjectName("PrimaryButton")
        self.btn_run_v6.clicked.connect(self.run_v6_method)
        v6_layout.addWidget(self.btn_run_v6)
        ctrl_layout.addWidget(v6_group)

        # 2. Model & Device Group
        model_group = QGroupBox("2. Mô hình Backbone && Thiết bị")
        model_form = QFormLayout(model_group)
        self.cmb_model = QComboBox()
        self.cmb_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_model.setMinimumContentsLength(18)
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)
        model_form.addRow("Mô hình:", self.cmb_model)

        self.lbl_model_status = QLabel("")
        self.lbl_model_status.setWordWrap(True)
        self.lbl_model_status.setStyleSheet("font-size: 11px; color: #93c5fd;")
        model_form.addRow("Trạng thái:", self.lbl_model_status)

        self.btn_browse_ckpt = QPushButton("Chọn tệp Checkpoint (.pth)...")
        self.btn_browse_ckpt.clicked.connect(self._on_browse_checkpoint)
        model_form.addRow(self.btn_browse_ckpt)

        self.cmb_device = QComboBox()
        self.cmb_device.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_device.setMinimumContentsLength(18)
        model_form.addRow("Thiết bị:", self.cmb_device)
        ctrl_layout.addWidget(model_group)

        # 3. Enhancement Algorithm Group
        algo_group = QGroupBox("3. Thuật toán tăng cường (SAME / Cổ điển)")
        algo_layout = QVBoxLayout(algo_group)
        self.cmb_algo = QComboBox()
        self.cmb_algo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_algo.setMinimumContentsLength(18)
        self.cmb_algo.currentIndexChanged.connect(self._on_algo_changed)
        algo_layout.addWidget(self.cmb_algo)

        # SAME D04 compact parameters
        self.same_params_widget = QWidget()
        same_form = QFormLayout(self.same_params_widget)
        same_form.setContentsMargins(0, 4, 0, 0)
        same_form.setSpacing(4)

        self.spn_clip = QDoubleSpinBox()
        self.spn_clip.setRange(0.5, 20.0)
        self.spn_clip.setSingleStep(0.5)
        self.spn_clip.setValue(6.0)
        same_form.addRow("CLAHE Clip Limit:", self.spn_clip)

        self.spn_g_fine = QDoubleSpinBox()
        self.spn_g_fine.setRange(0.0, 30.0)
        self.spn_g_fine.setSingleStep(0.5)
        self.spn_g_fine.setValue(12.0)
        same_form.addRow("Gain Fine:", self.spn_g_fine)

        self.spn_g_med = QDoubleSpinBox()
        self.spn_g_med.setRange(0.0, 30.0)
        self.spn_g_med.setSingleStep(0.5)
        self.spn_g_med.setValue(6.0)
        same_form.addRow("Gain Medium:", self.spn_g_med)

        self.spn_g_coarse = QDoubleSpinBox()
        self.spn_g_coarse.setRange(0.0, 10.0)
        self.spn_g_coarse.setSingleStep(0.1)
        self.spn_g_coarse.setValue(0.5)
        same_form.addRow("Gain Coarse:", self.spn_g_coarse)

        self.spn_detail_mix = QDoubleSpinBox()
        self.spn_detail_mix.setRange(0.0, 1.0)
        self.spn_detail_mix.setSingleStep(0.05)
        self.spn_detail_mix.setValue(0.25)
        same_form.addRow("Detail Mix:", self.spn_detail_mix)

        self.spn_gamma = QDoubleSpinBox()
        self.spn_gamma.setRange(0.2, 2.5)
        self.spn_gamma.setSingleStep(0.05)
        self.spn_gamma.setValue(0.95)
        same_form.addRow("Gamma:", self.spn_gamma)

        self.cmb_fusion = QComboBox()
        self.cmb_fusion.addItems(["parallel", "sequential"])
        same_form.addRow("Fusion Mode:", self.cmb_fusion)

        self.spn_alpha = QDoubleSpinBox()
        self.spn_alpha.setRange(0.0, 1.0)
        self.spn_alpha.setSingleStep(0.05)
        self.spn_alpha.setValue(1.0)
        same_form.addRow("Alpha Blend:", self.spn_alpha)

        self.btn_reset_d04 = QPushButton("Đặt lại cấu hình SAME D04")
        self.btn_reset_d04.clicked.connect(self._reset_same_d04)
        same_form.addRow(self.btn_reset_d04)
        algo_layout.addWidget(self.same_params_widget)
        ctrl_layout.addWidget(algo_group)

        # 4. Execution Group
        run_group = QGroupBox("4. Thực thi && Xuất kết quả")
        run_layout = QVBoxLayout(run_group)
        exec_row = QHBoxLayout()
        self.btn_run = QPushButton("Chạy tăng cường")
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(self.run_enhancement)
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        exec_row.addWidget(self.btn_run, 2)
        exec_row.addWidget(self.btn_cancel, 1)
        run_layout.addLayout(exec_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        run_layout.addWidget(self.progress_bar)

        self.lbl_run_meta = QLabel("Chưa chạy suy luận.")
        self.lbl_run_meta.setObjectName("MonoMetric")
        self.lbl_run_meta.setWordWrap(True)
        run_layout.addWidget(self.lbl_run_meta)

        export_row = QHBoxLayout()
        self.btn_export_img = QPushButton("Xuất PNG...")
        self.btn_export_img.setEnabled(False)
        self.btn_export_img.clicked.connect(self._on_export_enhanced)
        self.btn_export_cmp = QPushButton("Xuất so sánh...")
        self.btn_export_cmp.setEnabled(False)
        self.btn_export_cmp.clicked.connect(self._on_export_comparison)
        self.btn_export_metrics = QPushButton("Xuất Metric...")
        self.btn_export_metrics.setEnabled(False)
        self.btn_export_metrics.clicked.connect(self._on_export_metrics)
        export_row.addWidget(self.btn_export_img)
        export_row.addWidget(self.btn_export_cmp)
        export_row.addWidget(self.btn_export_metrics)
        run_layout.addLayout(export_row)
        ctrl_layout.addWidget(run_group)

        ctrl_layout.addStretch(1)
        ctrl_scroll.setWidget(ctrl_container)
        splitter.addWidget(ctrl_scroll)

        # Right workspace area
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        # Warning banner
        self.lbl_warning = QLabel("")
        self.lbl_warning.setObjectName("WarningBanner")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setVisible(False)
        right_layout.addWidget(self.lbl_warning)

        # Toolbar for view sync & zoom
        view_bar = QHBoxLayout()
        self.btn_fit = QPushButton("Vừa khung (Fit)")
        self.btn_fit.clicked.connect(self._fit_all_views)
        self.btn_1to1 = QPushButton("Tỷ lệ 1:1")
        self.btn_1to1.clicked.connect(self._zoom_1to1_all)
        self.lbl_pixel = QLabel("Con trỏ: (x=—, y=—) | RGB=(—, —, —) | Lab L=—")
        self.lbl_pixel.setObjectName("MonoMetric")
        view_bar.addWidget(self.btn_fit)
        view_bar.addWidget(self.btn_1to1)
        view_bar.addSpacing(12)
        view_bar.addWidget(self.lbl_pixel, 1)
        right_layout.addLayout(view_bar)

        # Tabs: Multi-panel synchronized view & Before/After slider
        self.view_tabs = QTabWidget()

        # Tab 1: Synchronized Grid
        grid_tab = QWidget()
        grid_layout = QGridLayout(grid_tab)
        grid_layout.setContentsMargins(4, 4, 4, 4)
        grid_layout.setSpacing(6)

        self.canvas_orig = ImageCanvasWidget("Ảnh gốc (Original)")
        self.canvas_backbone = ImageCanvasWidget("Đầu ra Backbone")
        self.canvas_enhanced = ImageCanvasWidget("Ảnh tăng cường cuối (Enhanced)")
        self.canvas_gt = ImageCanvasWidget("Ground Truth (Tùy chọn)")

        self._canvases = [
            self.canvas_orig,
            self.canvas_backbone,
            self.canvas_enhanced,
            self.canvas_gt,
        ]
        for idx, c in enumerate(self._canvases):
            c.viewChanged.connect(lambda s, cx, cy, src=c: self._sync_views(src, s, cx, cy))
            c.pixelHovered.connect(self._on_pixel_hovered)
            c.fileDropped.connect(self.load_input_path)

        grid_layout.addWidget(self.canvas_orig, 0, 0)
        grid_layout.addWidget(self.canvas_backbone, 0, 1)
        grid_layout.addWidget(self.canvas_enhanced, 1, 0)
        grid_layout.addWidget(self.canvas_gt, 1, 1)
        self.view_tabs.addTab(grid_tab, "So sánh đa khung (Zoom/Pan đồng bộ)")

        # Tab 2: Before/After Slider
        self.slider_widget = BeforeAfterSliderWidget()
        self.view_tabs.addTab(self.slider_widget, "Thanh trượt Trước / Sau (Before/After)")

        right_layout.addWidget(self.view_tabs, 1)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _populate_controls(self) -> None:
        self.cmb_model.clear()
        default_idx = 0
        for i, spec in enumerate(self.pipeline.model_registry.list_specs()):
            ok, _ = self.pipeline.model_registry.check_availability(spec.id)
            tag = "[Sẵn sàng]" if ok else "[Thiếu/Chưa triển khai]"
            self.cmb_model.addItem(f"{spec.display_name} {tag}", userData=spec.id)
            if spec.id == self.pipeline.model_registry.default_model_id:
                default_idx = i
        self.cmb_model.setCurrentIndex(default_idx)

        self.cmb_device.clear()
        self.cmb_device.addItem("Tự động (Auto CUDA/CPU)", userData="auto")
        for dev in DeviceManager.list_available_devices():
            self.cmb_device.addItem(dev.label, userData=dev.device_str)

        self.cmb_algo.clear()
        algo_default_idx = 0
        for i, algo in enumerate(self.pipeline.algorithm_registry.list_algorithms()):
            self.cmb_algo.addItem(algo.display_name, userData=algo.algorithm_id)
            if algo.algorithm_id == self.pipeline.algorithm_registry.default_algorithm_id:
                algo_default_idx = i
        self.cmb_algo.setCurrentIndex(algo_default_idx)
        self._on_model_changed()
        self._on_algo_changed()

    def _on_model_changed(self) -> None:
        model_id = self.cmb_model.currentData()
        if not model_id:
            return
        ok, msg = self.pipeline.model_registry.check_availability(model_id)
        if self._override_ckpt and self._override_ckpt.exists():
            self.lbl_model_status.setText(f"Checkpoint tùy chỉnh: {self._override_ckpt.name}")
            self.lbl_model_status.setStyleSheet("font-size: 11px; color: #86efac;")
        elif ok:
            self.lbl_model_status.setText(msg)
            self.lbl_model_status.setStyleSheet("font-size: 11px; color: #86efac;")
        else:
            self.lbl_model_status.setText(msg)
            self.lbl_model_status.setStyleSheet("font-size: 11px; color: #fca5a5;")

    def _on_algo_changed(self) -> None:
        algo_id = self.cmb_algo.currentData()
        self.same_params_widget.setVisible(algo_id in ("same_d04", "same_reference_prototype"))

    def _reset_same_d04(self) -> None:
        self.spn_clip.setValue(6.0)
        self.spn_g_fine.setValue(12.0)
        self.spn_g_med.setValue(6.0)
        self.spn_g_coarse.setValue(0.5)
        self.spn_detail_mix.setValue(0.25)
        self.spn_gamma.setValue(0.95)
        self.cmb_fusion.setCurrentText("parallel")
        self.spn_alpha.setValue(1.0)

    def _collect_algo_params(self) -> Dict[str, Any]:
        if self.cmb_algo.currentData() in ("same_d04", "same_reference_prototype"):
            return {
                "clahe_clip_limit": self.spn_clip.value(),
                "gain_fine": self.spn_g_fine.value(),
                "gain_medium": self.spn_g_med.value(),
                "gain_coarse": self.spn_g_coarse.value(),
                "detail_mix": self.spn_detail_mix.value(),
                "gamma": self.spn_gamma.value(),
                "fusion_mode": self.cmb_fusion.currentText(),
                "alpha": self.spn_alpha.value(),
            }
        return {}

    def load_input_path(self, path: str | Path, gt_path: Optional[str | Path] = None) -> None:
        p = Path(path)
        try:
            self._input_rgb = load_image_rgb_float(p)
            self._input_path = p
            h, w = self._input_rgb.shape[:2]
            self.lbl_input_info.setText(f"Ảnh vào: {p.name} ({w}×{h}, RGB float32)")
            self.canvas_orig.set_image(self._input_rgb, subtitle=p.name)
            self.slider_widget.set_images(self._input_rgb, None)
            if gt_path is not None and Path(gt_path).exists():
                self.load_gt_path(gt_path)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi mở ảnh", f"Không thể mở tệp ảnh:\n{exc}")

    def load_gt_path(self, path: str | Path) -> None:
        p = Path(path)
        try:
            self._gt_rgb = load_image_rgb_float(p)
            self._gt_path = p
            self.canvas_gt.set_image(self._gt_rgb, subtitle=p.name)
            self.btn_clear_gt.setEnabled(True)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi mở Ground Truth", f"Không thể mở ảnh Ground Truth:\n{exc}")

    def _on_open_image(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh thiếu sáng", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if fn:
            self.load_input_path(fn)

    def _on_open_gt(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh Ground Truth", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if fn:
            self.load_gt_path(fn)

    def _on_clear_gt(self) -> None:
        self._gt_rgb = None
        self._gt_path = None
        self.canvas_gt.set_image(None)
        self.btn_clear_gt.setEnabled(False)

    def _on_browse_checkpoint(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Chọn tệp trọng số PyTorch", "", "PyTorch Checkpoints (*.pth *.pt *.ckpt)"
        )
        if fn:
            self._override_ckpt = Path(fn)
            self._on_model_changed()

    def select_model_and_algorithm(self, model_id: str, algorithm_id: str) -> None:
        for i in range(self.cmb_model.count()):
            if self.cmb_model.itemData(i) == model_id:
                self.cmb_model.setCurrentIndex(i)
                break
        for i in range(self.cmb_algo.count()):
            if self.cmb_algo.itemData(i) == algorithm_id:
                self.cmb_algo.setCurrentIndex(i)
                break

    def run_enhancement(self) -> None:
        if self._input_rgb is None:
            QMessageBox.information(self, "Chưa có ảnh", "Vui lòng mở ảnh đầu vào hoặc kích hoạt Chế độ Demo trước.")
            return
        if self._worker is not None and self._worker.isRunning():
            return

        model_id = self.cmb_model.currentData()
        algo_id = self.cmb_algo.currentData()
        device_pref = self.cmb_device.currentData() or "auto"

        if self._gt_rgb is not None and self._gt_rgb.shape != self._input_rgb.shape:
            QMessageBox.warning(
                self,
                "Kích thước Ground Truth không khớp",
                f"Ảnh đầu vào {self._input_rgb.shape[:2]} khác kích thước Ground Truth {self._gt_rgb.shape[:2]}. "
                "Ground Truth sẽ bị bỏ qua trong lượt chạy này.",
            )
            gt_to_use = None
        else:
            gt_to_use = self._gt_rgb

        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(5)
        self.lbl_warning.setVisible(False)

        self._worker = PipelineWorker(
            pipeline=self.pipeline,
            image_rgb=self._input_rgb,
            model_id=model_id,
            algorithm_id=algo_id,
            algorithm_params=self._collect_algo_params(),
            device_preference=device_pref,
            ground_truth_rgb=gt_to_use,
            capture_hooks=True,
            override_checkpoint=self._override_ckpt,
            parent=self,
        )
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_result.connect(self._on_worker_done)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.lbl_run_meta.setText(msg)

    def _on_worker_done(self, result: PipelineResult) -> None:
        self._last_result = result
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_img.setEnabled(True)
        self.btn_export_cmp.setEnabled(True)
        self.btn_export_metrics.setEnabled(True)
        self.progress_bar.setValue(100)

        self.canvas_backbone.set_image(result.backbone_rgb, subtitle=result.model_id)
        self.canvas_enhanced.set_image(result.enhanced_rgb, subtitle=result.algorithm_id)
        self.slider_widget.set_images(
            result.original_rgb,
            result.enhanced_rgb,
            before_label="Ảnh gốc (Input)",
            after_label=f"{result.model_id} + {result.algorithm_id}",
        )

        h, w = result.enhanced_rgb.shape[:2]
        m = result.enhanced_metrics
        meta_lines = [
            f"Kích thước: {w}×{h} | Thiết bị: {result.device_str}",
            f"Thời gian: Backbone {result.backbone_ms:.1f} ms | Hậu xử lý {result.enhancement_ms:.1f} ms | Tổng {result.total_ms:.1f} ms",
            f"Z-Ref={m.z_reference:.4f} | MLI={m.mli:.4f} | CI={m.ci:.4f} | H={m.entropy:.4f} | AG={m.ag:.4f}",
        ]
        if m.has_ground_truth and m.psnr is not None and m.ssim is not None:
            meta_lines.append(f"PSNR={m.psnr:.2f} dB | SSIM={m.ssim:.4f} | MAE={m.mae:.4f} | MSE={m.mse:.4f}")
        else:
            meta_lines.append("PSNR=N/A | SSIM=N/A | MAE=N/A | MSE=N/A (Không có Ground Truth)")
        self.lbl_run_meta.setText("\n".join(meta_lines))

        if result.warnings:
            self.lbl_warning.setText("Cảnh báo khoa học:\n• " + "\n• ".join(result.warnings))
            self.lbl_warning.setVisible(True)
        else:
            self.lbl_warning.setVisible(False)

        self.pipelineCompleted.emit(result)

    def _on_worker_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress_bar.setValue(0)
        self.lbl_warning.setText(f"Không thể chạy suy luận: {err}")
        self.lbl_warning.setVisible(True)
        self.lbl_run_meta.setText("Lỗi thực thi — xem thông báo cảnh báo.")

    def _on_worker_cancelled(self, msg: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress_bar.setValue(0)
        self.lbl_run_meta.setText(msg)

    def _sync_views(self, source: ImageCanvasWidget, zoom: float, cx: float, cy: float) -> None:
        for c in self._canvases:
            if c is not source:
                c.apply_synced_view(zoom, cx, cy)

    def _fit_all_views(self) -> None:
        for c in self._canvases:
            c.fit_to_view()

    def _zoom_1to1_all(self) -> None:
        for c in self._canvases:
            c.reset_zoom_1to1()

    def _on_pixel_hovered(self, x: int, y: int, r: int, g: int, b: int, lum: float) -> None:
        self.lbl_pixel.setText(
            f"Con trỏ: (x={x:4d}, y={y:4d}) | RGB=({r:3d}, {g:3d}, {b:3d}) | Lab L={lum:.4f}"
        )

    def _on_export_enhanced(self) -> None:
        if self._last_result is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh tăng cường", "enhanced.png", "PNG (*.png);;JPEG (*.jpg)")
        if fn:
            save_image_rgb(self._last_result.enhanced_rgb, fn)
            QMessageBox.information(self, "Đã xuất ảnh", f"Đã lưu ảnh kết quả tại:\n{fn}")

    def _on_export_comparison(self) -> None:
        if self._last_result is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh so sánh", "comparison.png", "PNG (*.png)")
        if fn:
            items = [
                ("Original", self._last_result.original_rgb),
                (f"Backbone ({self._last_result.model_id})", self._last_result.backbone_rgb),
                (f"Enhanced ({self._last_result.algorithm_id})", self._last_result.enhanced_rgb),
            ]
            if self._last_result.ground_truth_rgb is not None:
                items.append(("Ground Truth", self._last_result.ground_truth_rgb))
            create_side_by_side_comparison(items, output_path=fn)
            QMessageBox.information(self, "Đã xuất ảnh so sánh", f"Đã lưu ảnh so sánh tại:\n{fn}")

    def _run_v6_preset(self, method_id: str) -> None:
        for i in range(self.cmb_v6_method.count()):
            if self.cmb_v6_method.itemData(i) == method_id:
                self.cmb_v6_method.setCurrentIndex(i)
                break
        self.run_v6_method()

    def run_v6_method(self) -> None:
        if self._input_rgb is None:
            QMessageBox.information(self, "Chưa có ảnh", "Vui lòng mở ảnh đầu vào hoặc kích hoạt Chế độ Demo trước.")
            return
        if self._v6_worker is not None and self._v6_worker.isRunning():
            return

        method_id = self.cmb_v6_method.currentData() or "M05"
        device_pref = self.cmb_device.currentData() or "auto"
        gt_to_use = self._gt_rgb if (self._gt_rgb is not None and self._gt_rgb.shape == self._input_rgb.shape) else None

        self.btn_run.setEnabled(False)
        self.btn_run_v6.setEnabled(False)
        self.progress_bar.setValue(10)
        self.lbl_warning.setVisible(False)

        self._v6_worker = V6MethodWorker(
            engine=self.v6_engine,
            method_id=method_id,
            image_rgb=self._input_rgb,
            gt_rgb=gt_to_use,
            device_preference=device_pref,
            parent=self,
        )
        self._v6_worker.progress.connect(self._on_worker_progress)
        self._v6_worker.finished_v6.connect(self._on_v6_done)
        self._v6_worker.failed.connect(self._on_v6_failed)
        self._v6_worker.start()

    def _on_v6_done(self, v6_res: V6MethodResult) -> None:
        self.btn_run_v6.setEnabled(True)
        orig_f = uint8_to_float32(v6_res.input_u8)
        v4_f = uint8_to_float32(v6_res.v4_u8)
        out_f = uint8_to_float32(v6_res.output_u8)
        gt_f = uint8_to_float32(v6_res.gt_u8) if v6_res.gt_u8 is not None else None

        wrapped = PipelineResult(
            original_rgb=orig_f,
            backbone_rgb=v4_f,
            enhanced_rgb=out_f,
            ground_truth_rgb=gt_f,
            model_id="retinexformer_v4 (frozen)",
            algorithm_id=f"{v6_res.method_id} ({v6_res.short_name})",
            device_str=v6_res.device_str,
            backbone_ms=v6_res.v4_ms,
            enhancement_ms=v6_res.method_ms,
            total_ms=v6_res.total_ms,
            input_metrics=evaluate_image(v6_res.input_u8, gt_rgb=v6_res.gt_u8),
            backbone_metrics=evaluate_image(v6_res.v4_u8, gt_rgb=v6_res.gt_u8),
            enhanced_metrics=v6_res.metrics,
            intermediates={"rgb_r": orig_f[:, :, 0], "rgb_g": orig_f[:, :, 1], "rgb_b": orig_f[:, :, 2], "final_output": out_f},
            hook_shapes={},
            warnings=v6_res.warnings,
            is_live_inference=True,
            is_trained_weights=True,
            algorithm_params={"v6_method_id": v6_res.method_id},
        )
        self._on_worker_done(wrapped)

    def _on_v6_failed(self, err: str) -> None:
        self.btn_run_v6.setEnabled(True)
        self._on_worker_failed(err)

    def _on_export_metrics(self) -> None:
        if self._last_result is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Xuất Metric ảnh hiện tại", "metrics.json", "JSON (*.json);;CSV (*.csv)")
        if not fn:
            return
        p = Path(fn)
        row = self._last_result.enhanced_metrics.to_dict()
        row.update(
            {
                "model_id": self._last_result.model_id,
                "algorithm_id": self._last_result.algorithm_id,
                "device": self._last_result.device_str,
                "backbone_ms": self._last_result.backbone_ms,
                "enhancement_ms": self._last_result.enhancement_ms,
                "total_ms": self._last_result.total_ms,
            }
        )
        if p.suffix.lower() == ".csv":
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                w.writeheader()
                w.writerow(row)
        else:
            p.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        QMessageBox.information(self, "Đã xuất Metric", f"Đã lưu metric tại:\n{p}")
