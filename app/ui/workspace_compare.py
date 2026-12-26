"""Workspace 7 — V6 Compare Methods (with V4 Reuse) & Batch Processing."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.controllers.worker import V6BatchWorker, V6CompareWorker
from app.widgets.image_viewer import ImageCanvasWidget
from core.device_manager import DeviceManager
from core.image_io import load_image_rgb_float
from core.v6_engine import CANONICAL_METHODS, METHOD_BY_ID, V6InferenceEngine, V6MethodResult
from core.visualization import create_side_by_side_comparison


def _fmt_val(v: Optional[float], digits: int = 4) -> str:
    if v is None:
        return "N/A"
    if math.isinf(v):
        return "inf"
    return f"{v:.{digits}f}"


class CompareBatchWorkspace(QWidget):
    """Compare multiple frozen V6 methods (reusing V4 once) and run real batch processing."""

    def __init__(self, v6_engine: V6InferenceEngine, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.v6_engine = v6_engine
        self._cmp_low: Optional[np.ndarray] = None
        self._cmp_gt: Optional[np.ndarray] = None
        self._cmp_results: List[V6MethodResult] = []
        self._cmp_worker: Optional[V6CompareWorker] = None

        self._batch_files: List[Path] = []
        self._batch_gt_dir: Optional[Path] = None
        self._batch_out_dir: Optional[Path] = None
        self._batch_payload: Optional[Dict[str, Any]] = None
        self._batch_worker: Optional[V6BatchWorker] = None

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self._build_compare_tab()
        self._build_batch_tab()

    # ------------------------------------------------------------------
    # Tab 1: Compare Methods (V4 backbone executed ONCE and reused)
    # ------------------------------------------------------------------
    def _build_compare_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)

        top = QHBoxLayout()
        self.btn_cmp_open = QPushButton("Mở ảnh tối...")
        self.btn_cmp_open.clicked.connect(self._on_cmp_open)
        self.btn_cmp_gt = QPushButton("Mở Ground Truth (tùy chọn)...")
        self.btn_cmp_gt.clicked.connect(self._on_cmp_gt)
        self.btn_cmp_clear_gt = QPushButton("Xóa GT")
        self.btn_cmp_clear_gt.clicked.connect(self._on_cmp_clear_gt)
        self.cmb_cmp_device = QComboBox()
        self.cmb_cmp_device.addItem("Auto CUDA/CPU", userData="auto")
        for dev in DeviceManager.list_available_devices():
            self.cmb_cmp_device.addItem(dev.label, userData=dev.device_str)
        self.btn_cmp_run = QPushButton("Chạy so sánh (Tái sử dụng V4)")
        self.btn_cmp_run.setObjectName("PrimaryButton")
        self.btn_cmp_run.clicked.connect(self._on_cmp_run)
        self.btn_cmp_export_csv = QPushButton("Xuất CSV/JSON...")
        self.btn_cmp_export_csv.setEnabled(False)
        self.btn_cmp_export_csv.clicked.connect(self._on_cmp_export_metrics)
        self.btn_cmp_export_png = QPushButton("Xuất ảnh so sánh...")
        self.btn_cmp_export_png.setEnabled(False)
        self.btn_cmp_export_png.clicked.connect(self._on_cmp_export_png)

        for w in (
            self.btn_cmp_open,
            self.btn_cmp_gt,
            self.btn_cmp_clear_gt,
            self.cmb_cmp_device,
            self.btn_cmp_run,
            self.btn_cmp_export_csv,
            self.btn_cmp_export_png,
        ):
            top.addWidget(w)
        v.addLayout(top)

        self.lbl_cmp_info = QLabel("Chưa chọn ảnh đầu vào. Mở ảnh hoặc chạy ở Workspace 1 để kế thừa ảnh hiện tại.")
        self.lbl_cmp_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        v.addWidget(self.lbl_cmp_info)

        # Method checkboxes
        meth_box = QGroupBox("Chọn các phương pháp V6 cần so sánh (V4 chỉ chạy 1 lần)")
        meth_layout = QVBoxLayout(meth_box)
        quick_row = QHBoxLayout()
        b_presets = QPushButton("3 Presets (M05, M04, M09)")
        b_presets.clicked.connect(lambda: self._select_methods(["M05", "M04", "M09"]))
        b_all = QPushButton("Tất cả 10 phương pháp")
        b_all.clicked.connect(lambda: self._select_methods([m.id for m in CANONICAL_METHODS]))
        b_z = QPushButton("Nhóm thiên Z (M05, M04, M02, M07, M08, M10)")
        b_z.clicked.connect(lambda: self._select_methods(["M05", "M04", "M02", "M07", "M08", "M10"]))
        b_rest = QPushButton("Nhóm Restoration (M01, M03, M06, M09)")
        b_rest.clicked.connect(lambda: self._select_methods(["M01", "M03", "M06", "M09"]))
        for b in (b_presets, b_all, b_z, b_rest):
            quick_row.addWidget(b)
        quick_row.addStretch(1)
        meth_layout.addLayout(quick_row)

        grid_chk = QGridLayout()
        self._method_checks: Dict[str, QCheckBox] = {}
        for idx, spec in enumerate(CANONICAL_METHODS):
            chk = QCheckBox(f"{spec.id}: {spec.short_name}")
            chk.setChecked(spec.id in ("M01", "M04", "M05", "M09"))
            chk.setToolTip(spec.pipeline_desc)
            self._method_checks[spec.id] = chk
            grid_chk.addWidget(chk, idx // 5, idx % 5)
        meth_layout.addLayout(grid_chk)
        v.addWidget(meth_box)

        self.cmp_progress = QProgressBar()
        self.cmp_progress.setVisible(False)
        v.addWidget(self.cmp_progress)

        # Results splitter: top (table + chart), bottom (equal-size synced visual inspection)
        splitter = QSplitter(Qt.Orientation.Vertical)
        v.addWidget(splitter, 1)

        upper = QSplitter(Qt.Orientation.Horizontal)
        self.tbl_cmp = QTableWidget(0, 11)
        self.tbl_cmp.setHorizontalHeaderLabels(
            ["ID", "Phương pháp", "Z-Ref", "MLI", "CI", "Entropy", "AG", "PSNR", "SSIM", "MAE", "Thời gian (ms)"]
        )
        self.tbl_cmp.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_cmp.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        upper.addWidget(self.tbl_cmp)

        self.cmp_fig = Figure(figsize=(5.5, 3.0), dpi=100)
        self.cmp_fig.patch.set_facecolor("#16191f")
        self.cmp_chart = FigureCanvas(self.cmp_fig)
        upper.addWidget(self.cmp_chart)
        upper.setStretchFactor(0, 3)
        upper.setStretchFactor(1, 2)
        splitter.addWidget(upper)

        # Bottom visual comparison panel (3 synced equal-size canvases + selectors)
        vis_box = QGroupBox("So sánh trực quan cùng kích thước (Zoom/Pan đồng bộ — kiểm tra nhiễu, texture, vùng phẳng)")
        vis_layout = QVBoxLayout(vis_box)
        sel_row = QHBoxLayout()
        self.cmb_vis_slots: List[QComboBox] = []
        self._vis_canvases: List[ImageCanvasWidget] = []
        for idx in range(3):
            sel_row.addWidget(QLabel(f"Khung {idx + 1}:"))
            cmb = QComboBox()
            cmb.currentIndexChanged.connect(self._refresh_visual_slots)
            self.cmb_vis_slots.append(cmb)
            sel_row.addWidget(cmb)
        btn_fit = QPushButton("Fit")
        btn_fit.clicked.connect(lambda: [c.fit_to_view() for c in self._vis_canvases])
        btn_1to1 = QPushButton("1:1")
        btn_1to1.clicked.connect(lambda: [c.reset_zoom_1to1() for c in self._vis_canvases])
        sel_row.addWidget(btn_fit)
        sel_row.addWidget(btn_1to1)
        vis_layout.addLayout(sel_row)

        canvas_row = QHBoxLayout()
        for idx in range(3):
            c = ImageCanvasWidget(f"Khung so sánh {idx + 1}")
            c.viewChanged.connect(lambda s, cx, cy, src=c: self._sync_cmp_views(src, s, cx, cy))
            self._vis_canvases.append(c)
            canvas_row.addWidget(c, 1)
        vis_layout.addLayout(canvas_row, 1)
        splitter.addWidget(vis_box)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        self.tabs.addTab(tab, "So sánh nhiều phương pháp (V6 Compare)")

    def _select_methods(self, ids: List[str]) -> None:
        s = set(ids)
        for mid, chk in self._method_checks.items():
            chk.setChecked(mid in s)

    def set_shared_input(self, low_rgb: np.ndarray, gt_rgb: Optional[np.ndarray] = None, label: str = "") -> None:
        self._cmp_low = low_rgb
        self._cmp_gt = gt_rgb
        h, w = low_rgb.shape[:2]
        gt_txt = "Có Ground Truth" if gt_rgb is not None else "Không có Ground Truth (PSNR/SSIM = N/A)"
        self.lbl_cmp_info.setText(f"Ảnh so sánh: {label or 'từ Workspace 1'} ({w}×{h}) | {gt_txt}")

    def _on_cmp_open(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh tối", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if fn:
            img = load_image_rgb_float(fn)
            self.set_shared_input(img, self._cmp_gt, label=Path(fn).name)

    def _on_cmp_gt(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Chọn Ground Truth", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if fn:
            self._cmp_gt = load_image_rgb_float(fn)
            if self._cmp_low is not None:
                self.set_shared_input(self._cmp_low, self._cmp_gt, label=f"GT={Path(fn).name}")

    def _on_cmp_clear_gt(self) -> None:
        self._cmp_gt = None
        if self._cmp_low is not None:
            self.set_shared_input(self._cmp_low, None)

    def _on_cmp_run(self) -> None:
        if self._cmp_low is None:
            QMessageBox.information(self, "Chưa có ảnh", "Vui lòng mở ảnh tối trước khi so sánh.")
            return
        selected = [mid for mid, chk in self._method_checks.items() if chk.isChecked()]
        if not selected:
            QMessageBox.information(self, "Chưa chọn phương pháp", "Vui lòng chọn ít nhất 1 phương pháp V6.")
            return
        self.btn_cmp_run.setEnabled(False)
        self.cmp_progress.setVisible(True)
        self.cmp_progress.setValue(0)
        self._cmp_worker = V6CompareWorker(
            engine=self.v6_engine,
            image_rgb=self._cmp_low,
            method_ids=selected,
            gt_rgb=self._cmp_gt,
            device_preference=self.cmb_cmp_device.currentData() or "auto",
            parent=self,
        )
        self._cmp_worker.progress.connect(lambda p, m: (self.cmp_progress.setValue(p), self.lbl_cmp_info.setText(m)))
        self._cmp_worker.finished_compare.connect(self._on_cmp_done)
        self._cmp_worker.failed.connect(self._on_cmp_failed)
        self._cmp_worker.start()

    def _on_cmp_done(self, payload: Dict[str, Any]) -> None:
        self.btn_cmp_run.setEnabled(True)
        self.cmp_progress.setVisible(False)
        self._cmp_results = payload["results"]
        v4_ms = payload["v4_ms"]
        self.btn_cmp_export_csv.setEnabled(bool(self._cmp_results))
        self.btn_cmp_export_png.setEnabled(bool(self._cmp_results))
        self.lbl_cmp_info.setText(
            f"Đã so sánh {len(self._cmp_results)} phương pháp | V4 Backbone chạy 1 lần ({v4_ms:.1f} ms) và tái sử dụng."
        )

        self.tbl_cmp.setRowCount(len(self._cmp_results))
        for r, res in enumerate(self._cmp_results):
            m = res.metrics
            vals = [
                res.method_id,
                res.short_name,
                _fmt_val(m.z_reference, 4),
                _fmt_val(m.mli, 4),
                _fmt_val(m.ci, 4),
                _fmt_val(m.entropy, 4),
                _fmt_val(m.ag, 4),
                _fmt_val(m.psnr, 2) if m.has_ground_truth else "N/A",
                _fmt_val(m.ssim, 4) if m.has_ground_truth else "N/A",
                _fmt_val(m.mae, 4) if m.has_ground_truth else "N/A",
                f"{res.method_ms:.1f}",
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tbl_cmp.setItem(r, c, item)

        self._plot_cmp_chart()
        self._populate_vis_slots()

    def _on_cmp_failed(self, err: str) -> None:
        self.btn_cmp_run.setEnabled(True)
        self.cmp_progress.setVisible(False)
        QMessageBox.critical(self, "Lỗi so sánh V6", err)

    def _plot_cmp_chart(self) -> None:
        self.cmp_fig.clear()
        if not self._cmp_results:
            self.cmp_chart.draw()
            return
        labels = [f"{r.method_id}\n{r.short_name}" for r in self._cmp_results]
        has_gt = any(r.metrics.has_ground_truth for r in self._cmp_results)
        n_sub = 3 if has_gt else 1
        x = np.arange(len(labels))

        ax1 = self.cmp_fig.add_subplot(1, n_sub, 1)
        ax1.set_facecolor("#12151a")
        z_vals = [r.metrics.z_reference or 0.0 for r in self._cmp_results]
        ax1.bar(x, z_vals, color="#22c55e")
        ax1.set_title("Z-Reference", color="#e2e8f0", fontsize=9)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, color="#cbd5e1", fontsize=7, rotation=25)
        ax1.tick_params(colors="#94a3b8", labelsize=7)
        ax1.grid(True, axis="y", color="#252b36", linestyle="--", linewidth=0.5)

        if has_gt:
            ax2 = self.cmp_fig.add_subplot(1, 3, 2)
            ax2.set_facecolor("#12151a")
            psnr_vals = [r.metrics.psnr if (r.metrics.psnr is not None and np.isfinite(r.metrics.psnr)) else 0.0 for r in self._cmp_results]
            ax2.bar(x, psnr_vals, color="#38bdf8")
            ax2.set_title("PSNR (dB)", color="#e2e8f0", fontsize=9)
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels, color="#cbd5e1", fontsize=7, rotation=25)
            ax2.tick_params(colors="#94a3b8", labelsize=7)
            ax2.grid(True, axis="y", color="#252b36", linestyle="--", linewidth=0.5)

            ax3 = self.cmp_fig.add_subplot(1, 3, 3)
            ax3.set_facecolor("#12151a")
            ssim_vals = [r.metrics.ssim or 0.0 for r in self._cmp_results]
            ax3.bar(x, ssim_vals, color="#f59e0b")
            ax3.set_title("SSIM", color="#e2e8f0", fontsize=9)
            ax3.set_xticks(x)
            ax3.set_xticklabels(labels, color="#cbd5e1", fontsize=7, rotation=25)
            ax3.tick_params(colors="#94a3b8", labelsize=7)
            ax3.grid(True, axis="y", color="#252b36", linestyle="--", linewidth=0.5)

        self.cmp_fig.tight_layout()
        self.cmp_chart.draw()

    def _populate_vis_slots(self) -> None:
        options = [("Ảnh gốc (Low Input)", "INPUT")]
        for r in self._cmp_results:
            options.append((f"{r.method_id} — {r.short_name}", r.method_id))
        if self._cmp_gt is not None:
            options.append(("Ground Truth", "GT"))

        defaults = [0, min(1, len(options) - 1), min(2, len(options) - 1)]
        for idx, cmb in enumerate(self.cmb_vis_slots):
            cmb.blockSignals(True)
            cmb.clear()
            for lbl, key in options:
                cmb.addItem(lbl, userData=key)
            cmb.setCurrentIndex(defaults[idx])
            cmb.blockSignals(False)
        self._refresh_visual_slots()

    def _refresh_visual_slots(self) -> None:
        res_map = {r.method_id: r for r in self._cmp_results}
        for cmb, canvas in zip(self.cmb_vis_slots, self._vis_canvases):
            key = cmb.currentData()
            if key == "INPUT" and self._cmp_low is not None:
                canvas.set_image(self._cmp_low, subtitle="Input")
            elif key == "GT" and self._cmp_gt is not None:
                canvas.set_image(self._cmp_gt, subtitle="Ground Truth")
            elif key in res_map:
                r = res_map[key]
                canvas.set_image(r.output_u8, subtitle=f"{r.method_id} {r.short_name} | Z={_fmt_val(r.metrics.z_reference, 3)}")

    def _sync_cmp_views(self, source: ImageCanvasWidget, zoom: float, cx: float, cy: float) -> None:
        for c in self._vis_canvases:
            if c is not source:
                c.apply_synced_view(zoom, cx, cy)

    def _on_cmp_export_metrics(self) -> None:
        if not self._cmp_results:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Xuất bảng so sánh V6", "v6_comparison.csv", "CSV (*.csv);;JSON (*.json)")
        if not fn:
            return
        p = Path(fn)
        rows = []
        for r in self._cmp_results:
            d = r.metrics.to_dict()
            d.update({"method_id": r.method_id, "short_name": r.short_name, "method_ms": r.method_ms, "device": r.device_str})
            rows.append(d)
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            fieldnames = list(rows[0].keys())
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
        QMessageBox.information(self, "Đã xuất", f"Đã lưu kết quả so sánh tại:\n{p}")

    def _on_cmp_export_png(self) -> None:
        if not self._cmp_results or self._cmp_low is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh so sánh", "v6_compare_grid.png", "PNG (*.png)")
        if not fn:
            return
        items = [("Original", self._cmp_low)] + [(f"{r.method_id} {r.short_name}", r.output_u8) for r in self._cmp_results[:4]]
        create_side_by_side_comparison(items, output_path=fn)
        QMessageBox.information(self, "Đã xuất ảnh", f"Đã lưu ảnh so sánh tại:\n{fn}")

    # ------------------------------------------------------------------
    # Tab 2: Batch Processing
    # ------------------------------------------------------------------
    def _build_batch_tab(self) -> None:
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(6)

        row1 = QHBoxLayout()
        self.btn_b_dir = QPushButton("Chọn thư mục ảnh đầu vào...")
        self.btn_b_dir.clicked.connect(self._on_batch_pick_dir)
        self.btn_b_files = QPushButton("Hoặc chọn nhiều ảnh...")
        self.btn_b_files.clicked.connect(self._on_batch_pick_files)
        self.btn_b_gt = QPushButton("Thư mục Ground Truth (tùy chọn)...")
        self.btn_b_gt.clicked.connect(self._on_batch_pick_gt)
        self.btn_b_out = QPushButton("Thư mục xuất ảnh PNG (tùy chọn)...")
        self.btn_b_out.clicked.connect(self._on_batch_pick_out)
        for w in (self.btn_b_dir, self.btn_b_files, self.btn_b_gt, self.btn_b_out):
            row1.addWidget(w)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Phương pháp V6:"))
        self.cmb_b_method = QComboBox()
        for m in CANONICAL_METHODS:
            self.cmb_b_method.addItem(m.display_name, userData=m.id)
        self.cmb_b_method.setCurrentIndex(4)  # M05 Competition Mode default
        row2.addWidget(self.cmb_b_method, 1)

        row2.addWidget(QLabel("Thiết bị:"))
        self.cmb_b_device = QComboBox()
        self.cmb_b_device.addItem("Auto CUDA/CPU", userData="auto")
        for dev in DeviceManager.list_available_devices():
            self.cmb_b_device.addItem(dev.label, userData=dev.device_str)
        row2.addWidget(self.cmb_b_device)

        self.btn_b_run = QPushButton("Chạy xử lý hàng loạt")
        self.btn_b_run.setObjectName("PrimaryButton")
        self.btn_b_run.clicked.connect(self._on_batch_run)
        self.btn_b_cancel = QPushButton("Hủy")
        self.btn_b_cancel.setObjectName("DangerButton")
        self.btn_b_cancel.setEnabled(False)
        self.btn_b_cancel.clicked.connect(self._on_batch_cancel)
        self.btn_b_export = QPushButton("Xuất Per-Image & Aggregate CSV...")
        self.btn_b_export.setEnabled(False)
        self.btn_b_export.clicked.connect(self._on_batch_export)
        for w in (self.btn_b_run, self.btn_b_cancel, self.btn_b_export):
            row2.addWidget(w)
        v.addLayout(row2)

        self.lbl_b_status = QLabel("Chưa chọn tập ảnh đầu vào.")
        self.lbl_b_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        v.addWidget(self.lbl_b_status)

        self.b_progress = QProgressBar()
        self.b_progress.setRange(0, 100)
        self.b_progress.setValue(0)
        v.addWidget(self.b_progress)

        self.tbl_batch = QTableWidget(0, 11)
        self.tbl_batch.setHorizontalHeaderLabels(
            ["Tệp ảnh", "GT ghép", "Z-Ref", "MLI", "CI", "Entropy", "AG", "PSNR", "SSIM", "MAE", "Thời gian (ms)"]
        )
        self.tbl_batch.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_batch.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        v.addWidget(self.tbl_batch, 3)

        self.txt_b_errors = QPlainTextEdit()
        self.txt_b_errors.setReadOnly(True)
        self.txt_b_errors.setMaximumHeight(95)
        self.txt_b_errors.setPlaceholderText("Nhật ký lỗi từng ảnh (nếu có) sẽ hiển thị tại đây...")
        v.addWidget(self.txt_b_errors, 1)

        self.tabs.addTab(tab, "Xử lý hàng loạt (Batch Processing)")

    def _on_batch_pick_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh đầu vào")
        if d:
            exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            self._batch_files = sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in exts)
            self.lbl_b_status.setText(f"Đã chọn thư mục {d}: {len(self._batch_files)} ảnh.")

    def _on_batch_pick_files(self) -> None:
        fns, _ = QFileDialog.getOpenFileNames(self, "Chọn nhiều ảnh đầu vào", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if fns:
            self._batch_files = [Path(f) for f in fns]
            self.lbl_b_status.setText(f"Đã chọn {len(self._batch_files)} tệp ảnh.")

    def _on_batch_pick_gt(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục Ground Truth")
        self._batch_gt_dir = Path(d) if d else None
        self.lbl_b_status.setText(
            f"Ảnh vào: {len(self._batch_files)} | GT: {self._batch_gt_dir or 'Không dùng'} | Xuất PNG: {self._batch_out_dir or 'Không xuất'}"
        )

    def _on_batch_pick_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục xuất ảnh PNG")
        self._batch_out_dir = Path(d) if d else None
        self.lbl_b_status.setText(
            f"Ảnh vào: {len(self._batch_files)} | GT: {self._batch_gt_dir or 'Không dùng'} | Xuất PNG: {self._batch_out_dir or 'Không xuất'}"
        )

    def _on_batch_run(self) -> None:
        if not self._batch_files:
            QMessageBox.information(self, "Chưa có ảnh", "Vui lòng chọn thư mục hoặc danh sách ảnh đầu vào trước.")
            return
        self.btn_b_run.setEnabled(False)
        self.btn_b_cancel.setEnabled(True)
        self.txt_b_errors.clear()
        self.b_progress.setValue(0)
        self._batch_worker = V6BatchWorker(
            engine=self.v6_engine,
            input_files=self._batch_files,
            method_id=self.cmb_b_method.currentData(),
            gt_dir=self._batch_gt_dir,
            output_dir=self._batch_out_dir,
            device_preference=self.cmb_b_device.currentData() or "auto",
            parent=self,
        )
        self._batch_worker.progress.connect(lambda p, m: (self.b_progress.setValue(p), self.lbl_b_status.setText(m)))
        self._batch_worker.finished_batch.connect(self._on_batch_done)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.start()

    def _on_batch_cancel(self) -> None:
        if self._batch_worker and self._batch_worker.isRunning():
            self._batch_worker.cancel()

    def _on_batch_done(self, payload: Dict[str, Any]) -> None:
        self.btn_b_run.setEnabled(True)
        self.btn_b_cancel.setEnabled(False)
        self._batch_payload = payload
        rows = payload["rows"]
        agg = payload["aggregate"]
        errs = payload["errors"]
        self.btn_b_export.setEnabled(bool(rows))

        self.tbl_batch.setRowCount(len(rows))
        for r, item in enumerate(rows):
            vals = [
                item["filename"],
                item["gt_matched"],
                _fmt_val(item["Z_Reference"], 4),
                _fmt_val(item["MLI"], 4),
                _fmt_val(item["CI"], 4),
                _fmt_val(item["Entropy"], 4),
                _fmt_val(item["AG"], 4),
                _fmt_val(item["PSNR"], 2),
                _fmt_val(item["SSIM"], 4),
                _fmt_val(item["MAE"], 4),
                f"{item['total_ms']:.1f}",
            ]
            for c, txt in enumerate(vals):
                tw = QTableWidgetItem(txt)
                if c >= 2:
                    tw.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tbl_batch.setItem(r, c, tw)

        if errs:
            self.txt_b_errors.setPlainText("\n".join(f"[ERROR] {e['filename']}: {e['error']}" for e in errs))
        else:
            self.txt_b_errors.setPlainText("Không có lỗi ảnh nào trong lượt xử lý hàng loạt.")

        self.lbl_b_status.setText(
            f"Hoàn tất {agg['method_id']}: {agg['num_succeeded']}/{agg['num_total']} thành công | "
            f"Mean Z={_fmt_val(agg['Z_Reference'], 4)} | Mean PSNR={_fmt_val(agg['PSNR'], 2)} | Mean SSIM={_fmt_val(agg['SSIM'], 4)}"
        )

    def _on_batch_failed(self, err: str) -> None:
        self.btn_b_run.setEnabled(True)
        self.btn_b_cancel.setEnabled(False)
        QMessageBox.critical(self, "Lỗi xử lý hàng loạt", err)

    def _on_batch_export(self) -> None:
        if not self._batch_payload or not self._batch_payload["rows"]:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu Per-Image CSV & Aggregate CSV")
        if not out_dir:
            return
        d = Path(out_dir)
        mid = self._batch_payload["method_id"]
        rows = self._batch_payload["rows"]
        agg = self._batch_payload["aggregate"]

        per_img = d / f"batch_{mid}_per_image.csv"
        with per_img.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        agg_csv = d / f"batch_{mid}_aggregate.csv"
        with agg_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg.keys()))
            w.writeheader()
            w.writerow(agg)

        QMessageBox.information(
            self,
            "Đã xuất CSV hàng loạt",
            f"Đã lưu:\n• {per_img}\n• {agg_csv}",
        )
