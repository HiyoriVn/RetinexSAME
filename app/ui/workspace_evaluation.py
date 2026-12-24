"""Workspace 5 — Quantitative Evaluation (Đánh giá định lượng)."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.widgets.image_viewer import ImageCanvasWidget
from core.image_io import float32_to_uint8
from core.metrics import MetricReport
from core.pipeline import PipelineResult
from core.visualization import scalar_map_to_rgb


class EvaluationWorkspace(QWidget):
    """Displays reference-free metrics, optional full-reference metrics, error map, and Lab L histogram."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.lbl_z_note = QLabel(
            "Lưu ý khoa học: Bộ chỉ số không tham chiếu (MLI, CI, Entropy, AG) sử dụng kênh CIE Lab L* "
            "từ skimage.color.rgb2lab trên ảnh RGB [0,1] (L*/100), CI dùng độ lệch chuẩn tổng thể (ddof=0), "
            "AG dùng sai phân góc trên-trái. Không khẳng định tương đương tuyệt đối với bộ chấm Kaggle cho đến khi "
            "nạp competition_metrics.py và chạy kiểm thử hồi quy số học. PSNR/SSIM/MAE/MSE chỉ hiển thị khi có Ground Truth."
        )
        self.lbl_z_note.setObjectName("InfoBanner")
        self.lbl_z_note.setWordWrap(True)
        layout.addWidget(self.lbl_z_note)

        # Reference-free metrics table
        rf_group = QGroupBox("Chỉ số không tham chiếu (Reference-Free — Không cần Ground Truth)")
        rf_layout = QVBoxLayout(rf_group)
        self.tbl_rf = QTableWidget(5, 4)
        self.tbl_rf.setHorizontalHeaderLabels(["Chỉ số", "Ảnh gốc (Input)", "Đầu ra Backbone", "Ảnh tăng cường cuối"])
        self.tbl_rf.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_rf.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_rf.setMaximumHeight(185)
        rf_layout.addWidget(self.tbl_rf)
        layout.addWidget(rf_group)

        # Full-reference metrics table
        fr_group = QGroupBox("Chỉ số có tham chiếu (Full-Reference — Chỉ khả dụng khi cung cấp Ground Truth)")
        fr_layout = QVBoxLayout(fr_group)
        self.lbl_gt_status = QLabel("Chưa cung cấp Ground Truth — PSNR, SSIM, MAE, MSE và Bản đồ sai số không được hiển thị.")
        self.lbl_gt_status.setStyleSheet("color: #fde68a; font-size: 12px;")
        fr_layout.addWidget(self.lbl_gt_status)

        self.tbl_fr = QTableWidget(4, 4)
        self.tbl_fr.setHorizontalHeaderLabels(["Chỉ số", "Ảnh gốc vs GT", "Backbone vs GT", "Tăng cường cuối vs GT"])
        self.tbl_fr.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_fr.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_fr.setMaximumHeight(155)
        self.tbl_fr.setVisible(False)
        fr_layout.addWidget(self.tbl_fr)
        layout.addWidget(fr_group)

        # Bottom splitter: Histogram chart + Error map
        bottom = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(bottom, 1)

        self.fig = Figure(figsize=(5.5, 3.2), dpi=100)
        self.fig.patch.set_facecolor("#16191f")
        self.hist_canvas = FigureCanvas(self.fig)
        bottom.addWidget(self.hist_canvas)

        self.error_canvas = ImageCanvasWidget("Bản đồ sai số tuyệt đối |Enhanced - GT|")
        bottom.addWidget(self.error_canvas)
        bottom.setStretchFactor(0, 1)
        bottom.setStretchFactor(1, 1)

    @staticmethod
    def _fmt(val: Optional[float], suffix: str = "") -> str:
        if val is None:
            return "—"
        if math.isinf(val):
            return f"∞{suffix}"
        return f"{val:.6f}{suffix}"

    def update_from_result(self, result: PipelineResult) -> None:
        m_in: MetricReport = result.input_metrics
        m_bb: MetricReport = result.backbone_metrics
        m_en: MetricReport = result.enhanced_metrics

        rf_rows = [
            ("MLI (Mean Luminance Index)", self._fmt(m_in.mli), self._fmt(m_bb.mli), self._fmt(m_en.mli)),
            ("CI (Contrast Index, ddof=0)", self._fmt(m_in.ci), self._fmt(m_bb.ci), self._fmt(m_en.ci)),
            ("Entropy (bits)", self._fmt(m_in.entropy), self._fmt(m_bb.entropy), self._fmt(m_en.entropy)),
            ("AG (Average Gradient)", self._fmt(m_in.ag), self._fmt(m_bb.ag), self._fmt(m_en.ag)),
            (f"{m_en.z_label}", self._fmt(m_in.z_reference), self._fmt(m_bb.z_reference), self._fmt(m_en.z_reference)),
        ]
        for r, row_vals in enumerate(rf_rows):
            for c, txt in enumerate(row_vals):
                item = QTableWidgetItem(txt)
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tbl_rf.setItem(r, c, item)

        if m_en.has_ground_truth:
            self.lbl_gt_status.setText("Đã cung cấp Ground Truth — hiển thị đầy đủ PSNR, SSIM, MAE, MSE và Bản đồ sai số.")
            self.lbl_gt_status.setStyleSheet("color: #86efac; font-size: 12px;")
            self.tbl_fr.setVisible(True)
            fr_rows = [
                ("PSNR (dB)", self._fmt(m_in.psnr, " dB"), self._fmt(m_bb.psnr, " dB"), self._fmt(m_en.psnr, " dB")),
                ("SSIM", self._fmt(m_in.ssim), self._fmt(m_bb.ssim), self._fmt(m_en.ssim)),
                ("MAE ([0,1])", self._fmt(m_in.mae), self._fmt(m_bb.mae), self._fmt(m_en.mae)),
                ("MSE ([0,1])", self._fmt(m_in.mse), self._fmt(m_bb.mse), self._fmt(m_en.mse)),
            ]
            for r, row_vals in enumerate(fr_rows):
                for c, txt in enumerate(row_vals):
                    item = QTableWidgetItem(txt)
                    if c > 0:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.tbl_fr.setItem(r, c, item)

            if m_en.error_map is not None:
                err_vis = scalar_map_to_rgb(m_en.error_map, colormap=cv2.COLORMAP_INFERNO)
                self.error_canvas.set_image(err_vis, subtitle=f"MAE={m_en.mae:.4f}")
        else:
            self.lbl_gt_status.setText(
                "Chưa cung cấp Ground Truth — PSNR, SSIM, MAE, MSE và Bản đồ sai số không được tính hoặc hiển thị."
            )
            self.lbl_gt_status.setStyleSheet("color: #fde68a; font-size: 12px;")
            self.tbl_fr.setVisible(False)
            self.error_canvas.set_image(None, subtitle="Không có Ground Truth")

        self._plot_histograms(result)

    def _plot_histograms(self, result: PipelineResult) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#12151a")

        from core.metrics import extract_lab_luminance

        for label, img, color in [
            ("Ảnh gốc", result.original_rgb, "#94a3b8"),
            ("Backbone", result.backbone_rgb, "#38bdf8"),
            ("Tăng cường cuối", result.enhanced_rgb, "#22c55e"),
        ]:
            l_u8, _ = extract_lab_luminance(img)
            hist = np.bincount(l_u8.ravel(), minlength=256).astype(np.float64)
            hist /= max(1.0, hist.sum())
            ax.plot(np.linspace(0, 1, 256), hist, label=label, color=color, linewidth=1.4)

        ax.set_title("Phân bố độ sáng Lab L (Chuẩn hóa [0, 1])", color="#e2e8f0", fontsize=10)
        ax.set_xlabel("Lab L", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("Mật độ xác suất", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(True, color="#252b36", linestyle="--", linewidth=0.6)
        ax.legend(facecolor="#1c2028", edgecolor="#2c3340", labelcolor="#e2e8f0", fontsize=8)
        self.fig.tight_layout()
        self.hist_canvas.draw()
