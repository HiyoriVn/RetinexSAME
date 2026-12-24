"""Workspace 2 — Algorithm Analysis (Phân tích thuật toán & bản đồ trung gian)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.widgets.image_viewer import ImageCanvasWidget
from core.image_io import save_image_rgb
from core.pipeline import PipelineResult
from core.visualization import create_analysis_grid, scalar_map_to_rgb


INTERMEDIATE_SPECS: List[Tuple[str, str, Optional[int], bool]] = [
    ("rgb_r", "Kênh R (Red Channel)", None, False),
    ("rgb_g", "Kênh G (Green Channel)", None, False),
    ("rgb_b", "Kênh B (Blue Channel)", None, False),
    ("luminance", "Độ sáng Luminance (Lab L)", None, False),
    ("illumination_map", "Bản đồ chiếu sáng (Illumination Map)", cv2.COLORMAP_INFERNO, False),
    ("gradient_magnitude", "Độ lớn Gradient (Sobel |G|)", cv2.COLORMAP_MAGMA, False),
    ("structure_confidence", "Độ tin cậy cấu trúc (Structure Confidence)", cv2.COLORMAP_VIRIDIS, False),
    ("noise_estimate", "Ước lượng nhiễu cục bộ (Noise Estimate)", cv2.COLORMAP_PLASMA, False),
    ("clahe_result", "Kết quả nhánh CLAHE", None, False),
    ("detail_fine", "Chi tiết tầng mịn (Fine-scale Detail)", cv2.COLORMAP_TWILIGHT_SHIFTED, True),
    ("detail_medium", "Chi tiết tầng trung (Medium-scale Detail)", cv2.COLORMAP_TWILIGHT_SHIFTED, True),
    ("detail_coarse", "Chi tiết tầng thô (Coarse-scale Detail)", cv2.COLORMAP_TWILIGHT_SHIFTED, True),
    ("detail_fusion", "Kết quả trộn chi tiết (Detail Fusion)", None, False),
    ("soft_limiting", "Giới hạn sáng mềm (Soft Limiting)", None, False),
    ("final_output", "Đầu ra cuối cùng (Final Output)", None, False),
]


class AnalysisWorkspace(QWidget):
    """Displays genuine intermediate maps from the executed pipeline and exports individual or full panels."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._result: Optional[PipelineResult] = None
        self._rendered_maps: Dict[str, Optional[np.ndarray]] = {}
        self._raw_maps: Dict[str, Optional[np.ndarray]] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.lbl_header = QLabel(
            "Phân tích bản đồ trung gian — Chỉ hiển thị các bản đồ thực sự sinh ra từ pipeline đang chạy."
        )
        self.lbl_header.setObjectName("InfoBanner")
        header.addWidget(self.lbl_header, 1)

        self.btn_export_single = QPushButton("Xuất bản đồ đang chọn...")
        self.btn_export_single.setEnabled(False)
        self.btn_export_single.clicked.connect(self._on_export_single)
        header.addWidget(self.btn_export_single)

        self.btn_export_panel = QPushButton("Xuất toàn bộ bảng phân tích...")
        self.btn_export_panel.setEnabled(False)
        self.btn_export_panel.clicked.connect(self._on_export_panel)
        header.addWidget(self.btn_export_panel)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        # Left list of maps
        self.map_list = QListWidget()
        self.map_list.setMinimumWidth(290)
        self.map_list.setMaximumWidth(360)
        self.map_list.currentRowChanged.connect(self._on_selection_changed)
        splitter.addWidget(self.map_list)

        # Right inspector canvas + stats
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ImageCanvasWidget("Bản đồ trung gian")
        right_layout.addWidget(self.canvas, 1)

        self.lbl_stats = QLabel("Chọn một bản đồ bên trái để kiểm tra phân bố giá trị (min / max / mean / std).")
        self.lbl_stats.setObjectName("MonoMetric")
        self.lbl_stats.setWordWrap(True)
        right_layout.addWidget(self.lbl_stats)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self._populate_empty_list()

    def _populate_empty_list(self) -> None:
        self.map_list.clear()
        for key, label, _, _ in INTERMEDIATE_SPECS:
            item = QListWidgetItem(f"{label}  [Chưa chạy]")
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.map_list.addItem(item)

    def update_from_result(self, result: PipelineResult) -> None:
        self._result = result
        self._rendered_maps.clear()
        self._raw_maps.clear()
        self.map_list.clear()

        first_available_row = -1
        for idx, (key, label, cmap, symmetric) in enumerate(INTERMEDIATE_SPECS):
            raw = result.intermediates.get(key)
            self._raw_maps[key] = raw
            if raw is None:
                self._rendered_maps[key] = None
                item = QListWidgetItem(f"{label}  [Không khả dụng]")
                item.setForeground(Qt.GlobalColor.gray)
            else:
                if raw.ndim == 2:
                    vis = scalar_map_to_rgb(raw, colormap=cmap, symmetric=symmetric)
                else:
                    vis = raw
                self._rendered_maps[key] = vis
                item = QListWidgetItem(f"{label}  [Khả dụng]")
                if first_available_row < 0:
                    first_available_row = idx
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.map_list.addItem(item)

        self.btn_export_panel.setEnabled(True)
        if first_available_row >= 0:
            self.map_list.setCurrentRow(first_available_row)

    def _on_selection_changed(self, row: int) -> None:
        if row < 0 or self._result is None:
            return
        item = self.map_list.item(row)
        key = item.data(Qt.ItemDataRole.UserRole)
        raw = self._raw_maps.get(key)
        vis = self._rendered_maps.get(key)
        label = dict((k, lbl) for k, lbl, _, _ in INTERMEDIATE_SPECS).get(key, key)

        if raw is None or vis is None:
            self.canvas.set_title(label)
            self.canvas.set_image(None, subtitle="Không khả dụng với pipeline hiện tại")
            self.lbl_stats.setText(
                f"[{label}] Không khả dụng (Unavailable): mô hình/thuật toán hiện tại không sinh ra bản đồ này."
            )
            self.btn_export_single.setEnabled(False)
            return

        self.canvas.set_title(label)
        self.canvas.set_image(vis)
        arr = np.asarray(raw, dtype=np.float64)
        self.lbl_stats.setText(
            f"[{label}] Shape={tuple(raw.shape)} | dtype={raw.dtype} | "
            f"min={arr.min():.5f} | max={arr.max():.5f} | mean={arr.mean():.5f} | std={arr.std():.5f}"
        )
        self.btn_export_single.setEnabled(True)

    def _on_export_single(self) -> None:
        row = self.map_list.currentRow()
        if row < 0:
            return
        key = self.map_list.item(row).data(Qt.ItemDataRole.UserRole)
        vis = self._rendered_maps.get(key)
        if vis is None:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Xuất bản đồ trung gian", f"{key}.png", "PNG (*.png)")
        if fn:
            save_image_rgb(vis, fn)
            QMessageBox.information(self, "Đã xuất", f"Đã lưu bản đồ tại:\n{fn}")

    def _on_export_panel(self) -> None:
        if not self._rendered_maps:
            return
        fn, _ = QFileDialog.getSaveFileName(
            self, "Xuất toàn bộ bảng phân tích", "analysis_panel.png", "PNG (*.png)"
        )
        if fn:
            panels = {
                lbl: self._rendered_maps.get(key)
                for key, lbl, _, _ in INTERMEDIATE_SPECS
            }
            create_analysis_grid(panels, fn, cols=4)
            QMessageBox.information(self, "Đã xuất bảng phân tích", f"Đã lưu bảng phân tích tại:\n{fn}")
