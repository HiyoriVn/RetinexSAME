"""Zoomable, pannable scientific image canvas with synchronized view and pixel inspection."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QVBoxLayout, QLabel, QWidget

from core.image_io import float32_to_uint8


def numpy_to_qpixmap(image: np.ndarray) -> QPixmap:
    """Convert RGB uint8/float32 or 2D grayscale array to QPixmap."""
    if image.ndim == 2:
        arr = np.ascontiguousarray(float32_to_uint8(image) if image.dtype != np.uint8 else image, dtype=np.uint8)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg)

    arr = np.ascontiguousarray(float32_to_uint8(image) if image.dtype != np.uint8 else image, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected 3 channels, got {c}")
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class _SyncGraphicsView(QGraphicsView):
    """Internal QGraphicsView supporting wheel zoom, drag pan, hover pixel inspection, and drag-and-drop."""

    viewChanged = Signal(float, float, float)  # zoom_scale, center_x_norm, center_y_norm
    pixelHovered = Signal(int, int, int, int, int, float)  # x, y, r, g, b, lab_l
    fileDropped = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#0f1216"))
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        self._raw_rgb_u8: Optional[np.ndarray] = None
        self._lab_l_norm: Optional[np.ndarray] = None
        self._zoom_factor: float = 1.0
        self._syncing: bool = False
        self._user_zoomed: bool = False

    def set_image(self, image: Optional[np.ndarray]) -> None:
        if image is None:
            self._raw_rgb_u8 = None
            self._lab_l_norm = None
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(0, 0, 1, 1)
            return

        if image.ndim == 2:
            u8 = float32_to_uint8(image) if image.dtype != np.uint8 else image
            rgb_u8 = np.stack([u8, u8, u8], axis=2)
        else:
            rgb_u8 = float32_to_uint8(image) if image.dtype != np.uint8 else image

        self._raw_rgb_u8 = np.ascontiguousarray(rgb_u8)
        lab = cv2.cvtColor(self._raw_rgb_u8, cv2.COLOR_RGB2LAB)
        self._lab_l_norm = lab[:, :, 0].astype(np.float32) / 255.0

        pm = numpy_to_qpixmap(self._raw_rgb_u8)
        self._pixmap_item.setPixmap(pm)
        self._scene.setSceneRect(0, 0, pm.width(), pm.height())
        self._user_zoomed = False
        self.fit_to_view()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._user_zoomed and not self._pixmap_item.pixmap().isNull():
            self.fit_to_view()

    def fit_to_view(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self._user_zoomed = False
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_factor = self.transform().m11()

    def reset_zoom_1to1(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self._user_zoomed = True
        self.resetTransform()
        self._zoom_factor = 1.0
        self._emit_view_changed()

    def apply_synced_view(self, zoom_scale: float, cx_norm: float, cy_norm: float) -> None:
        if self._pixmap_item.pixmap().isNull() or self._syncing:
            return
        self._syncing = True
        try:
            self.resetTransform()
            self.scale(zoom_scale, zoom_scale)
            self._zoom_factor = zoom_scale
            rect = self._scene.sceneRect()
            self.centerOn(QPointF(cx_norm * rect.width(), cy_norm * rect.height()))
        finally:
            self._syncing = False

    def _emit_view_changed(self) -> None:
        if self._syncing or self._pixmap_item.pixmap().isNull():
            return
        rect = self._scene.sceneRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        center = self.mapToScene(self.viewport().rect().center())
        self.viewChanged.emit(
            self.transform().m11(),
            center.x() / rect.width(),
            center.y() / rect.height(),
        )

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        new_scale = self.transform().m11() * factor
        if 0.05 <= new_scale <= 32.0:
            self.scale(factor, factor)
            self._zoom_factor = new_scale
            self._emit_view_changed()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        super().mouseMoveEvent(event)
        if self._raw_rgb_u8 is not None:
            pos = self.mapToScene(event.position().toPoint())
            x, y = int(pos.x()), int(pos.y())
            h, w = self._raw_rgb_u8.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                r, g, b = [int(v) for v in self._raw_rgb_u8[y, x]]
                lum = float(self._lab_l_norm[y, x]) if self._lab_l_norm is not None else 0.0
                self.pixelHovered.emit(x, y, r, g, b, lum)
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._emit_view_changed()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        self._emit_view_changed()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if local:
                    self.fileDropped.emit(local)
                    break
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class ImageCanvasWidget(QWidget):
    """Titled image canvas wrapping _SyncGraphicsView with placeholder text when empty."""

    viewChanged = Signal(float, float, float)
    pixelHovered = Signal(int, int, int, int, int, float)
    fileDropped = Signal(str)

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(3)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(
            "background-color: #1c212b; color: #cbd5e1; font-weight: 600; "
            "padding: 4px 8px; border: 1px solid #2b3240; border-bottom: none;"
        )
        layout.addWidget(self.title_label)

        self.view = _SyncGraphicsView(self)
        self.view.viewChanged.connect(self.viewChanged.emit)
        self.view.pixelHovered.connect(self.pixelHovered.emit)
        self.view.fileDropped.connect(self.fileDropped.emit)
        layout.addWidget(self.view, 1)

        self._base_title = title

    def set_title(self, title: str) -> None:
        self._base_title = title
        self.title_label.setText(title)

    def set_image(self, image: Optional[np.ndarray], subtitle: str = "") -> None:
        self.view.set_image(image)
        if subtitle:
            self.title_label.setText(f"{self._base_title}  —  {subtitle}")
        elif image is not None:
            h, w = image.shape[:2]
            self.title_label.setText(f"{self._base_title}  ({w}×{h})")
        else:
            self.title_label.setText(f"{self._base_title}  (Trống)")

    def fit_to_view(self) -> None:
        self.view.fit_to_view()

    def reset_zoom_1to1(self) -> None:
        self.view.reset_zoom_1to1()

    def apply_synced_view(self, zoom_scale: float, cx_norm: float, cy_norm: float) -> None:
        self.view.apply_synced_view(zoom_scale, cx_norm, cy_norm)
