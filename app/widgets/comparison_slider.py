"""Interactive Before/After split comparison slider widget."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from app.widgets.image_viewer import numpy_to_qpixmap


class BeforeAfterSliderWidget(QWidget):
    """Displays two aligned images with an interactive draggable split curtain."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._before_pm: Optional[QPixmap] = None
        self._after_pm: Optional[QPixmap] = None
        self._before_label: str = "Ảnh gốc (Before)"
        self._after_label: str = "Ảnh tăng cường (After)"
        self._split_ratio: float = 0.5
        self._dragging: bool = False
        self.setMinimumHeight(260)
        self.setMouseTracking(True)

    def set_images(
        self,
        before_rgb: Optional[np.ndarray],
        after_rgb: Optional[np.ndarray],
        before_label: str = "Ảnh gốc (Before)",
        after_label: str = "Ảnh tăng cường (After)",
    ) -> None:
        self._before_pm = numpy_to_qpixmap(before_rgb) if before_rgb is not None else None
        self._after_pm = numpy_to_qpixmap(after_rgb) if after_rgb is not None else None
        self._before_label = before_label
        self._after_label = after_label
        self.update()

    def _compute_target_rect(self) -> QRect:
        pm = self._after_pm or self._before_pm
        if pm is None or pm.isNull():
            return self.rect()
        scaled = pm.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0f1216"))

        if self._before_pm is None and self._after_pm is None:
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Mở ảnh và chạy tăng cường để sử dụng thanh trượt so sánh Trước / Sau",
            )
            return

        target = self._compute_target_rect()
        split_x = target.left() + int(round(target.width() * self._split_ratio))

        if self._after_pm is not None:
            painter.drawPixmap(target, self._after_pm)

        if self._before_pm is not None:
            painter.save()
            painter.setClipRect(QRect(target.left(), target.top(), max(0, split_x - target.left()), target.height()))
            painter.drawPixmap(target, self._before_pm)
            painter.restore()

        # Draw split line & handle
        pen = QPen(QColor("#3b82f6"), 2)
        painter.setPen(pen)
        painter.drawLine(split_x, target.top(), split_x, target.bottom())

        cy = target.center().y()
        painter.setBrush(QColor("#1e3a5f"))
        painter.drawEllipse(split_x - 10, cy - 10, 20, 20)

        # Corner badges
        painter.setPen(QColor("#f8fafc"))
        painter.fillRect(target.left() + 8, target.top() + 8, 165, 22, QColor(15, 18, 22, 195))
        painter.drawText(target.left() + 14, target.top() + 23, self._before_label)

        painter.fillRect(target.right() - 185, target.top() + 8, 177, 22, QColor(15, 18, 22, 195))
        painter.drawText(target.right() - 179, target.top() + 23, self._after_label)

    def _update_split_from_x(self, x: float) -> None:
        target = self._compute_target_rect()
        if target.width() <= 0:
            return
        ratio = (x - target.left()) / float(target.width())
        self._split_ratio = float(np.clip(ratio, 0.0, 1.0))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._update_split_from_x(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._update_split_from_x(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
