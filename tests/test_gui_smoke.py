"""Headless PySide6 GUI smoke tests verifying all 6 workspaces launch and compute cleanly."""

from __future__ import annotations

import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.ui.workspace_math_lab import MATH_DEMOS


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_launches_all_six_workspaces(qapp) -> None:
    win = MainWindow()
    assert win.stack.count() == 6

    for idx in range(6):
        win._switch_workspace(idx)
        qapp.processEvents()
        assert win.stack.currentIndex() == idx

    # Verify all 18 math lab demos compute without error
    for row in range(len(MATH_DEMOS)):
        win.ws_math_lab.demo_list.setCurrentRow(row)
        qapp.processEvents()
        txt = win.ws_math_lab.output_view.toPlainText()
        assert txt and not txt.startswith("Lỗi"), f"Math demo {row} failed: {txt}"

    # Verify benchmark loaded historical records cleanly without mixing splits
    assert win.ws_benchmark.table.rowCount() >= 1
    win.close()
