"""Capture actual screenshots of all 6 running PySide6 workspaces for QA and delivery report."""

from __future__ import annotations

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def capture_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    qss = PROJECT_ROOT / "app" / "resources" / "style.qss"
    if qss.exists():
        app.setStyleSheet(qss.read_text(encoding="utf-8"))

    win = MainWindow(project_root=PROJECT_ROOT)
    win.resize(1360, 840)
    win.show()
    app.processEvents()

    # Run real demo mode and wait for worker completion
    loop = QEventLoop()
    win.ws_enhancement.pipelineCompleted.connect(lambda _res: loop.quit())
    QTimer.singleShot(15000, loop.quit)
    win.launch_demo_mode()
    loop.exec()
    app.processEvents()

    # Also run live forward-hook shape probe on Architecture Explorer
    win.ws_architecture.spn_h.setValue(128)
    win.ws_architecture.spn_w.setValue(128)
    win.ws_architecture.run_live_shape_probe()
    app.processEvents()

    names = [
        "01_enhancement_workspace.png",
        "02_analysis_workspace.png",
        "03_architecture_explorer.png",
        "04_math_lab.png",
        "05_evaluation_workspace.png",
        "06_benchmark_workspace.png",
    ]
    for idx, fname in enumerate(names):
        win._switch_workspace(idx)
        app.processEvents()
        time.sleep(0.15)
        app.processEvents()
        pm = win.grab()
        pm.save(str(out_dir / fname))
        print(f"Saved {out_dir / fname}")

    win.close()


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (PROJECT_ROOT / "docs" / "screenshots")
    capture_all(target)
