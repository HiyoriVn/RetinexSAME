"""Entry point for Low-Light Image Enhancement Studio desktop application."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.ui.model_setup_dialog import ModelSetupDialog
from core.model_downloader import check_checkpoints_status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RetinexSAME V6 — Low-Light Image Enhancement Research Software")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Automatically load local demo sample and run enhancement on startup.",
    )
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Skip automatic startup checkpoint verification dialog.",
    )
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("RetinexSAME V6")

    project_root = Path(__file__).resolve().parent.parent
    qss_path = project_root / "app" / "resources" / "style.qss"
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    if not args.skip_model_check:
        try:
            ckpt_status = check_checkpoints_status(project_root)
            if not ckpt_status.all_checkpoints_ready:
                dlg = ModelSetupDialog(project_root=project_root, status=ckpt_status)
                dlg.exec()
        except Exception:
            pass

    win = MainWindow(project_root=project_root)
    win.show()

    if args.demo:
        win.launch_demo_mode()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
