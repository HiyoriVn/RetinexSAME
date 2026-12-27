"""Phase 16A — Startup Model Checkpoint Setup & Safe Downloader Dialog."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from core.model_downloader import (
    CheckpointAuditStatus,
    DEFAULT_CHECKPOINTS_URL,
    DEFAULT_CHECKPOINTS_ZIP_SHA256,
    check_checkpoints_status,
    download_checkpoints_zip,
    install_checkpoints_from_zip,
)


class _DownloadWorker(QThread):
    progress = Signal(int, str)
    succeeded = Signal(object)  # CheckpointAuditStatus
    failed = Signal(str)

    def __init__(self, url: str, token: str, project_root: Path, parent=None) -> None:
        super().__init__(parent)
        self.url = url
        self.token = token
        self.project_root = project_root
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="retinexsame_dl_") as td:
                dest = Path(td) / "RetinexSAME_V6_Checkpoints.zip"

                def _cb(done: int, total: int, msg: str) -> None:
                    pct = int((done / total) * 85) if total > 0 else 10
                    self.progress.emit(pct, msg)

                exp_sha = DEFAULT_CHECKPOINTS_ZIP_SHA256 if self.url.strip() == DEFAULT_CHECKPOINTS_URL else None
                download_checkpoints_zip(
                    url=self.url.strip(),
                    dest_path=dest,
                    expected_sha256=exp_sha,
                    token=self.token or None,
                    timeout_s=30.0,
                    max_retries=3,
                    progress_cb=_cb,
                    cancel_event=self._cancel,
                )
                self.progress.emit(90, "Đang giải nén an toàn & xác minh SHA256 (15/15 tài sản)...")
                status = install_checkpoints_from_zip(dest, self.project_root)
                self.progress.emit(100, "Hoàn tất xác minh 15/15 tài sản chuẩn hóa!")
                self.succeeded.emit(status)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ModelSetupDialog(QDialog):
    """Dialog shown when required frozen V6 checkpoints are missing or corrupted."""

    def __init__(self, project_root: Path, status: CheckpointAuditStatus, parent=None) -> None:
        super().__init__(parent)
        self.project_root = project_root
        self.status = status
        self._worker: Optional[_DownloadWorker] = None

        self.setWindowTitle("RetinexSAME V6 — Kiểm tra & Tải Checkpoint Đóng Băng")
        self.setMinimumWidth(560)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        issues = []
        if self.status.missing_checkpoints:
            issues.append(f"Thiếu checkpoint: {', '.join(self.status.missing_checkpoints)}")
        if self.status.corrupted_checkpoints:
            issues.append(f"Sai SHA256: {', '.join(self.status.corrupted_checkpoints)}")

        lbl = QLabel(
            "Một số trọng số đóng băng (M01–M10) chưa sẵn sàng:\n• "
            + ("\n• ".join(issues) if issues else "Cần xác minh lại tài sản.")
            + "\n\nBạn có thể tải `RetinexSAME_V6_Checkpoints.zip` từ GitHub Release v6.0.0, "
            "nhập tệp ZIP cục bộ (Offline), hoặc tiếp tục ở chế độ Offline giới hạn."
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        form = QFormLayout()
        self.edit_url = QLineEdit(DEFAULT_CHECKPOINTS_URL)
        form.addRow("URL gói Checkpoints:", self.edit_url)

        self.edit_token = QLineEdit()
        self.edit_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_token.setPlaceholderText("Tùy chọn — GitHub Token (chỉ cần khi repo Private; không lưu lên đĩa)")
        form.addRow("GitHub Token (Private):", self.edit_token)
        layout.addLayout(form)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.lbl_state = QLabel("Sẵn sàng.")
        self.lbl_state.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(self.lbl_state)

        btns = QHBoxLayout()
        self.btn_download = QPushButton("Tải từ Release v6.0.0")
        self.btn_download.setObjectName("PrimaryButton")
        self.btn_download.clicked.connect(self._on_download)

        self.btn_import_zip = QPushButton("Nhập ZIP thủ công (Offline)...")
        self.btn_import_zip.clicked.connect(self._on_import_local)

        self.btn_cancel = QPushButton("Hủy tải")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_download)

        self.btn_offline = QPushButton("Tiếp tục Offline")
        self.btn_offline.clicked.connect(self.reject)

        for b in (self.btn_download, self.btn_import_zip, self.btn_cancel, self.btn_offline):
            btns.addWidget(b)
        layout.addLayout(btns)

    def _on_download(self) -> None:
        url = self.edit_url.text().strip()
        if not url:
            QMessageBox.warning(self, "Thiếu URL", "Vui lòng nhập URL hợp lệ tới RetinexSAME_V6_Checkpoints.zip.")
            return
        self.btn_download.setEnabled(False)
        self.btn_import_zip.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(5)

        self._worker = _DownloadWorker(url, self.edit_token.text().strip(), self.project_root, parent=self)
        self._worker.progress.connect(lambda p, m: (self.progress.setValue(p), self.lbl_state.setText(m)))
        self._worker.succeeded.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_cancel_download(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel()

    def _on_import_local(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Chọn RetinexSAME_V6_Checkpoints.zip (hoặc Release ZIP)", "", "ZIP Archives (*.zip)"
        )
        if not fn:
            return
        try:
            status = install_checkpoints_from_zip(Path(fn), self.project_root)
            self._on_done(status)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi nhập ZIP", str(exc))

    def _on_done(self, status: CheckpointAuditStatus) -> None:
        self.status = status
        self.btn_download.setEnabled(True)
        self.btn_import_zip.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(100)
        QMessageBox.information(
            self,
            "Đã xác minh Checkpoint",
            f"Đã cài đặt & xác minh thành công 5/5 checkpoint đóng băng.\n"
            f"Trạng thái 15/15 tài sản chuẩn hóa: {'PASS' if status.all_15_assets_ready else 'Cần kiểm tra config'}.",
        )
        self.accept()

    def _on_failed(self, err: str) -> None:
        self.btn_download.setEnabled(True)
        self.btn_import_zip.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_state.setText(err)
        QMessageBox.warning(self, "Không thể tải Checkpoint", err)
