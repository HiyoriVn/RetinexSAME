"""Main desktop application window unifying all 6 workspaces and Demo Mode."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.ui.workspace_analysis import AnalysisWorkspace
from app.ui.workspace_architecture import ArchitectureWorkspace
from app.ui.workspace_benchmark import BenchmarkWorkspace
from app.ui.workspace_compare import CompareBatchWorkspace
from app.ui.workspace_enhancement import EnhancementWorkspace
from app.ui.workspace_evaluation import EvaluationWorkspace
from app.ui.workspace_math_lab import MathLabWorkspace
from app.ui.model_setup_dialog import ModelSetupDialog
from core.bundle_importer import import_kaggle_bundle
from core.device_manager import DeviceManager
from core.model_downloader import check_checkpoints_status
from core.pipeline import EnhancementPipeline, PipelineResult
from core.v6_engine import V6InferenceEngine


class MainWindow(QMainWindow):
    """Top-level Low-Light Image Enhancement Studio window."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        super().__init__()
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.pipeline = EnhancementPipeline(project_root=self.project_root)
        self.v6_engine = V6InferenceEngine(project_root=self.project_root)

        self.setWindowTitle("RetinexSAME — Retinexformer V6 Research Software")
        self.resize(1380, 860)
        self.setMinimumSize(1080, 680)

        self._nav_buttons: List[QPushButton] = []
        self._build_ui()
        self._switch_workspace(0)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left navigation sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(235)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(10, 12, 10, 12)
        side_layout.setSpacing(6)

        lbl_title = QLabel("RetinexSAME V6")
        lbl_title.setObjectName("AppTitle")
        side_layout.addWidget(lbl_title)

        lbl_sub = QLabel("Retinexformer V4 + SAME V2.1\nFinal Benchmark V6 (M01–M10)")
        lbl_sub.setObjectName("AppSubtitle")
        side_layout.addWidget(lbl_sub)

        nav_items = [
            "1. Tăng cường ảnh (V6)",
            "2. Phân tích thuật toán",
            "3. Khám phá kiến trúc",
            "4. Phòng thí nghiệm toán",
            "5. Đánh giá định lượng",
            "6. Research Benchmark",
            "7. So sánh V6 & Hàng loạt",
        ]
        for idx, text in enumerate(nav_items):
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.clicked.connect(lambda checked=False, i=idx: self._switch_workspace(i))
            side_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        side_layout.addSpacing(12)
        self.btn_demo = QPushButton("Chạy Chế độ Demo")
        self.btn_demo.setObjectName("PrimaryButton")
        self.btn_demo.clicked.connect(self.launch_demo_mode)
        side_layout.addWidget(self.btn_demo)

        self.btn_import_bundle = QPushButton("Nhập gói Kaggle (.zip)...")
        self.btn_import_bundle.clicked.connect(self.import_kaggle_bundle_dialog)
        side_layout.addWidget(self.btn_import_bundle)

        self.btn_model_setup = QPushButton("Kiểm tra / Tải Checkpoint V6...")
        self.btn_model_setup.clicked.connect(self.open_model_setup_dialog)
        side_layout.addWidget(self.btn_model_setup)

        side_layout.addStretch(1)

        # Environment status footer in sidebar
        dev = DeviceManager.resolve_device("auto")
        self.lbl_env = QLabel("")
        self.lbl_env.setStyleSheet("color: #64748b; font-size: 11px; padding: 6px 4px;")
        side_layout.addWidget(self.lbl_env)

        main_layout.addWidget(sidebar)

        # Workspace stack
        self.stack = QStackedWidget()
        self.ws_enhancement = EnhancementWorkspace(self.pipeline, v6_engine=self.v6_engine)
        self.ws_analysis = AnalysisWorkspace()
        self.ws_architecture = ArchitectureWorkspace()
        self.ws_math_lab = MathLabWorkspace()
        self.ws_evaluation = EvaluationWorkspace()
        self.ws_benchmark = BenchmarkWorkspace(self.pipeline)
        self.ws_compare = CompareBatchWorkspace(self.v6_engine)

        self.ws_enhancement.pipelineCompleted.connect(self._on_pipeline_completed)

        self.stack.addWidget(self.ws_enhancement)
        self.stack.addWidget(self.ws_analysis)
        self.stack.addWidget(self.ws_architecture)
        self.stack.addWidget(self.ws_math_lab)
        self.stack.addWidget(self.ws_evaluation)
        self.stack.addWidget(self.ws_benchmark)
        self.stack.addWidget(self.ws_compare)

        main_layout.addWidget(self.stack, 1)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._refresh_env_status(dev)

    def _refresh_env_status(self, dev=None) -> None:
        if dev is None:
            dev = DeviceManager.resolve_device("auto")
        v4_ok, _ = self.pipeline.model_registry.check_availability("retinexformer_v4")
        same_ok, _ = self.pipeline.algorithm_registry.check_availability("same_d04")
        v6_ok, _ = self.v6_engine.check_assets_ready()
        v4_txt = "V4_best_z.pth: Sẵn sàng" if v4_ok else "V4_best_z.pth: Thiếu file"
        same_txt = "SAME D04: Chính thức" if same_ok else "SAME D04: Chưa nạp"
        v6_txt = "V6 (M01–M10): Sẵn sàng" if v6_ok else "V6 (M01–M10): Thiếu tài sản"
        self.lbl_env.setText(f"Thiết bị: {dev.type.upper()}\n{v4_txt}\n{same_txt}\n{v6_txt}")
        self.status_bar.showMessage(
            f"Sẵn sàng | {DeviceManager.describe_device(dev)} | {v4_txt} | {v6_txt}"
        )

    def import_kaggle_bundle_dialog(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "Chọn gói triển khai từ Kaggle (.zip)", "", "ZIP Archives (*.zip)"
        )
        if not fn:
            return
        report = import_kaggle_bundle(fn, project_root=self.project_root, strict_sha256=True)
        if not report.ok:
            QMessageBox.critical(
                self,
                "Lỗi xác minh gói Kaggle",
                "Không thể nhập gói tài sản do lỗi bảo mật hoặc sai lệch SHA256:\n• "
                + "\n• ".join(report.errors),
            )
            return

        # Reload workspace availability & import any staged benchmark CSVs
        self.ws_enhancement._populate_controls()
        for csv_rel in report.benchmark_csvs:
            csv_path = self.project_root / csv_rel
            if csv_path.exists():
                self.ws_benchmark.import_csv(csv_path, default_record_type="historical")
        self._refresh_env_status()

        summary_lines = [
            f"Đã trích xuất an toàn: {report.extracted_file_count} tệp",
            f"Trạng thái SHA256 V4_best_z.pth: {report.v4_sha256_status}",
            f"Số tệp đã nạp: {len(report.staged_files)}",
        ]
        if report.warnings:
            summary_lines.append("Cảnh báo:\n• " + "\n• ".join(report.warnings))
        QMessageBox.information(self, "Đã nhập gói Kaggle", "\n".join(summary_lines))

    def open_model_setup_dialog(self) -> None:
        status = check_checkpoints_status(self.project_root)
        if status.all_checkpoints_ready and status.all_15_assets_ready:
            QMessageBox.information(
                self,
                "Checkpoint V6 sẵn sàng",
                "Đủ 5/5 checkpoint đóng băng (V4, B/500, C/500, D/500, E/250) và 15/15 tài sản chuẩn hóa đều khớp SHA256. Không cần tải lại.",
            )
            return
        dlg = ModelSetupDialog(project_root=self.project_root, status=status, parent=self)
        if dlg.exec():
            self.ws_enhancement._populate_controls()
            self._refresh_env_status()

    def _switch_workspace(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_pipeline_completed(self, result: PipelineResult) -> None:
        self.ws_analysis.update_from_result(result)
        self.ws_architecture.update_hook_shapes(result)
        self.ws_evaluation.update_from_result(result)
        self.ws_compare.set_shared_input(result.original_rgb, result.ground_truth_rgb)
        self.status_bar.showMessage(
            f"Hoàn tất: {result.model_id} + {result.algorithm_id} | "
            f"{result.total_ms:.1f} ms | {result.device_str}"
        )

    def launch_demo_mode(self) -> None:
        """Load bundled offline demo sample + GT and execute real live enhancement."""
        low_sample = self.project_root / "samples" / "low" / "scene_01_low.png"
        gt_sample = self.project_root / "samples" / "gt" / "scene_01_gt.png"
        if not low_sample.exists():
            QMessageBox.warning(
                self,
                "Thiếu ảnh mẫu Demo",
                f"Không tìm thấy {low_sample}. Hãy chạy `python samples/generate_samples.py`.",
            )
            return

        self._switch_workspace(0)
        self.ws_enhancement.load_input_path(low_sample, gt_path=gt_sample if gt_sample.exists() else None)

        v4_ok, _ = self.pipeline.model_registry.check_availability("retinexformer_v4")
        same_ok, _ = self.pipeline.algorithm_registry.check_availability("same_d04")
        chosen_model = "retinexformer_v4" if v4_ok else "identity_passthrough"
        chosen_algo = "same_d04" if same_ok else "same_reference_prototype"

        self.ws_enhancement.select_model_and_algorithm(chosen_model, chosen_algo)
        if not v4_ok or not same_ok:
            self.status_bar.showMessage(
                f"Chế độ Demo: Thiếu tài sản Kaggle -> chạy trực tiếp {chosen_model} + {chosen_algo} (không giả lập V4/SAME chính thức)."
            )

        self.ws_enhancement.run_enhancement()
