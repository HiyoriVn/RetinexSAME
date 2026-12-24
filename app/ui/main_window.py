"""Main desktop application window unifying all 6 workspaces and Demo Mode."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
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
from app.ui.workspace_enhancement import EnhancementWorkspace
from app.ui.workspace_evaluation import EvaluationWorkspace
from app.ui.workspace_math_lab import MathLabWorkspace
from core.device_manager import DeviceManager
from core.pipeline import EnhancementPipeline, PipelineResult


class MainWindow(QMainWindow):
    """Top-level Low-Light Image Enhancement Studio window."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        super().__init__()
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.pipeline = EnhancementPipeline(project_root=self.project_root)

        self.setWindowTitle("Low-Light Image Enhancement Studio — Retinexformer & SAME V2.1")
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

        lbl_title = QLabel("Low-Light Studio")
        lbl_title.setObjectName("AppTitle")
        side_layout.addWidget(lbl_title)

        lbl_sub = QLabel("Retinexformer + SAME V2.1 D04\nDigital Image Processing")
        lbl_sub.setObjectName("AppSubtitle")
        side_layout.addWidget(lbl_sub)

        nav_items = [
            "1. Tăng cường ảnh",
            "2. Phân tích thuật toán",
            "3. Khám phá kiến trúc",
            "4. Phòng thí nghiệm toán",
            "5. Đánh giá định lượng",
            "6. So sánh Benchmark",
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

        side_layout.addStretch(1)

        # Environment status footer in sidebar
        dev = DeviceManager.resolve_device("auto")
        v4_ok, _ = self.pipeline.model_registry.check_availability("retinexformer_v4")
        v4_txt = "V4_best_z.pth: Sẵn sàng" if v4_ok else "V4_best_z.pth: Thiếu file"
        lbl_env = QLabel(f"Thiết bị: {dev.type.upper()}\n{v4_txt}\nChế độ: Offline")
        lbl_env.setStyleSheet("color: #64748b; font-size: 11px; padding: 6px 4px;")
        side_layout.addWidget(lbl_env)

        main_layout.addWidget(sidebar)

        # Workspace stack
        self.stack = QStackedWidget()
        self.ws_enhancement = EnhancementWorkspace(self.pipeline)
        self.ws_analysis = AnalysisWorkspace()
        self.ws_architecture = ArchitectureWorkspace()
        self.ws_math_lab = MathLabWorkspace()
        self.ws_evaluation = EvaluationWorkspace()
        self.ws_benchmark = BenchmarkWorkspace(self.pipeline)

        self.ws_enhancement.pipelineCompleted.connect(self._on_pipeline_completed)

        self.stack.addWidget(self.ws_enhancement)
        self.stack.addWidget(self.ws_analysis)
        self.stack.addWidget(self.ws_architecture)
        self.stack.addWidget(self.ws_math_lab)
        self.stack.addWidget(self.ws_evaluation)
        self.stack.addWidget(self.ws_benchmark)

        main_layout.addWidget(self.stack, 1)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(
            f"Sẵn sàng | {DeviceManager.describe_device(dev)} | "
            + ("Đã phát hiện V4_best_z.pth" if v4_ok else "Thiếu V4_best_z.pth — hỗ trợ Identity + SAME hoặc Kiểm chứng kiến trúc")
        )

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
