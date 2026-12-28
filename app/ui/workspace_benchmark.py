"""Workspace 6 — Research Benchmark Dashboard (Saved Kaggle V6 Results & Live Batch Evaluation)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.controllers.worker import BatchEvaluationWorker
from core.pipeline import EnhancementPipeline
from core.visualization import compute_pareto_front


COLUMNS = [
    "method",
    "split",
    "num_images",
    "MLI",
    "CI",
    "Entropy",
    "AG",
    "PSNR",
    "SSIM",
    "Z_Reference",
    "record_type",
]


def _safe_float(v: Any) -> Optional[float]:
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


class BenchmarkWorkspace(QWidget):
    """Displays saved Kaggle Final Benchmark V6 CSVs/figures, Pareto charts, and live batch evaluation."""

    def __init__(self, pipeline: EnhancementPipeline, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.final_benchmark_dir = self.pipeline.project_root / "research" / "final_benchmark"
        self._records: List[Dict[str, Any]] = []
        self._batch_worker: Optional[BatchEvaluationWorker] = None
        self._build_ui()
        self._load_saved_v6_benchmark()
        self._load_default_historical_csv()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        info = QLabel(
            "KẾT QUẢ BENCHMARK KAGGLE ĐÃ LƯU (không phải suy luận local): "
            "LOL-v2 Real (Train=620, Validation=69 [690 evals, 10/10 PASS], Test=100 [1.000 evals]). "
            "Không trộn lẫn Validation và Test trên cùng biểu đồ. Z-Reference theo ma trận tham chiếu cố định "
            "(chưa xác nhận leaderboard chính thức); tăng Z không đồng nghĩa cải thiện tuyệt đối chất lượng ảnh."
        )
        info.setObjectName("InfoBanner")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.sub_tabs = QTabWidget()
        layout.addWidget(self.sub_tabs, 1)

        # ---- Sub-tab 1: Summary Table + Pareto Charts + Live Batch ----
        tab_main = QWidget()
        m_layout = QVBoxLayout(tab_main)
        m_layout.setContentsMargins(4, 4, 4, 4)
        m_layout.setSpacing(6)

        bar = QHBoxLayout()
        self.btn_import_csv = QPushButton("Nhập CSV Benchmark...")
        self.btn_import_csv.clicked.connect(self._on_import_csv)
        bar.addWidget(self.btn_import_csv)

        self.btn_batch = QPushButton("Đánh giá hàng loạt thư mục ảnh...")
        self.btn_batch.setObjectName("PrimaryButton")
        self.btn_batch.clicked.connect(self._on_run_batch)
        bar.addWidget(self.btn_batch)

        self.btn_export_csv = QPushButton("Xuất bảng CSV + Metadata...")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        bar.addWidget(self.btn_export_csv)

        bar.addSpacing(8)
        bar.addWidget(QLabel("Split:"))
        self.cmb_split = QComboBox()
        self.cmb_split.currentTextChanged.connect(self._refresh_view)
        bar.addWidget(self.cmb_split)

        bar.addWidget(QLabel("Lọc:"))
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("VD: M05, SAME, E/250...")
        self.edit_filter.textChanged.connect(self._refresh_view)
        bar.addWidget(self.edit_filter)

        bar.addWidget(QLabel("Biểu đồ:"))
        self.cmb_chart = QComboBox()
        self.cmb_chart.addItems(
            [
                "So sánh chỉ số (Bar)",
                "Z-Reference vs PSNR (Pareto)",
                "Z-Reference vs SSIM (Pareto)",
            ]
        )
        self.cmb_chart.currentIndexChanged.connect(self._refresh_chart)
        bar.addWidget(self.cmb_chart)
        m_layout.addLayout(bar)

        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        m_layout.addWidget(self.batch_progress)

        splitter = QSplitter(Qt.Orientation.Vertical)
        m_layout.addWidget(splitter, 1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(
            ["Phương pháp", "Split", "Số ảnh", "MLI", "CI", "Entropy", "AG", "PSNR", "SSIM", "Z-Ref", "Nguồn dữ liệu"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSortingEnabled(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        splitter.addWidget(self.table)

        self.fig = Figure(figsize=(8.0, 3.6), dpi=100)
        self.fig.patch.set_facecolor("#16191f")
        self.chart_canvas = FigureCanvas(self.fig)
        splitter.addWidget(self.chart_canvas)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        self.sub_tabs.addTab(tab_main, "1. Tổng hợp Benchmark & Biên Pareto")

        # ---- Sub-tab 2: Raw Saved Kaggle CSV Explorer ----
        tab_csv = QWidget()
        c_layout = QVBoxLayout(tab_csv)
        c_layout.setContentsMargins(4, 4, 4, 4)
        csv_bar = QHBoxLayout()
        csv_bar.addWidget(QLabel("Tệp CSV Kaggle đã lưu:"))
        self.cmb_kaggle_csv = QComboBox()
        self.cmb_kaggle_csv.currentIndexChanged.connect(self._load_selected_kaggle_csv)
        csv_bar.addWidget(self.cmb_kaggle_csv, 1)
        self.lbl_csv_rows = QLabel("")
        self.lbl_csv_rows.setStyleSheet("color: #94a3b8; font-size: 11px;")
        csv_bar.addWidget(self.lbl_csv_rows)
        c_layout.addLayout(csv_bar)

        self.tbl_kaggle_raw = QTableWidget(0, 0)
        self.tbl_kaggle_raw.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        c_layout.addWidget(self.tbl_kaggle_raw, 1)
        self.sub_tabs.addTab(tab_csv, "2. Chi tiết CSV Kaggle (Bootstrap / Validation / Per-Image)")

        # ---- Sub-tab 3: Saved Kaggle Figures Gallery ----
        tab_fig = QWidget()
        f_layout = QVBoxLayout(tab_fig)
        f_layout.setContentsMargins(4, 4, 4, 4)
        fig_bar = QHBoxLayout()
        fig_bar.addWidget(QLabel("Biểu đồ / Hình ảnh Kaggle đã lưu (figures/):"))
        self.cmb_figure = QComboBox()
        self.cmb_figure.currentIndexChanged.connect(self._load_selected_figure)
        fig_bar.addWidget(self.cmb_figure, 1)
        f_layout.addLayout(fig_bar)

        self.fig_scroll = QScrollArea()
        self.fig_scroll.setWidgetResizable(True)
        self.lbl_figure_img = QLabel("Không tìm thấy hình ảnh trong research/final_benchmark/figures/.")
        self.lbl_figure_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fig_scroll.setWidget(self.lbl_figure_img)
        f_layout.addWidget(self.fig_scroll, 1)
        self.sub_tabs.addTab(tab_fig, "3. Thư viện Hình ảnh Benchmark (figures/)")

    def _load_saved_v6_benchmark(self) -> None:
        """Load all saved Kaggle V6 Final Benchmark CSVs dynamically from disk (zero hardcoding)."""
        final_csv = self.final_benchmark_dir / "FINAL_RESULTS.csv"
        if final_csv.exists():
            with final_csv.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    mid = row.get("id", "").strip()
                    mname = row.get("method", "").strip()
                    label = f"{mid} {mname}".strip()
                    # Test split (100 images)
                    self._records.append(
                        {
                            "method": label,
                            "split": "kaggle_v6_test_100",
                            "num_images": "100",
                            "MLI": _safe_float(row.get("MLI")),
                            "CI": _safe_float(row.get("CI")),
                            "Entropy": _safe_float(row.get("E") or row.get("Entropy")),
                            "AG": _safe_float(row.get("AG")),
                            "PSNR": _safe_float(row.get("PSNR")),
                            "SSIM": _safe_float(row.get("SSIM")),
                            "Z_Reference": _safe_float(row.get("Z")),
                            "record_type": "kaggle_saved",
                            "notes": "Saved Kaggle Final Benchmark V6 (Test 100)",
                        }
                    )
                    # Validation split (69 images) — strictly separated
                    self._records.append(
                        {
                            "method": label,
                            "split": "kaggle_v6_val_69",
                            "num_images": "69",
                            "MLI": None,
                            "CI": None,
                            "Entropy": None,
                            "AG": None,
                            "PSNR": _safe_float(row.get("val_PSNR")),
                            "SSIM": _safe_float(row.get("val_SSIM")),
                            "Z_Reference": _safe_float(row.get("val_Z")),
                            "record_type": "kaggle_saved",
                            "notes": "Saved Kaggle Final Benchmark V6 (Validation 69)",
                        }
                    )

        # Populate Sub-tab 2 CSV dropdown
        csv_order = [
            "FINAL_RESULTS.csv",
            "candidate_registry.csv",
            "validation_regression_summary.csv",
            "paired_bootstrap.csv",
            "pareto.csv",
            "runtime_summary.csv",
            "test_metrics_per_image.csv",
        ]
        self.cmb_kaggle_csv.blockSignals(True)
        self.cmb_kaggle_csv.clear()
        for fname in csv_order:
            p = self.final_benchmark_dir / fname
            if p.exists():
                self.cmb_kaggle_csv.addItem(f"[KAGGLE ĐÃ LƯU] {fname}", userData=str(p))
        self.cmb_kaggle_csv.blockSignals(False)
        if self.cmb_kaggle_csv.count() > 0:
            self._load_selected_kaggle_csv()

        # Populate Sub-tab 3 figures dropdown
        fig_dir = self.final_benchmark_dir / "figures"
        self.cmb_figure.blockSignals(True)
        self.cmb_figure.clear()
        if fig_dir.exists():
            for p in sorted(fig_dir.glob("*.png")):
                self.cmb_figure.addItem(f"[KAGGLE ĐÃ LƯU] {p.name}", userData=str(p))
        self.cmb_figure.blockSignals(False)
        if self.cmb_figure.count() > 0:
            self._load_selected_figure()

        self._update_split_combo()
        if "kaggle_v6_test_100" in [self.cmb_split.itemText(i) for i in range(self.cmb_split.count())]:
            self.cmb_split.setCurrentText("kaggle_v6_test_100")
        self._refresh_view()

    def _load_selected_kaggle_csv(self) -> None:
        path_str = self.cmb_kaggle_csv.currentData()
        if not path_str:
            return
        p = Path(path_str)
        if not p.exists():
            return
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = list(csv.reader(f))
        if not reader:
            return
        headers = reader[0]
        rows = reader[1:]
        self.tbl_kaggle_raw.setColumnCount(len(headers))
        self.tbl_kaggle_raw.setHorizontalHeaderLabels(headers)
        self.tbl_kaggle_raw.setRowCount(len(rows))
        for r_idx, r_vals in enumerate(rows):
            for c_idx, val in enumerate(r_vals):
                self.tbl_kaggle_raw.setItem(r_idx, c_idx, QTableWidgetItem(val))
        self.tbl_kaggle_raw.resizeColumnsToContents()
        self.lbl_csv_rows.setText(f"Nguồn: {p.name} ({len(rows)} dòng — dữ liệu Kaggle đã lưu)")

    def _load_selected_figure(self) -> None:
        path_str = self.cmb_figure.currentData()
        if not path_str:
            return
        p = Path(path_str)
        if not p.exists():
            return
        pix = QPixmap(str(p))
        if not pix.isNull():
            if pix.width() > 1100:
                pix = pix.scaledToWidth(1100, Qt.TransformationMode.SmoothTransformation)
            self.lbl_figure_img.setPixmap(pix)

    def _load_default_historical_csv(self) -> None:
        default_csv = (
            self.pipeline.project_root
            / "research"
            / "manifests"
            / "historical_reference_results.csv"
        )
        if default_csv.exists():
            self.import_csv(default_csv, default_record_type="historical")

    def import_csv(self, path: str | Path, default_record_type: str = "historical") -> int:
        p = Path(path)
        added = 0
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row or not row.get("method"):
                    continue
                rec = {
                    "method": row.get("method", "").strip(),
                    "split": row.get("split", "unspecified").strip(),
                    "num_images": row.get("num_images", ""),
                    "MLI": _safe_float(row.get("MLI")),
                    "CI": _safe_float(row.get("CI")),
                    "Entropy": _safe_float(row.get("Entropy") or row.get("E")),
                    "AG": _safe_float(row.get("AG")),
                    "PSNR": _safe_float(row.get("PSNR")),
                    "SSIM": _safe_float(row.get("SSIM")),
                    "Z_Reference": _safe_float(row.get("Z_Reference") or row.get("Z")),
                    "record_type": row.get("record_type", default_record_type).strip() or default_record_type,
                    "notes": row.get("notes", ""),
                }
                self._records.append(rec)
                added += 1
        self._update_split_combo()
        self._refresh_view()
        return added

    def _update_split_combo(self) -> None:
        current = self.cmb_split.currentText()
        splits = sorted({r["split"] for r in self._records})
        self.cmb_split.blockSignals(True)
        self.cmb_split.clear()
        for sp in splits:
            self.cmb_split.addItem(sp)
        if current in splits:
            self.cmb_split.setCurrentText(current)
        elif "kaggle_v6_test_100" in splits:
            self.cmb_split.setCurrentText("kaggle_v6_test_100")
        elif splits:
            self.cmb_split.setCurrentIndex(0)
        self.cmb_split.blockSignals(False)

    def _filtered_records(self) -> List[Dict[str, Any]]:
        selected_split = self.cmb_split.currentText()
        query = self.edit_filter.text().strip().lower()
        out = []
        for r in self._records:
            if selected_split and r["split"] != selected_split:
                continue
            if query and query not in r["method"].lower():
                continue
            out.append(r)
        return out

    def _refresh_view(self) -> None:
        rows = self._filtered_records()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for r_idx, rec in enumerate(rows):
            rtype = rec.get("record_type", "historical")
            if rtype == "live_computed":
                badge = "[TÍNH TRỰC TIẾP / LIVE]"
                bg = QColor("#122b22")
            elif rtype == "kaggle_saved":
                badge = "[KAGGLE BENCHMARK ĐÃ LƯU]"
                bg = QColor("#1b2232")
            else:
                badge = "[LỊCH SỬ / HISTORICAL]"
                bg = QColor("#1c2028")
            vals = [
                rec["method"],
                rec["split"],
                str(rec["num_images"]),
                f"{rec['MLI']:.6f}" if rec["MLI"] is not None else "N/A",
                f"{rec['CI']:.6f}" if rec["CI"] is not None else "N/A",
                f"{rec['Entropy']:.6f}" if rec["Entropy"] is not None else "N/A",
                f"{rec['AG']:.6f}" if rec["AG"] is not None else "N/A",
                f"{rec['PSNR']:.4f}" if rec["PSNR"] is not None else "N/A",
                f"{rec['SSIM']:.4f}" if rec["SSIM"] is not None else "N/A",
                f"{rec['Z_Reference']:.6f}" if rec["Z_Reference"] is not None else "N/A",
                badge,
            ]
            for c_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setBackground(bg)
                if 2 <= c_idx <= 9:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r_idx, c_idx, item)
        self.table.setSortingEnabled(True)
        self._refresh_chart()

    def _refresh_chart(self) -> None:
        rows = self._filtered_records()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#12151a")
        split_lbl = self.cmb_split.currentText() or "N/A"
        mode = self.cmb_chart.currentIndex()

        if not rows:
            ax.text(0.5, 0.5, "Không có dữ liệu cho bộ lọc hiện tại.", color="#94a3b8", ha="center", va="center")
            self.chart_canvas.draw()
            return

        if mode == 0:
            methods = [r["method"] for r in rows]
            x = np.arange(len(methods))
            w = 0.2
            for offset, (key, color) in enumerate(
                [("MLI", "#38bdf8"), ("CI", "#a78bfa"), ("AG", "#fbbf24"), ("Z_Reference", "#22c55e")]
            ):
                vals = [r[key] if r[key] is not None else 0.0 for r in rows]
                ax.bar(x + (offset - 1.5) * w, vals, width=w, label=key, color=color)
            ax.set_xticks(x)
            ax.set_xticklabels(methods, color="#e2e8f0", fontsize=7, rotation=20)
            ax.set_title(f"So sánh chỉ số trên tập [{split_lbl}]", color="#e2e8f0", fontsize=10)
            ax.legend(facecolor="#1c2028", edgecolor="#2c3340", labelcolor="#e2e8f0", fontsize=8)
        else:
            y_key = "PSNR" if mode == 1 else "SSIM"
            valid = [r for r in rows if r["Z_Reference"] is not None and r[y_key] is not None]
            if not valid:
                ax.text(
                    0.5, 0.5, f"Thiếu dữ liệu Z-Reference hoặc {y_key} trên tập [{split_lbl}].",
                    color="#94a3b8", ha="center", va="center",
                )
            else:
                pts = [(r["Z_Reference"], r[y_key]) for r in valid]
                for r in valid:
                    is_live = r.get("record_type") == "live_computed"
                    ax.scatter(
                        r["Z_Reference"],
                        r[y_key],
                        s=65,
                        marker="^" if is_live else "o",
                        color="#22c55e" if is_live else "#38bdf8",
                    )
                    ax.annotate(
                        r["method"],
                        (r["Z_Reference"], r[y_key]),
                        xytext=(6, 4),
                        textcoords="offset points",
                        color="#e2e8f0",
                        fontsize=7,
                    )
                pareto_idx = compute_pareto_front(pts)
                if len(pareto_idx) >= 1:
                    px = [pts[i][0] for i in pareto_idx]
                    py = [pts[i][1] for i in pareto_idx]
                    ax.plot(px, py, linestyle="--", color="#f59e0b", linewidth=1.6, label="Biên Pareto")
                ax.set_xlabel("Z-Reference", color="#cbd5e1", fontsize=9)
                ax.set_ylabel(y_key, color="#cbd5e1", fontsize=9)
                ax.set_title(f"Biểu đồ Z-Reference vs {y_key} — Tập [{split_lbl}]", color="#e2e8f0", fontsize=10)
                ax.legend(facecolor="#1c2028", edgecolor="#2c3340", labelcolor="#e2e8f0", fontsize=8)

        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(True, color="#252b36", linestyle="--", linewidth=0.6)
        self.fig.tight_layout()
        self.chart_canvas.draw()

    def _on_import_csv(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(self, "Nhập tệp CSV Benchmark", "", "CSV Files (*.csv)")
        if fn:
            try:
                count = self.import_csv(fn, default_record_type="historical")
                QMessageBox.information(self, "Đã nhập CSV", f"Đã nạp {count} bản ghi từ {Path(fn).name}.")
            except Exception as exc:
                QMessageBox.critical(self, "Lỗi nhập CSV", str(exc))

    def _on_run_batch(self) -> None:
        low_dir = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh thiếu sáng (Low)")
        if not low_dir:
            return
        gt_dir = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục Ground Truth (Nhấn Cancel nếu không có GT)"
        )
        model_id = self.pipeline.model_registry.default_model_id
        ok, _ = self.pipeline.model_registry.check_availability(model_id)
        if not ok:
            model_id = "identity_passthrough"

        self.batch_progress.setVisible(True)
        self.batch_progress.setValue(0)
        self.btn_batch.setEnabled(False)

        same_ok, _ = self.pipeline.algorithm_registry.check_availability("same_d04")
        algo_id = "same_d04" if same_ok else "same_reference_prototype"

        self._batch_worker = BatchEvaluationWorker(
            pipeline=self.pipeline,
            low_dir=Path(low_dir),
            gt_dir=Path(gt_dir) if gt_dir else None,
            model_id=model_id,
            algorithm_id=algo_id,
            algorithm_params=None,
            device_preference="auto",
            split_name=f"live:{Path(low_dir).name}",
            parent=self,
        )
        self._batch_worker.progress.connect(lambda p, m: self.batch_progress.setValue(p))
        self._batch_worker.finished_batch.connect(self._on_batch_done)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.start()

    def _on_batch_done(self, payload: Dict[str, Any]) -> None:
        self.batch_progress.setVisible(False)
        self.btn_batch.setEnabled(True)
        summary = payload["summary"]
        self._records.append(summary)
        self._update_split_combo()
        self.cmb_split.setCurrentText(summary["split"])
        self._refresh_view()
        QMessageBox.information(
            self,
            "Hoàn tất đánh giá hàng loạt",
            f"Đã đánh giá {summary['num_images']} ảnh ({summary['method']}).",
        )

    def _on_batch_failed(self, err: str) -> None:
        self.batch_progress.setVisible(False)
        self.btn_batch.setEnabled(True)
        QMessageBox.critical(self, "Lỗi đánh giá hàng loạt", err)

    def _on_export_csv(self) -> None:
        rows = self._filtered_records()
        if not rows:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Xuất bảng Benchmark", "benchmark_export.csv", "CSV (*.csv)")
        if not fn:
            return
        out_path = Path(fn)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in COLUMNS})
        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps(
                {"split": self.cmb_split.currentText(), "count": len(rows), "records": rows},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        QMessageBox.information(
            self,
            "Đã xuất Benchmark",
            f"Đã lưu CSV tại:\n{out_path}\nvà metadata tại:\n{meta_path}",
        )
