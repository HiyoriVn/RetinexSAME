"""Workspace 6 — Benchmark Comparison & Batch Evaluation (So sánh Benchmark)."""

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
from PySide6.QtGui import QColor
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
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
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
    """Imports historical CSV benchmarks, runs live batch evaluation, and plots Pareto fronts."""

    def __init__(self, pipeline: EnhancementPipeline, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self._records: List[Dict[str, Any]] = []
        self._batch_worker: Optional[BatchEvaluationWorker] = None
        self._build_ui()
        self._load_default_historical_csv()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        info = QLabel(
            "Quy tắc khoa học: Không trộn lẫn tập Validation (69 ảnh) và Test (100 ảnh) trên cùng biểu đồ. "
            "Kết quả lịch sử ([LỊCH SỬ]) luôn được phân biệt trực quan với kết quả tính trực tiếp ([TÍNH TRỰC TIẾP])."
        )
        info.setObjectName("InfoBanner")
        info.setWordWrap(True)
        layout.addWidget(info)

        # Toolbar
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

        bar.addSpacing(10)
        bar.addWidget(QLabel("Tập dữ liệu (Split):"))
        self.cmb_split = QComboBox()
        self.cmb_split.currentTextChanged.connect(self._refresh_view)
        bar.addWidget(self.cmb_split)

        bar.addWidget(QLabel("Lọc phương pháp:"))
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("VD: V4, SAME, CLAHE...")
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
        layout.addLayout(bar)

        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        layout.addWidget(self.batch_progress)

        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter, 1)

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
                    "Entropy": _safe_float(row.get("Entropy")),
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
            is_hist = rec.get("record_type") != "live_computed"
            badge = "[LỊCH SỬ / HISTORICAL]" if is_hist else "[TÍNH TRỰC TIẾP / LIVE]"
            bg = QColor("#1c2028") if is_hist else QColor("#122b22")
            vals = [
                rec["method"],
                rec["split"],
                str(rec["num_images"]),
                f"{rec['MLI']:.6f}" if rec["MLI"] is not None else "—",
                f"{rec['CI']:.6f}" if rec["CI"] is not None else "—",
                f"{rec['Entropy']:.6f}" if rec["Entropy"] is not None else "—",
                f"{rec['AG']:.6f}" if rec["AG"] is not None else "—",
                f"{rec['PSNR']:.4f}" if rec["PSNR"] is not None else "—",
                f"{rec['SSIM']:.4f}" if rec["SSIM"] is not None else "—",
                f"{rec['Z_Reference']:.6f}" if rec["Z_Reference"] is not None else "—",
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
            ax.set_xticklabels(methods, color="#e2e8f0", fontsize=8)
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
                        fontsize=8,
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
        # Pick available model (prefer V4 if checkpoint exists, else identity_passthrough)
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
