"""Background QThread workers for non-blocking inference and batch dataset evaluation."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from core.image_io import load_image_rgb_float
from core.pipeline import EnhancementPipeline, PipelineResult


class PipelineWorker(QThread):
    """Runs EnhancementPipeline asynchronously off the GUI thread."""

    progress = Signal(int, str)
    finished_result = Signal(object)  # PipelineResult
    failed = Signal(str)
    cancelled = Signal(str)

    def __init__(
        self,
        pipeline: EnhancementPipeline,
        image_rgb: np.ndarray,
        model_id: str,
        algorithm_id: str,
        algorithm_params: Optional[Dict[str, Any]] = None,
        device_preference: str = "auto",
        ground_truth_rgb: Optional[np.ndarray] = None,
        capture_hooks: bool = True,
        override_checkpoint: Optional[str | Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.image_rgb = image_rgb
        self.model_id = model_id
        self.algorithm_id = algorithm_id
        self.algorithm_params = algorithm_params
        self.device_preference = device_preference
        self.ground_truth_rgb = ground_truth_rgb
        self.capture_hooks = capture_hooks
        self.override_checkpoint = override_checkpoint
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res: PipelineResult = self.pipeline.run(
                image_rgb=self.image_rgb,
                model_id=self.model_id,
                algorithm_id=self.algorithm_id,
                algorithm_params=self.algorithm_params,
                device_preference=self.device_preference,
                ground_truth_rgb=self.ground_truth_rgb,
                capture_hooks=self.capture_hooks,
                override_checkpoint=self.override_checkpoint,
                cancel_event=self._cancel_event,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_result.emit(res)
        except InterruptedError as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchEvaluationWorker(QThread):
    """Evaluates a folder of low-light images (and optional paired GT folder) in the background."""

    progress = Signal(int, str)
    finished_batch = Signal(object)  # Dict with summary & per-image rows
    failed = Signal(str)

    def __init__(
        self,
        pipeline: EnhancementPipeline,
        low_dir: Path,
        gt_dir: Optional[Path],
        model_id: str,
        algorithm_id: str,
        algorithm_params: Optional[Dict[str, Any]],
        device_preference: str = "auto",
        split_name: str = "live_batch",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.low_dir = Path(low_dir)
        self.gt_dir = Path(gt_dir) if gt_dir else None
        self.model_id = model_id
        self.algorithm_id = algorithm_id
        self.algorithm_params = algorithm_params
        self.device_preference = device_preference
        self.split_name = split_name
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            files = sorted(
                p for p in self.low_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
            )
            if not files:
                raise ValueError(f"Không tìm thấy tệp ảnh hợp lệ trong {self.low_dir}")

            rows: List[Dict[str, Any]] = []
            for idx, low_path in enumerate(files):
                if self._cancel_event.is_set():
                    raise InterruptedError("Đã hủy đánh giá hàng loạt.")
                pct = int((idx / len(files)) * 100)
                self.progress.emit(pct, f"[{idx + 1}/{len(files)}] Đang xử lý {low_path.name}...")
                low_img = load_image_rgb_float(low_path)
                gt_img = None
                if self.gt_dir is not None:
                    candidate = self.gt_dir / low_path.name
                    if candidate.exists():
                        gt_img = load_image_rgb_float(candidate)

                res = self.pipeline.run(
                    image_rgb=low_img,
                    model_id=self.model_id,
                    algorithm_id=self.algorithm_id,
                    algorithm_params=self.algorithm_params,
                    device_preference=self.device_preference,
                    ground_truth_rgb=gt_img,
                    capture_hooks=False,
                    cancel_event=self._cancel_event,
                )
                m = res.enhanced_metrics
                rows.append(
                    {
                        "filename": low_path.name,
                        "MLI": m.mli,
                        "CI": m.ci,
                        "Entropy": m.entropy,
                        "AG": m.ag,
                        "Z_Reference": m.z_reference,
                        "PSNR": m.psnr if m.has_ground_truth else None,
                        "SSIM": m.ssim if m.has_ground_truth else None,
                        "elapsed_ms": res.total_ms,
                    }
                )

            def _mean(key: str) -> Optional[float]:
                vals = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
                return float(np.mean(vals)) if vals else None

            summary = {
                "method": f"{self.model_id} + {self.algorithm_id}",
                "split": self.split_name,
                "num_images": len(rows),
                "MLI": _mean("MLI"),
                "CI": _mean("CI"),
                "Entropy": _mean("Entropy"),
                "AG": _mean("AG"),
                "PSNR": _mean("PSNR"),
                "SSIM": _mean("SSIM"),
                "Z_Reference": _mean("Z_Reference"),
                "record_type": "live_computed",
                "notes": f"Live batch evaluation on {self.low_dir.name}",
            }
            self.progress.emit(100, f"Hoàn tất đánh giá {len(rows)} ảnh.")
            self.finished_batch.emit({"summary": summary, "rows": rows})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
