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


class V6MethodWorker(QThread):
    """Runs a single canonical frozen V6 method (M01–M10) off the GUI thread."""

    progress = Signal(int, str)
    finished_v6 = Signal(object)  # V6MethodResult
    failed = Signal(str)

    def __init__(
        self,
        engine,
        method_id: str,
        image_rgb: np.ndarray,
        gt_rgb: Optional[np.ndarray] = None,
        device_preference: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.method_id = method_id
        self.image_rgb = image_rgb
        self.gt_rgb = gt_rgb
        self.device_preference = device_preference

    def run(self) -> None:
        try:
            self.progress.emit(15, f"Đang chạy {self.method_id} trên {self.device_preference}...")
            res = self.engine.run_method(
                method_id=self.method_id,
                low_rgb=self.image_rgb,
                gt_rgb=self.gt_rgb,
                device_preference=self.device_preference,
            )
            self.progress.emit(100, f"Hoàn tất {self.method_id} ({res.total_ms:.1f} ms).")
            self.finished_v6.emit(res)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class V6CompareWorker(QThread):
    """Compares multiple V6 methods on one image while executing Retinexformer V4 ONCE."""

    progress = Signal(int, str)
    finished_compare = Signal(object)  # dict(v4_u8, v4_ms, results)
    failed = Signal(str)

    def __init__(
        self,
        engine,
        image_rgb: np.ndarray,
        method_ids: List[str],
        gt_rgb: Optional[np.ndarray] = None,
        device_preference: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.image_rgb = image_rgb
        self.method_ids = list(method_ids)
        self.gt_rgb = gt_rgb
        self.device_preference = device_preference

    def run(self) -> None:
        try:
            v4_u8, v4_ms, results = self.engine.compare_methods(
                low_rgb=self.image_rgb,
                method_ids=self.method_ids,
                gt_rgb=self.gt_rgb,
                device_preference=self.device_preference,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.finished_compare.emit({"v4_u8": v4_u8, "v4_ms": v4_ms, "results": results})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class V6BatchWorker(QThread):
    """Batch processes multiple images with a frozen V6 method, matching GT by stem/ID and reporting per-image errors."""

    progress = Signal(int, str)
    finished_batch = Signal(object)  # dict(rows, aggregate, errors, method_id, saved_dir)
    failed = Signal(str)

    def __init__(
        self,
        engine,
        input_files: List[Path],
        method_id: str,
        gt_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        device_preference: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.input_files = [Path(p) for p in input_files]
        self.method_id = method_id
        self.gt_dir = Path(gt_dir) if gt_dir else None
        self.output_dir = Path(output_dir) if output_dir else None
        self.device_preference = device_preference
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @staticmethod
    def _match_gt(low_path: Path, gt_dir: Optional[Path]) -> Optional[Path]:
        if gt_dir is None or not gt_dir.exists():
            return None
        direct = gt_dir / low_path.name
        if direct.exists():
            return direct
        # Match by numeric ID or stem (e.g., low00693.png -> normal00693.png or 00693.png)
        stem = low_path.stem
        digits = "".join(ch for ch in stem if ch.isdigit())
        for cand in gt_dir.iterdir():
            if not cand.is_file():
                continue
            if cand.stem == stem:
                return cand
            if digits:
                cand_digits = "".join(ch for ch in cand.stem if ch.isdigit())
                if cand_digits and cand_digits == digits:
                    return cand
        return None

    def run(self) -> None:
        try:
            from core.image_io import save_image_rgb

            if not self.input_files:
                raise ValueError("Không có tệp ảnh đầu vào nào được chọn.")
            if self.output_dir is not None:
                self.output_dir.mkdir(parents=True, exist_ok=True)

            rows: List[Dict[str, Any]] = []
            errors: List[Dict[str, str]] = []
            total = len(self.input_files)

            for idx, low_path in enumerate(self.input_files):
                if self._cancel_event.is_set():
                    raise InterruptedError("Đã hủy xử lý hàng loạt.")
                pct = int((idx / total) * 100)
                self.progress.emit(pct, f"[{idx + 1}/{total}] {self.method_id}: {low_path.name}")
                try:
                    low_img = load_image_rgb_float(low_path)
                    gt_path = self._match_gt(low_path, self.gt_dir)
                    gt_img = load_image_rgb_float(gt_path) if gt_path is not None else None
                    res = self.engine.run_method(
                        method_id=self.method_id,
                        low_rgb=low_img,
                        gt_rgb=gt_img,
                        device_preference=self.device_preference,
                    )
                    if self.output_dir is not None:
                        save_image_rgb(res.output_u8, self.output_dir / f"{low_path.stem}_{self.method_id}.png")
                    m = res.metrics
                    rows.append(
                        {
                            "filename": low_path.name,
                            "method_id": self.method_id,
                            "gt_matched": gt_path.name if gt_path else "N/A",
                            "MLI": m.mli,
                            "CI": m.ci,
                            "Entropy": m.entropy,
                            "AG": m.ag,
                            "Z_Reference": m.z_reference,
                            "PSNR": m.psnr if m.has_ground_truth else None,
                            "SSIM": m.ssim if m.has_ground_truth else None,
                            "MAE": m.mae if m.has_ground_truth else None,
                            "MSE": m.mse if m.has_ground_truth else None,
                            "total_ms": res.total_ms,
                            "device": res.device_str,
                        }
                    )
                except Exception as exc:
                    errors.append({"filename": low_path.name, "error": f"{type(exc).__name__}: {exc}"})

            def _mean(key: str) -> Optional[float]:
                vals = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
                return float(np.mean(vals)) if vals else None

            aggregate = {
                "method_id": self.method_id,
                "num_total": total,
                "num_succeeded": len(rows),
                "num_failed": len(errors),
                "MLI": _mean("MLI"),
                "CI": _mean("CI"),
                "Entropy": _mean("Entropy"),
                "AG": _mean("AG"),
                "Z_Reference": _mean("Z_Reference"),
                "PSNR": _mean("PSNR"),
                "SSIM": _mean("SSIM"),
                "MAE": _mean("MAE"),
                "MSE": _mean("MSE"),
                "mean_ms": _mean("total_ms"),
            }
            self.progress.emit(100, f"Hoàn tất: {len(rows)}/{total} ảnh thành công, {len(errors)} lỗi.")
            self.finished_batch.emit(
                {
                    "rows": rows,
                    "aggregate": aggregate,
                    "errors": errors,
                    "method_id": self.method_id,
                    "saved_dir": str(self.output_dir) if self.output_dir else "",
                }
            )
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
