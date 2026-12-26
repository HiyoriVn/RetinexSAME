"""Retinexformer inference adapter with SHA256 checkpoint verification and runtime forward hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import time

import numpy as np
import torch
import torch.nn as nn

from core.device_manager import DeviceManager
from core.image_io import (
    compute_sha256,
    crop_to_shape,
    numpy_rgb_to_tensor,
    pad_to_multiple,
    tensor_to_numpy_rgb,
)
from models.retinexformer_arch import RetinexFormer


@dataclass
class CheckpointVerification:
    """Result of verifying a checkpoint file on disk."""

    exists: bool
    path: Optional[str]
    actual_sha256: Optional[str] = None
    expected_sha256: Optional[str] = None
    sha256_match: Optional[bool] = None
    message: str = ""


@dataclass
class ModelInferenceResult:
    """Output of a backbone model forward pass."""

    output_rgb: np.ndarray  # (H, W, 3) float32 [0, 1]
    model_id: str
    device_str: str
    elapsed_ms: float
    input_shape: Tuple[int, int, int]
    padded_shape: Tuple[int, int, int]
    is_trained_weights: bool
    warnings: List[str] = field(default_factory=list)
    intermediates: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    hook_shapes: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def _extract_state_dict(checkpoint_obj: Any) -> Dict[str, torch.Tensor]:
    """Extract a PyTorch state_dict from common BasicSR / PyTorch checkpoint formats."""
    if isinstance(checkpoint_obj, dict):
        for key in ("params", "state_dict", "model", "net_g", "model_state_dict"):
            if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                sd = checkpoint_obj[key]
                break
        else:
            sd = checkpoint_obj
    else:
        raise TypeError(f"Unsupported checkpoint object type: {type(checkpoint_obj)}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        new_k = k[7:] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


class RetinexformerAdapter:
    """Manages RetinexFormer instantiation, checkpoint verification, and inference."""

    def __init__(
        self,
        model_id: str,
        arch_params: Dict[str, Any],
        checkpoint_path: Optional[str | Path] = None,
        expected_sha256: Optional[str] = None,
        pad_factor: int = 4,
        allow_untrained: bool = False,
        project_root: Optional[Path] = None,
    ) -> None:
        self.model_id = model_id
        self.arch_params = dict(arch_params)
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.checkpoint_path = self._resolve_path(checkpoint_path) if checkpoint_path else None
        self.expected_sha256 = expected_sha256
        self.pad_factor = pad_factor
        self.allow_untrained = allow_untrained

        self._model: Optional[RetinexFormer] = None
        self._loaded_device: Optional[torch.device] = None
        self._is_trained_weights: bool = False

    def _resolve_path(self, path: str | Path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else (self.project_root / p)

    def verify_checkpoint(self, override_path: Optional[str | Path] = None) -> CheckpointVerification:
        target = self._resolve_path(override_path) if override_path else self.checkpoint_path
        if target is None:
            return CheckpointVerification(
                exists=False,
                path=None,
                expected_sha256=self.expected_sha256,
                sha256_match=None,
                message="Không cấu hình checkpoint cho mô hình này.",
            )
        if not target.exists():
            return CheckpointVerification(
                exists=False,
                path=str(target),
                expected_sha256=self.expected_sha256,
                sha256_match=False if self.expected_sha256 else None,
                message=f"Thiếu tệp checkpoint: {target}",
            )
        actual = compute_sha256(target)
        match = (
            actual.lower() == self.expected_sha256.lower()
            if self.expected_sha256
            else None
        )
        msg = (
            "SHA256 khớp chính xác."
            if match is True
            else (
                f"CẢNH BÁO SHA256 không khớp! Expected={self.expected_sha256[:12]}..., Actual={actual[:12]}..."
                if match is False
                else "Đã tìm thấy checkpoint (chưa cấu hình SHA256 tham chiếu)."
            )
        )
        return CheckpointVerification(
            exists=True,
            path=str(target),
            actual_sha256=actual,
            expected_sha256=self.expected_sha256,
            sha256_match=match,
            message=msg,
        )

    def build_model(self) -> RetinexFormer:
        return RetinexFormer(
            in_channels=int(self.arch_params.get("in_channels", 3)),
            out_channels=int(self.arch_params.get("out_channels", 3)),
            n_feat=int(self.arch_params.get("n_feat", 40)),
            stage=int(self.arch_params.get("stage", 1)),
            num_blocks=list(self.arch_params.get("num_blocks", [1, 2, 2])),
        )

    def load(
        self,
        device_preference: str = "auto",
        override_checkpoint: Optional[str | Path] = None,
    ) -> List[str]:
        """Instantiate and load weights onto the resolved device. Returns warning messages."""
        warnings: List[str] = []
        device = DeviceManager.resolve_device(device_preference)
        ver = self.verify_checkpoint(override_checkpoint)

        if not ver.exists:
            if not self.allow_untrained:
                raise FileNotFoundError(
                    f"Checkpoint bắt buộc không tồn tại cho '{self.model_id}': {ver.path}. "
                    f"Hãy đặt tệp trọng số hợp lệ (SHA256: {self.expected_sha256}) vào đúng đường dẫn."
                )
            torch.manual_seed(42)
            model = self.build_model()
            model.eval().to(device)
            self._model = model
            self._loaded_device = device
            self._is_trained_weights = False
            warnings.append(
                "CHẾ ĐỘ KIỂM CHỨNG KIẾN TRÚC (UNTRAINED): Trọng số khởi tạo ngẫu nhiên cố định (seed=42), "
                "CHƯA huấn luyện. Không sử dụng đầu ra làm kết quả tăng cường thực tế."
            )
            return warnings

        if ver.sha256_match is False:
            warnings.append(ver.message)

        model = self.build_model()
        ckpt = torch.load(ver.path, map_location="cpu", weights_only=True)
        state_dict = _extract_state_dict(ckpt)
        model.load_state_dict(state_dict, strict=True)
        for p in model.parameters():
            p.requires_grad_(False)

        model.eval().to(device)
        self._model = model
        self._loaded_device = device
        self._is_trained_weights = True
        return warnings

    @torch.inference_mode()
    def infer(
        self,
        image_rgb: np.ndarray,
        device_preference: str = "auto",
        capture_hooks: bool = True,
        override_checkpoint: Optional[str | Path] = None,
    ) -> ModelInferenceResult:
        """Run forward pass with automatic multiple-of-4 padding, cropping, and optional forward hooks."""
        warnings: List[str] = []
        target_device = DeviceManager.resolve_device(device_preference)
        if (
            self._model is None
            or self._loaded_device != target_device
            or override_checkpoint is not None
        ):
            warnings.extend(self.load(device_preference, override_checkpoint))

        assert self._model is not None and self._loaded_device is not None
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Ảnh đầu vào phải có dạng (H, W, 3) RGB, nhận được {image_rgb.shape}.")
        orig_h, orig_w = image_rgb.shape[:2]
        if orig_h < 4 or orig_w < 4:
            raise ValueError(
                f"Ảnh quá nhỏ ({orig_w}×{orig_h}) cho Retinexformer (yêu cầu tối thiểu 4×4 pixel; không tự động resize)."
            )
        padded_img, (pad_h, pad_w) = pad_to_multiple(image_rgb, factor=self.pad_factor, mode="reflect")
        inp_tensor = numpy_rgb_to_tensor(padded_img, device=self._loaded_device)

        hook_shapes: Dict[str, Dict[str, Any]] = {}
        intermediates: Dict[str, Optional[np.ndarray]] = {}
        handles: List[torch.utils.hooks.RemovableHandle] = []

        if capture_hooks:
            stage0 = self._model.body[0]

            def _shape_str(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor):
                    return list(obj.shape)
                if isinstance(obj, (tuple, list)):
                    return [_shape_str(x) for x in obj]
                return str(type(obj).__name__)

            def _make_hook(name: str, capture_illu: bool = False):
                def _hook(_module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
                    hook_shapes[name] = {
                        "input": _shape_str(inputs[0] if len(inputs) == 1 else inputs),
                        "output": _shape_str(output),
                    }
                    if capture_illu and isinstance(output, tuple) and len(output) == 2:
                        illu_map_t = output[1].detach().cpu().float().squeeze(0)
                        illu_np = illu_map_t.permute(1, 2, 0).numpy()
                        illu_cropped = crop_to_shape(illu_np, orig_h, orig_w)
                        intermediates["illumination_map"] = np.mean(illu_cropped, axis=2).astype(np.float32)
                return _hook

            named_targets = [
                ("RetinexFormer.body[0] (ORF)", stage0, False),
                ("Illumination_Estimator", stage0.estimator, True),
                ("Denoiser.embedding", stage0.denoiser.embedding, False),
                ("Denoiser.encoder[0].IGAB", stage0.denoiser.encoder_layers[0][0], False),
                ("Denoiser.encoder[0].FeaDownSample", stage0.denoiser.encoder_layers[0][1], False),
                ("Denoiser.encoder[1].IGAB", stage0.denoiser.encoder_layers[1][0], False),
                ("Denoiser.encoder[1].FeaDownSample", stage0.denoiser.encoder_layers[1][1], False),
                ("Denoiser.bottleneck (IGAB)", stage0.denoiser.bottleneck, False),
                ("Denoiser.decoder[0].FeaUpSample", stage0.denoiser.decoder_layers[0][0], False),
                ("Denoiser.decoder[0].Fusion", stage0.denoiser.decoder_layers[0][1], False),
                ("Denoiser.decoder[0].IGAB", stage0.denoiser.decoder_layers[0][2], False),
                ("Denoiser.decoder[1].FeaUpSample", stage0.denoiser.decoder_layers[1][0], False),
                ("Denoiser.decoder[1].Fusion", stage0.denoiser.decoder_layers[1][1], False),
                ("Denoiser.decoder[1].IGAB", stage0.denoiser.decoder_layers[1][2], False),
                ("Denoiser.mapping", stage0.denoiser.mapping, False),
            ]
            for label, mod, is_est in named_targets:
                handles.append(mod.register_forward_hook(_make_hook(label, capture_illu=is_est)))

        t0 = time.perf_counter()
        try:
            out_tensor = self._model(inp_tensor)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if self._loaded_device.type == "cuda":
                    torch.cuda.empty_cache()
                raise MemoryError(
                    f"Không đủ bộ nhớ ({self._loaded_device}) để suy luận ảnh {orig_w}×{orig_h}. "
                    "Hãy chuyển sang CPU hoặc giảm kích thước ảnh gốc trước khi nạp."
                ) from exc
            raise
        finally:
            for h in handles:
                h.remove()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out_padded = tensor_to_numpy_rgb(out_tensor)
        out_cropped = crop_to_shape(out_padded, orig_h, orig_w)
        # Preserve verified uint8 quantization round-trip consistency
        out_u8 = np.rint(np.clip(out_cropped * 255.0, 0.0, 255.0)).astype(np.uint8)
        out_cropped = (out_u8.astype(np.float32) / 255.0)

        return ModelInferenceResult(
            output_rgb=out_cropped,
            model_id=self.model_id,
            device_str=DeviceManager.describe_device(self._loaded_device),
            elapsed_ms=elapsed_ms,
            input_shape=(orig_h, orig_w, 3),
            padded_shape=(padded_img.shape[0], padded_img.shape[1], 3),
            is_trained_weights=self._is_trained_weights,
            warnings=warnings,
            intermediates=intermediates,
            hook_shapes=hook_shapes,
        )

    def parameter_count(self) -> int:
        model = self._model or self.build_model()
        return int(sum(p.numel() for p in model.parameters()))
