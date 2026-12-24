"""Extensible model registry supporting Retinexformer variants, identity passthrough, and future V6 plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.image_io import uint8_to_float32
from models.retinexformer_adapter import (
    CheckpointVerification,
    ModelInferenceResult,
    RetinexformerAdapter,
)


@dataclass
class ModelSpec:
    """Metadata describing a registered backbone model."""

    id: str
    display_name: str
    family: str
    version: str
    description: str
    checkpoint_path: Optional[str] = None
    expected_sha256: Optional[str] = None
    arch_params: Dict[str, Any] = field(default_factory=dict)
    pad_factor: int = 4
    allow_untrained: bool = False
    required_for_demo: bool = False
    status: str = "ready"


class IdentityBackboneAdapter:
    """Passthrough adapter when running SAME or classical methods without a neural backbone."""

    def __init__(self, model_id: str = "identity_passthrough") -> None:
        self.model_id = model_id

    def verify_checkpoint(self, override_path: Optional[str | Path] = None) -> CheckpointVerification:
        return CheckpointVerification(
            exists=True,
            path=None,
            message="Không cần checkpoint (Identity passthrough).",
        )

    def infer(
        self,
        image_rgb: np.ndarray,
        device_preference: str = "auto",
        capture_hooks: bool = False,
        override_checkpoint: Optional[str | Path] = None,
    ) -> ModelInferenceResult:
        t0 = time.perf_counter()
        out = uint8_to_float32(image_rgb).copy()
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelInferenceResult(
            output_rgb=out,
            model_id=self.model_id,
            device_str="CPU (Passthrough)",
            elapsed_ms=elapsed,
            input_shape=out.shape,
            padded_shape=out.shape,
            is_trained_weights=True,
            warnings=[],
            intermediates={"illumination_map": None},
            hook_shapes={},
        )


class UnimplementedPluginModelAdapter:
    """Placeholder adapter for future V6 model plugins not yet supplied."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def verify_checkpoint(self, override_path: Optional[str | Path] = None) -> CheckpointVerification:
        return CheckpointVerification(
            exists=False,
            path=self.spec.checkpoint_path,
            message="V6 chưa được triển khai hoặc kiểm chứng (chưa có mã nguồn và checkpoint thực tế).",
        )

    def infer(self, *args: Any, **kwargs: Any) -> ModelInferenceResult:
        raise NotImplementedError(
            f"Mô hình '{self.spec.display_name}' chỉ là giao diện plugin giữ chỗ cho V6 "
            "và chưa được triển khai. Hãy cung cấp mã nguồn và checkpoint V6 thực tế để kích hoạt."
        )


class ModelRegistry:
    """Central registry for discovering, validating, and instantiating backbone models."""

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self._specs: Dict[str, ModelSpec] = {}
        self._adapters: Dict[str, Any] = {}
        self._custom_factories: Dict[str, Callable[[ModelSpec, Path], Any]] = {}
        self.default_model_id: str = "retinexformer_v4"

    def register_family(self, family: str, factory: Callable[[ModelSpec, Path], Any]) -> None:
        """Register a custom model family factory (extension point for V6)."""
        self._custom_factories[family] = factory

    def register_spec(self, spec: ModelSpec) -> None:
        self._specs[spec.id] = spec
        self._adapters.pop(spec.id, None)

    def load_from_config(self, config_path: Optional[str | Path] = None) -> None:
        cfg_file = (
            Path(config_path)
            if config_path
            else self.project_root / "configs" / "models.json"
        )
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.default_model_id = data.get("default_model", self.default_model_id)
        for item in data.get("models", []):
            spec = ModelSpec(
                id=item["id"],
                display_name=item["display_name"],
                family=item["family"],
                version=item.get("version", ""),
                description=item.get("description", ""),
                checkpoint_path=item.get("checkpoint_path"),
                expected_sha256=item.get("expected_sha256"),
                arch_params=item.get("arch_params", {}),
                pad_factor=int(item.get("pad_factor", 4)),
                allow_untrained=bool(item.get("allow_untrained", False)),
                required_for_demo=bool(item.get("required_for_demo", False)),
                status=item.get("status", "ready"),
            )
            self.register_spec(spec)

    def list_specs(self) -> List[ModelSpec]:
        return list(self._specs.values())

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id: {model_id}")
        return self._specs[model_id]

    def get_adapter(self, model_id: str) -> Any:
        if model_id in self._adapters:
            return self._adapters[model_id]
        spec = self.get_spec(model_id)
        if spec.family in self._custom_factories:
            adapter = self._custom_factories[spec.family](spec, self.project_root)
        elif spec.family == "retinexformer":
            adapter = RetinexformerAdapter(
                model_id=spec.id,
                arch_params=spec.arch_params,
                checkpoint_path=spec.checkpoint_path,
                expected_sha256=spec.expected_sha256,
                pad_factor=spec.pad_factor,
                allow_untrained=spec.allow_untrained,
                project_root=self.project_root,
            )
        elif spec.family == "identity":
            adapter = IdentityBackboneAdapter(model_id=spec.id)
        else:
            adapter = UnimplementedPluginModelAdapter(spec)
        self._adapters[model_id] = adapter
        return adapter

    def check_availability(self, model_id: str) -> Tuple[bool, str]:
        spec = self.get_spec(model_id)
        if spec.status == "not_implemented":
            return False, "Chưa triển khai (Plugin Slot cho V6)"
        adapter = self.get_adapter(model_id)
        ver = adapter.verify_checkpoint()
        if ver.exists or spec.allow_untrained or spec.family == "identity":
            return True, ver.message
        return False, ver.message
