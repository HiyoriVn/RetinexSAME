"""Unified inference runner delegating to registered backbone model adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from models.registry import ModelRegistry
from models.retinexformer_adapter import ModelInferenceResult


class InferenceEngine:
    """High-level interface for executing backbone inference with graceful status reporting."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        if not self.registry.list_specs():
            self.registry.load_from_config()

    def run(
        self,
        image_rgb: np.ndarray,
        model_id: Optional[str] = None,
        device_preference: str = "auto",
        capture_hooks: bool = True,
        override_checkpoint: Optional[str | Path] = None,
    ) -> ModelInferenceResult:
        selected = model_id or self.registry.default_model_id
        adapter = self.registry.get_adapter(selected)
        return adapter.infer(
            image_rgb=image_rgb,
            device_preference=device_preference,
            capture_hooks=capture_hooks,
            override_checkpoint=override_checkpoint,
        )
