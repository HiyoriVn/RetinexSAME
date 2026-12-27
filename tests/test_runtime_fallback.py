"""Phase 04 — Inference runtime and automatic CPU fallback verification."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from core.device_manager import DeviceManager
from core.v6_engine import V6InferenceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_auto_device_resolves_cleanly_and_cpu_fallback_works():
    dev = DeviceManager.resolve_device("auto")
    assert dev.type in ("cpu", "cuda")

    # Requesting CUDA when unavailable must safely fall back to CPU without crashing
    if not torch.cuda.is_available():
        fallback_dev = DeviceManager.resolve_device("cuda")
        assert fallback_dev.type == "cpu"

    engine = V6InferenceEngine(project_root=REPO_ROOT)
    rng = np.random.default_rng(42)
    img = rng.integers(10, 60, size=(32, 32, 3), dtype=np.uint8)
    v4_u8, v4_ms, results = engine.compare_methods(img, ["M01", "M05", "M09"], device_preference="auto")
    assert v4_u8.shape == img.shape
    assert v4_ms > 0.0
    assert len(results) == 3
    for r in results:
        assert r.output_u8.shape == img.shape
        assert r.output_u8.dtype == np.uint8
