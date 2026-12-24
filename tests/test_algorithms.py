"""Tests for separated AuthoritativeSameD04, SameReferencePrototype, classical baselines, and V6 plugin."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from algorithms.base import EnhancementAlgorithm, EnhancementResult
from algorithms.registry import AlgorithmRegistry
from algorithms.same_adapter import AuthoritativeSameD04, SameReferencePrototype


def test_authoritative_same_requires_supplied_source(tmp_path: Path) -> None:
    low_img = np.full((32, 32, 3), 0.15, dtype=np.float32)
    auth = AuthoritativeSameD04(authoritative_dir=tmp_path)
    ok, _ = auth.check_availability()
    assert ok is False
    with pytest.raises(FileNotFoundError):
        auth.enhance(low_img)

    # Supply an authoritative module and verify binding works cleanly
    auth_file = tmp_path / "same_v21.py"
    auth_file.write_text(
        "import numpy as np\n"
        "def apply_same_v21(img, **kwargs):\n"
        "    return np.clip(img * 1.5, 0.0, 1.0)\n",
        encoding="utf-8",
    )
    ok2, _ = auth.check_availability()
    assert ok2 is True
    res = auth.enhance(low_img)
    assert res.is_authoritative_verified is True
    assert np.allclose(res.output_rgb, 0.225, atol=1e-5)


def test_same_reference_prototype_parallel_and_sequential_modes() -> None:
    rng = np.random.default_rng(42)
    low_img = (rng.random((64, 64, 3), dtype=np.float32) * 0.25) + 0.05
    proto = SameReferencePrototype()

    res_par = proto.enhance(low_img, params={"fusion_mode": "parallel", "alpha": 1.0})
    assert res_par.is_authoritative_verified is False
    assert res_par.algorithm_id == "same_reference_prototype"
    assert res_par.output_rgb.shape == low_img.shape
    assert res_par.output_rgb.dtype == np.float32
    assert 0.0 <= float(res_par.output_rgb.min()) <= float(res_par.output_rgb.max()) <= 1.0
    assert res_par.params_used["clahe_clip_limit"] == 6.0
    assert res_par.params_used["gain_fine"] == 12.0
    assert res_par.params_used["gain_medium"] == 6.0
    assert res_par.params_used["gain_coarse"] == 0.5
    assert res_par.params_used["detail_mix"] == 0.25
    assert res_par.params_used["gamma"] == 0.95
    for key in (
        "luminance",
        "gradient_magnitude",
        "structure_confidence",
        "noise_estimate",
        "clahe_result",
        "detail_fine",
        "detail_medium",
        "detail_coarse",
        "detail_fusion",
        "soft_limiting",
        "final_output",
    ):
        assert res_par.intermediates.get(key) is not None

    res_seq = proto.enhance(low_img, params={"fusion_mode": "sequential", "alpha": 1.0})
    assert res_seq.params_used["fusion_mode"] == "sequential"
    assert not np.allclose(res_par.output_rgb, res_seq.output_rgb)

    res_alpha0 = proto.enhance(low_img, params={"alpha": 0.0})
    assert np.allclose(res_alpha0.output_rgb, low_img, atol=1e-6)


def test_classical_algorithms_and_v6_plugin_registry() -> None:
    reg = AlgorithmRegistry()
    reg.load_defaults()
    img = np.full((32, 32, 3), 0.15, dtype=np.float32)

    for algo_id in ("none", "classical_clahe", "classical_gamma", "classical_hist_eq", "classical_msr"):
        res = reg.get(algo_id).enhance(img)
        assert res.output_rgb.shape == img.shape
        assert 0.0 <= float(res.output_rgb.min()) <= float(res.output_rgb.max()) <= 1.0

    with pytest.raises(NotImplementedError):
        reg.get("v6_adaptive_placeholder").enhance(img)

    class DummyV6(EnhancementAlgorithm):
        algorithm_id = "v6_dummy"
        display_name = "Dummy V6"

        def default_params(self):
            return {}

        def enhance(self, image_rgb, params=None, original_input_rgb=None):
            return EnhancementResult(output_rgb=image_rgb, algorithm_id=self.algorithm_id, elapsed_ms=0.1)

    reg.register(DummyV6())
    assert reg.get("v6_dummy").enhance(img).algorithm_id == "v6_dummy"
