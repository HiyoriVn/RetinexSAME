"""Tests for Retinexformer architecture, checkpoint verification, CPU/CUDA inference, and registry."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from core.device_manager import DeviceManager
from models.registry import ModelRegistry, ModelSpec
from models.retinexformer_adapter import RetinexformerAdapter


def test_retinexformer_cpu_inference_odd_size_and_hooks() -> None:
    adapter = RetinexformerAdapter(
        model_id="retinexformer_test",
        arch_params={
            "in_channels": 3,
            "out_channels": 3,
            "n_feat": 40,
            "stage": 1,
            "num_blocks": [1, 2, 2],
        },
        allow_untrained=True,
    )
    assert adapter.parameter_count() > 1_000_000
    rng = np.random.default_rng(0)
    odd_img = rng.random((37, 53, 3), dtype=np.float32) * 0.25

    res = adapter.infer(odd_img, device_preference="cpu", capture_hooks=True)
    assert res.output_rgb.shape == (37, 53, 3)
    assert res.padded_shape == (40, 56, 3)
    assert res.is_trained_weights is False
    assert "Illumination_Estimator" in res.hook_shapes
    assert "Denoiser.bottleneck (IGAB)" in res.hook_shapes
    assert res.intermediates.get("illumination_map") is not None
    assert res.intermediates["illumination_map"].shape == (37, 53)


def test_checkpoint_save_load_and_sha256_verification(tmp_path: Path) -> None:
    adapter = RetinexformerAdapter(
        model_id="retinexformer_ckpt_test",
        arch_params={
            "in_channels": 3,
            "out_channels": 3,
            "n_feat": 8,
            "stage": 1,
            "num_blocks": [1, 1, 1],
        },
        allow_untrained=False,
    )
    model = adapter.build_model()
    ckpt_path = tmp_path / "dummy_v4.pth"
    torch.save({"params": model.state_dict()}, ckpt_path)

    ver = adapter.verify_checkpoint(ckpt_path)
    assert ver.exists is True
    assert ver.actual_sha256 is not None

    # Create adapter expecting exact SHA256
    adapter_exact = RetinexformerAdapter(
        model_id="retinexformer_exact",
        arch_params={
            "in_channels": 3,
            "out_channels": 3,
            "n_feat": 8,
            "stage": 1,
            "num_blocks": [1, 1, 1],
        },
        checkpoint_path=ckpt_path,
        expected_sha256=ver.actual_sha256,
        allow_untrained=False,
    )
    ver2 = adapter_exact.verify_checkpoint()
    assert ver2.sha256_match is True

    img = np.full((16, 16, 3), 0.1, dtype=np.float32)
    res = adapter_exact.infer(img, device_preference="cpu", capture_hooks=False)
    assert res.is_trained_weights is True
    assert res.output_rgb.shape == (16, 16, 3)


def test_missing_checkpoint_raises_clean_error() -> None:
    adapter = RetinexformerAdapter(
        model_id="missing_v4",
        arch_params={"in_channels": 3, "out_channels": 3, "n_feat": 40, "stage": 1, "num_blocks": [1, 2, 2]},
        checkpoint_path="models/checkpoints/does_not_exist.pth",
        expected_sha256="fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe",
        allow_untrained=False,
    )
    with pytest.raises(FileNotFoundError):
        adapter.load("cpu")


def test_model_registry_and_v6_plugin_extension() -> None:
    reg = ModelRegistry()
    reg.load_from_config()
    ids = [s.id for s in reg.list_specs()]
    assert "retinexformer_v4" in ids
    assert "v6_placeholder" in ids

    v6_adapter = reg.get_adapter("v6_placeholder")
    with pytest.raises(NotImplementedError):
        v6_adapter.infer(np.zeros((16, 16, 3), dtype=np.float32))

    # Verify custom plugin registration works cleanly
    reg.register_family("custom_v6", lambda spec, root: "custom_instance")
    reg.register_spec(ModelSpec(id="v6_test", display_name="V6 Test", family="custom_v6", version="6.0", description="test"))
    assert reg.get_adapter("v6_test") == "custom_instance"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available in this environment")
def test_cuda_inference_when_available() -> None:
    dev = DeviceManager.resolve_device("cuda")
    assert dev.type == "cuda"
    adapter = RetinexformerAdapter(
        model_id="cuda_test",
        arch_params={"in_channels": 3, "out_channels": 3, "n_feat": 8, "stage": 1, "num_blocks": [1, 1, 1]},
        allow_untrained=True,
    )
    img = np.full((16, 16, 3), 0.2, dtype=np.float32)
    res = adapter.infer(img, device_preference="cuda", capture_hooks=False)
    assert "CUDA" in res.device_str
