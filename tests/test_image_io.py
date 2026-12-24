"""Unit tests for core/image_io.py."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from core.image_io import (
    bgr_to_rgb,
    compute_sha256,
    crop_to_shape,
    float32_to_uint8,
    load_image_rgb_float,
    load_image_rgb_uint8,
    numpy_rgb_to_tensor,
    pad_to_multiple,
    rgb_to_bgr,
    save_image_rgb,
    tensor_to_numpy_rgb,
    uint8_to_float32,
)


def test_rgb_bgr_roundtrip() -> None:
    img = np.zeros((4, 5, 3), dtype=np.uint8)
    img[:, :, 0] = 10  # R
    img[:, :, 1] = 20  # G
    img[:, :, 2] = 30  # B
    bgr = rgb_to_bgr(img)
    assert np.all(bgr[:, :, 0] == 30)
    assert np.all(bgr[:, :, 1] == 20)
    assert np.all(bgr[:, :, 2] == 10)
    assert np.array_equal(bgr_to_rgb(bgr), img)


def test_normalization_roundtrip() -> None:
    u8 = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    u8 = np.repeat(u8, 3, axis=2)
    f32 = uint8_to_float32(u8)
    assert f32.dtype == np.float32
    assert np.isclose(f32.min(), 0.0)
    assert np.isclose(f32.max(), 1.0)
    back = float32_to_uint8(f32)
    assert np.array_equal(back, u8)


@pytest.mark.parametrize("shape", [(13, 19, 3), (15, 16, 3), (16, 16, 3), (1, 3, 3)])
def test_odd_size_padding_and_cropping(shape: tuple[int, int, int]) -> None:
    rng = np.random.default_rng(0)
    img = rng.random(shape, dtype=np.float32)
    padded, (ph, pw) = pad_to_multiple(img, factor=4, mode="reflect")
    assert padded.shape[0] % 4 == 0
    assert padded.shape[1] % 4 == 0
    assert padded.shape[0] == shape[0] + ph
    assert padded.shape[1] == shape[1] + pw
    cropped = crop_to_shape(padded, shape[0], shape[1])
    assert cropped.shape == shape
    assert np.allclose(cropped, img)


def test_tensor_roundtrip() -> None:
    rng = np.random.default_rng(7)
    img = rng.random((12, 16, 3), dtype=np.float32)
    t = numpy_rgb_to_tensor(img)
    assert tuple(t.shape) == (1, 3, 12, 16)
    back = tensor_to_numpy_rgb(t)
    assert back.shape == img.shape
    assert np.allclose(back, img, atol=1e-6)


def test_save_load_and_sha256(tmp_path: Path) -> None:
    img = np.full((8, 10, 3), 123, dtype=np.uint8)
    out_path = tmp_path / "ảnh_thử_nghiệm.png"
    save_image_rgb(img, out_path)
    loaded_u8 = load_image_rgb_uint8(out_path)
    loaded_f = load_image_rgb_float(out_path)
    assert np.array_equal(loaded_u8, img)
    assert np.allclose(loaded_f, 123.0 / 255.0, atol=1e-6)
    digest = compute_sha256(out_path)
    assert len(digest) == 64
