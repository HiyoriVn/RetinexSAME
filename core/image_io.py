"""Image I/O, color-space conversion, normalization, and odd-size padding utilities.

Canonical internal representation throughout this project:
- Floating-point RGB numpy arrays: shape (H, W, 3), dtype float32, range [0.0, 1.0].
- 8-bit RGB numpy arrays: shape (H, W, 3), dtype uint8, range [0, 255].
- PyTorch image tensors: shape (1, 3, H, W), dtype float32, range [0.0, 1.0], RGB channel order.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image
from skimage.color import rgb2lab as skimage_rgb2lab
import torch


PathLike = Union[str, Path]


def load_image_rgb_uint8(path: PathLike) -> np.ndarray:
    """Load an image file as RGB uint8 (H, W, 3), safe for Unicode/Windows paths."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {p}")
    with Image.open(p) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def load_image_rgb_float(path: PathLike) -> np.ndarray:
    """Load an image file as RGB float32 in [0.0, 1.0]."""
    return uint8_to_float32(load_image_rgb_uint8(path))


def save_image_rgb(image: np.ndarray, path: PathLike) -> Path:
    """Save an RGB uint8 or float32 [0,1] image to disk safely."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = float32_to_uint8(image) if image.dtype != np.uint8 else image
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pil_img = Image.fromarray(arr, mode="RGB")
    else:
        raise ValueError(f"Unsupported image shape for saving: {arr.shape}")
    pil_img.save(p)
    return p


def uint8_to_float32(image: np.ndarray) -> np.ndarray:
    """Convert uint8 [0, 255] image to float32 [0.0, 1.0]."""
    if image.dtype == np.float32:
        return np.clip(image, 0.0, 1.0)
    if image.dtype == np.float64:
        return np.clip(image.astype(np.float32), 0.0, 1.0)
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    raise TypeError(f"Unsupported dtype for uint8_to_float32: {image.dtype}")


def float32_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert float [0.0, 1.0] image to uint8 [0, 255] with rounding and clipping."""
    if image.dtype == np.uint8:
        return image.copy()
    clipped = np.clip(image, 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert RGB (H, W, 3) to BGR (H, W, 3)."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) image, got {image.shape}")
    return np.ascontiguousarray(image[:, :, ::-1])


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR (H, W, 3) to RGB (H, W, 3)."""
    return rgb_to_bgr(image)


def rgb_to_lab_luminance(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image (uint8 or float [0,1]) to CIE Lab L* normalized to [0, 1] via skimage.

    Convention (matching authoritative Kaggle evaluator design; parity unverified until
    competition_metrics.py is supplied and tested):
    - Normalize RGB to float64 in [0.0, 1.0].
    - Convert via skimage.color.rgb2lab (CIE L* in [0.0, 100.0]).
    - Normalize L* by dividing by 100.0 to obtain float64 in [0.0, 1.0].
    """
    rgb_f64 = uint8_to_float32(image_rgb).astype(np.float64)
    if rgb_f64.ndim != 3 or rgb_f64.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_f64.shape}")
    lab = skimage_rgb2lab(np.clip(rgb_f64, 0.0, 1.0))
    return np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0)


def numpy_rgb_to_tensor(image_rgb: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert (H, W, 3) RGB uint8/float32 to (1, 3, H, W) float32 tensor in [0, 1]."""
    arr = uint8_to_float32(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) image, got {arr.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def tensor_to_numpy_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert (1, 3, H, W) or (3, H, W) float tensor to (H, W, 3) float32 numpy RGB in [0, 1]."""
    t = tensor.detach().cpu().float()
    if t.ndim == 4:
        if t.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {t.shape[0]}")
        t = t.squeeze(0)
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) tensor, got {tuple(t.shape)}")
    arr = t.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def pad_to_multiple(
    image: np.ndarray, factor: int = 4, mode: str = "reflect"
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Pad (H, W) or (H, W, C) image on bottom and right so H and W are divisible by `factor`.

    Returns:
        (padded_image, (pad_bottom, pad_right))
    """
    if factor <= 1:
        return image, (0, 0)
    h, w = image.shape[:2]
    pad_h = (factor - (h % factor)) % factor
    pad_w = (factor - (w % factor)) % factor
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)

    # Reflect padding requires pad < dimension; fall back to edge for tiny images (e.g., 1x1).
    effective_mode = mode
    if mode == "reflect" and (h <= pad_h or w <= pad_w):
        effective_mode = "edge"

    if image.ndim == 3:
        pad_width = ((0, pad_h), (0, pad_w), (0, 0))
    else:
        pad_width = ((0, pad_h), (0, pad_w))
    padded = np.pad(image, pad_width, mode=effective_mode)
    return np.ascontiguousarray(padded), (pad_h, pad_w)


def crop_to_shape(image: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Crop padded image back to original (orig_h, orig_w)."""
    return np.ascontiguousarray(image[:orig_h, :orig_w])


def compute_sha256(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA256 checksum of a file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found for SHA256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
