"""Scientific visualization utilities for comparison panels, heatmaps, and benchmark plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from core.image_io import float32_to_uint8, save_image_rgb


def scalar_map_to_rgb(
    scalar_map: np.ndarray,
    colormap: int = cv2.COLORMAP_INFERNO,
    symmetric: bool = False,
) -> np.ndarray:
    """Convert a 2D float map to a colorized RGB uint8 image for scientific visualization."""
    arr = np.asarray(scalar_map, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return float32_to_uint8(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D scalar map, got shape {arr.shape}")

    if symmetric:
        max_abs = float(np.max(np.abs(arr))) + 1e-8
        norm = np.clip(0.5 + 0.5 * (arr / max_abs), 0.0, 1.0)
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi - lo < 1e-8:
            norm = np.zeros_like(arr)
        else:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    u8 = np.rint(norm * 255.0).astype(np.uint8)
    if colormap is None:
        return np.stack([u8, u8, u8], axis=2)
    bgr = cv2.applyColorMap(u8, colormap)
    return np.ascontiguousarray(bgr[:, :, ::-1])


def create_side_by_side_comparison(
    images: Sequence[Tuple[str, np.ndarray]],
    output_path: Optional[str | Path] = None,
    padding: int = 12,
    header_height: int = 34,
) -> np.ndarray:
    """Compose a labelled horizontal comparison strip of RGB images."""
    valid = [(title, float32_to_uint8(img)) for title, img in images if img is not None]
    if not valid:
        raise ValueError("No valid images provided for comparison strip.")

    target_h = max(img.shape[0] for _, img in valid)
    resized = []
    for title, img in valid:
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=2)
        h, w = img.shape[:2]
        if h != target_h:
            new_w = max(1, int(round(w * target_h / h)))
            img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
        resized.append((title, img))

    total_w = sum(img.shape[1] for _, img in resized) + padding * (len(resized) + 1)
    total_h = target_h + header_height + 2 * padding
    canvas = np.full((total_h, total_w, 3), 24, dtype=np.uint8)

    pil_canvas = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(pil_canvas)

    x_cursor = padding
    for title, img in resized:
        pil_canvas.paste(Image.fromarray(img, mode="RGB"), (x_cursor, padding + header_height))
        draw.text((x_cursor + 4, padding + 8), title, fill=(235, 240, 248))
        x_cursor += img.shape[1] + padding

    result = np.asarray(pil_canvas, dtype=np.uint8)
    if output_path is not None:
        save_image_rgb(result, output_path)
    return result


def create_analysis_grid(
    panels: Dict[str, Optional[np.ndarray]],
    output_path: str | Path,
    cols: int = 4,
) -> Path:
    """Export a multi-panel scientific analysis grid to PNG."""
    items = list(panels.items())
    n = len(items)
    if n == 0:
        raise ValueError("No analysis panels to export.")
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.2 * rows), dpi=130)
    fig.patch.set_facecolor("#181b20")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#1f242b")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx >= n:
            ax.axis("off")
            continue
        title, data = items[idx]
        ax.set_title(title, color="#e6edf3", fontsize=9, pad=4)
        if data is None:
            ax.text(
                0.5,
                0.5,
                "Không khả dụng\n(Unavailable)",
                ha="center",
                va="center",
                color="#8b949e",
                fontsize=9,
            )
        else:
            if data.ndim == 2:
                ax.imshow(data, cmap="inferno")
            else:
                ax.imshow(float32_to_uint8(data))

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def compute_pareto_front(points: Sequence[Tuple[float, float]]) -> List[int]:
    """Return indices of Pareto-optimal points maximizing both x and y."""
    indices = []
    for i, (xi, yi) in enumerate(points):
        dominated = False
        for j, (xj, yj) in enumerate(points):
            if i == j:
                continue
            if xj >= xi and yj >= yi and (xj > xi or yj > yi):
                dominated = True
                break
        if not dominated:
            indices.append(i)
    indices.sort(key=lambda idx: points[idx][0])
    return indices
