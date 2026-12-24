"""Generate small deterministic synthetic low-light/GT pairs for offline demo & testing.

NOTE: These are synthetic geometric/photometric scenes clearly labelled as offline demo samples,
NOT LOL-v2 dataset images.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from core.image_io import save_image_rgb


def _make_scene(seed: int, h: int = 240, w: int = 320) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / max(1, w - 1)
    yn = yy / max(1, h - 1)

    # Rich structured well-lit scene (GT) with color gradients, edges, and fine textures
    r = 0.25 + 0.55 * xn + 0.12 * np.sin(2.0 * np.pi * xn * 6.0)
    g = 0.22 + 0.50 * (1.0 - yn) + 0.10 * np.cos(2.0 * np.pi * yn * 5.0)
    b = 0.30 + 0.45 * (0.5 * xn + 0.5 * yn)
    gt = np.stack([r, g, b], axis=2)

    # Draw crisp geometric objects & text-like bars for edge/AG/SSIM testing
    gt_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
    cv2.rectangle(gt_u8, (30, 35), (140, 120), (225, 190, 95), -1)
    cv2.rectangle(gt_u8, (30, 35), (140, 120), (40, 50, 70), 2)
    cv2.circle(gt_u8, (225, 95), 48, (90, 175, 225), -1)
    cv2.circle(gt_u8, (225, 95), 24, (235, 240, 245), 2)
    for k in range(6):
        y0 = 148 + k * 12
        cv2.line(gt_u8, (28, y0), (290, y0), (210 - k * 18, 220 - k * 10, 235), 2)
    cv2.putText(
        gt_u8,
        f"DIP DEMO #{seed}",
        (36, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 35, 45),
        2,
        cv2.LINE_AA,
    )

    gt_f = gt_u8.astype(np.float32) / 255.0

    # Non-uniform low-light illumination field + slight sensor noise
    illum = 0.10 + 0.14 * np.exp(-((xn - 0.72) ** 2 + (yn - 0.35) ** 2) / 0.18)
    noise = rng.normal(0.0, 0.008, size=gt_f.shape).astype(np.float32)
    low_f = np.clip(np.power(gt_f, 1.35) * illum[:, :, None] + noise, 0.0, 1.0)
    return low_f, gt_f


def generate_all(project_root: Path | None = None) -> None:
    root = project_root or Path(__file__).resolve().parent.parent
    low_dir = root / "samples" / "low"
    gt_dir = root / "samples" / "gt"
    low_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    for idx in (1, 2, 3):
        low, gt = _make_scene(seed=idx)
        save_image_rgb(low, low_dir / f"scene_{idx:02d}_low.png")
        save_image_rgb(gt, gt_dir / f"scene_{idx:02d}_gt.png")


if __name__ == "__main__":
    generate_all()
    print("Generated offline demo samples in samples/low and samples/gt.")
