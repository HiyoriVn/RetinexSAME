"""RetinexSAME Offline Environment Checker (Phase 07)."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

REQUIRED = [
    ("PySide6", "PySide6"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("einops", "einops"),
    ("numpy", "numpy"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("skimage", "scikit-image"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
]


def main() -> int:
    print("=== RetinexSAME Environment Check ===")
    print(f"OS      : {platform.platform()}")
    print(f"Python  : {sys.version.split()[0]} ({sys.executable})")
    root = Path(__file__).resolve().parent
    disk = shutil.disk_usage(root)
    print(f"Disk    : free={disk.free / 1e9:.2f} GB / total={disk.total / 1e9:.2f} GB")

    missing = []
    for mod, pkg in REQUIRED:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "ok")
            print(f"  [OK] {pkg:24s} -> {ver}")
        except Exception as exc:
            print(f"  [MISSING] {pkg:20s} -> {exc}")
            missing.append(pkg)

    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "CPU (automatic fallback)"
        print(f"Compute : CUDA={cuda_ok} | Device={dev}")
    except Exception:
        pass

    if missing:
        print(f"\nSTATUS: FAILED (missing {len(missing)} packages: {', '.join(missing)})")
        return 1
    print("\nSTATUS: READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
