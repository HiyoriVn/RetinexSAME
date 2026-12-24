"""Verify Python packages, hardware devices, and checkpoint asset integrity."""

from __future__ import annotations

from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    print("=== Low-Light Image Enhancement Studio — Environment Verification ===")
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")

    required = ["PySide6", "torch", "cv2", "numpy", "PIL", "skimage", "matplotlib", "einops", "pytest"]
    missing = []
    for pkg in required:
        try:
            mod = __import__(pkg)
            print(f"  [OK] {pkg} ({getattr(mod, '__version__', 'installed')})")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    if missing:
        print(f"ERROR: Missing required packages: {missing}")
        return 1

    from core.device_manager import DeviceManager
    from models.registry import ModelRegistry

    devices = DeviceManager.list_available_devices()
    print("\nAvailable compute devices:")
    for d in devices:
        print(f"  - {d.label}")

    reg = ModelRegistry(PROJECT_ROOT)
    reg.load_from_config()
    print("\nRegistered models & checkpoint status:")
    for spec in reg.list_specs():
        ok, msg = reg.check_availability(spec.id)
        status = "READY" if ok else "UNAVAILABLE"
        print(f"  - {spec.id:30s} [{status:11s}] {msg}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
