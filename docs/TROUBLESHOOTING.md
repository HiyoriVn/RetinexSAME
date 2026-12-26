# Troubleshooting Guide — RetinexSAME V6

| Symptom | Root Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'app'` or `'core'` | `PYTHONPATH` not set to repository root | Run `$env:PYTHONPATH = "."` before `.\.venv\Scripts\python.exe -m app.main` (or double-click `run_windows.bat`) |
| `OSError: [Errno 28] No space left on device` when installing CUDA PyTorch | `torch+cu126` requires ~8 GB free during download + extraction | Free >12 GB on drive `C:`, or install CPU PyTorch (`pip install -r requirements.txt`) which uses ~600 MB and runs all 10 pipelines cleanly |
| `CUDA out of memory` on 4 GB GTX 1650 | High-resolution input image (>1080p) | Switch device dropdown to `CPU` (no silent resizing is ever performed) |
| `ValueError: Ảnh quá nhỏ` | Input image height or width `< 4` pixels | Provide an image at least `4×4` pixels |
| `PSNR / SSIM / MAE / MSE` shows `N/A` | No Ground Truth image loaded (or GT shape differs from input) | Expected scientific behavior — load a matching-resolution Ground Truth image if full-reference metrics are needed |
| `verify_assets.py` reports `[MISSING]` checkpoint | Fresh `git clone` (checkpoints are gitignored) | Copy the 5 frozen checkpoints from `RetinexSAME_V6_Release.zip` into `models/checkpoints/` and re-run `python verify_assets.py` |
