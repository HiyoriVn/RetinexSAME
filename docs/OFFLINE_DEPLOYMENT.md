# Offline Deployment Guide — RetinexSAME V6

> **Scope:** Instructions for deploying and running **RetinexSAME** on a Windows machine without accessing Kaggle during demo or defense.

---

## 1. Prerequisites & Honest Offline Boundary

- **Already bundled in `RetinexSAME_V6_Release.zip`:**
  - Complete Python source code (`app/`, `core/`, `models/`, `algorithms/`, `configs/`, `scripts/`, `tests/`)
  - All **5 frozen checkpoints** (`V4_best_z.pth`, `B_iter_500.pt`, `C_iter_500.pt`, `D_iter_500.pt`, `E_iter_250.pt`)
  - Frozen configs (`configs/v6_frozen/`), asset registry (`configs/v6_asset_registry.json`), MIT license (`models/RETINEXFORMER_LICENSE.txt`)
  - Offline demo sample images (`samples/low/`, `samples/gt/`)
  - Saved Kaggle Final Benchmark CSVs and charts (`research/final_benchmark/`)
  - Verification & launch scripts (`check_environment.py`, `verify_assets.py`, `run_windows.bat`)
- **NOT bundled in the ZIP (must be pre-installed or supplied via a local wheelhouse):**
  - Python 3.10–3.13 interpreter
  - Python packages from `requirements.txt` (`PySide6`, `torch`, `torchvision`, `einops`, `numpy`, `opencv-python-headless`, `Pillow`, `scikit-image`, `matplotlib`, `pytest`).
  - **Air-gapped installation:** On a machine with internet, download wheels once via `pip download -r requirements.txt -d wheelhouse/`, copy `wheelhouse/` to the offline PC, and run `pip install --no-index --find-links=wheelhouse -r requirements.txt`.

---

## 2. Step-by-Step Setup & Verification

```powershell
# 1. Unzip RetinexSAME_V6_Release.zip and enter directory
cd RetinexSAME

# 2. Verify all 15 canonical assets and SHA256 checksums
python verify_assets.py

# 3. Create venv & install dependencies (CPU default; works on any Windows PC)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Check Python environment and hardware
.\.venv\Scripts\python.exe check_environment.py

# 5. Launch application in Demo Mode (automatic CPU fallback if CUDA unavailable)
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m app.main --demo
```
