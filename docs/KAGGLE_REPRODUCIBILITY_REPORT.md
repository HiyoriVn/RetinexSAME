# Kaggle Pixel-Level Reproducibility Report (Phase 05)

> **Audit Date:** 2026-12-27  
> **Device:** Local Windows CPU (`torch 2.16.0+cpu`) vs Kaggle CUDA Reference  
> **Script:** [`scripts/verify_kaggle_reproducibility.py`](../scripts/verify_kaggle_reproducibility.py)  
> **Machine-Readable Results:** [`research/audit/kaggle_repro_level1.csv`](../research/audit/kaggle_repro_level1.csv), [`research/audit/kaggle_repro_level2.csv`](../research/audit/kaggle_repro_level2.csv)

---

## 1. Local Kaggle Fixtures Located & Used (Read Directly in RAM)

| Fixture Archive | Local Path | Size (Bytes) | Role |
|---|---|---:|---|
| `LOL-v2.zip` | `C:\Users\Admin\Downloads\LOL-v2.zip` | 1,046,491,030 | Real LOL-v2 Real Test `Low` (100) + `Normal` GT (100) |
| `V4_Test_Inference_Cache.zip` | `C:\Users\Admin\Downloads\RetinexSAME\Training Backup Soucre\V4_Test_Inference_Cache.zip` | 36,882,320 | Historical Kaggle V4 Test Cache (100 PNGs) |
| `Final_Benchmark_Complete.zip` | `C:\Users\Admin\OneDrive\Pictures\Final_Benchmark_Complete.zip` | 526,018,758 | All 1,000 Kaggle per-method output PNGs (`M01`–`M10`) |

All archives were read strictly in-memory via Python `zipfile.ZipFile` (no LOL-v2 images extracted into or committed to the repository).

---

## 2. Verification Scope & Distinction (Pixel Equality vs Metric Parity)

- **Tested Sample:** 10 real LOL-v2 Real Test images (`00788, 00699, 00777, 00752, 00693, 00762, 00747, 00715, 00741, 00738` — matching `visual_selection.json`).
- **Full 100-image test note:** Full 100-image local CPU regression is supported via `python scripts/verify_kaggle_reproducibility.py --limit 100 --device cpu` (~15–20 min on CPU); this report certifies the 10-image (100 Level-1 + 10 Level-2 evaluations) empirical sample and does **not** overclaim full 100-image fresh forward verification.
- **Thresholds enforced:** `|ΔZ| ≤ 0.002`, `|ΔPSNR| ≤ 0.02 dB`, `|ΔSSIM| ≤ 0.002`.

---

## 3. Empirical Results

### Level 1 — Post-Processing & Fusion Reproduction from Historical V4 Cache (100 evals: 10 images × M01–M10)

| Metric / Criterion | Measured Result | Threshold | Status |
|---|---|---|---|
| **Metric Regression Pass Rate** | **100 / 100** | 100 / 100 | **PASS** |
| **Bit-Exact Pixel Equality (`np.array_equal`)** | **72 / 100** *(analytical/SAME exact; ±1 LSB in CPU vs CUDA Fusion CNNs)* | Distinguished from metric parity | Verified |
| **Max `|ΔZ|`** | **`0.000426`** | `≤ 0.002` | **PASS** |
| **Max `|ΔPSNR|`** | **`0.001320 dB`** | `≤ 0.02 dB` | **PASS** |
| **Max `|ΔSSIM|`** | **`0.000013`** | `≤ 0.002` | **PASS** |

### Level 2 — Fresh Retinexformer V4 Backbone Inference vs Historical Kaggle V4 Cache (10 evals)

| Metric / Criterion | Measured Result | Threshold | Status |
|---|---|---|---|
| **Output Shape Match** | **10 / 10** (`400×600×3` uint8) | Exact | **PASS** |
| **Max Absolute Pixel Diff (`uint8`)** | **`1`** (±1/255 due to CPU vs CUDA FP32 rounding) | Not pixel-identical; bounded ±1 LSB | Verified |
| **Mean Pixel MAE (`uint8`)** | **`0.000216`** | — | Verified |
| **Max `|ΔZ|` vs Kaggle M01** | **`0.000014`** | `≤ 0.002` | **PASS** |
| **Max `|ΔPSNR|` vs Kaggle M01** | **`0.000087 dB`** | `≤ 0.02 dB` | **PASS** |
| **Max `|ΔSSIM|` vs Kaggle M01** | **`0.000003`** | `≤ 0.002` | **PASS** |
