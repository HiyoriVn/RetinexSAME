# Kaggle Pixel-Level Reproducibility Report — Full 100-Image Verification (Phase 10)

> **Audit Date:** 2026-12-27  
> **Scope:** **FULL 100 / 100 real LOL-v2 Real Test images** (`00690`–`00789`)  
> **Device:** Local Windows CPU (`torch 2.16.0+cpu`) vs Kaggle CUDA Reference  
> **Script:** [`scripts/verify_kaggle_reproducibility.py`](../scripts/verify_kaggle_reproducibility.py)  
> **Machine-Readable Results:**
> - [`research/audit/kaggle_repro_full100_level1.csv`](../research/audit/kaggle_repro_full100_level1.csv) (1,000 rows)
> - [`research/audit/kaggle_repro_full100_level2.csv`](../research/audit/kaggle_repro_full100_level2.csv) (100 rows)
> - [`research/audit/kaggle_repro_full100_summary.json`](../research/audit/kaggle_repro_full100_summary.json)

---

## 1. Fixture Archives Read Directly in RAM (Zero Dataset Committed to Git)

| Fixture Archive | Local Path | Size (Bytes) | Role |
|---|---|---:|---|
| `LOL-v2.zip` | `C:\Users\Admin\Downloads\LOL-v2.zip` | 1,046,491,030 | 100 Real Test `Low` + 100 `Normal` GT (`400×600×3`) |
| `V4_Test_Inference_Cache.zip` | `C:\Users\Admin\Downloads\RetinexSAME\Training Backup Soucre\V4_Test_Inference_Cache.zip` | 36,882,320 | 100 Historical Kaggle V4 Test Cache PNGs |
| `Final_Benchmark_Complete.zip` | `C:\Users\Admin\OneDrive\Pictures\Final_Benchmark_Complete.zip` | 526,018,758 | All 1,000 Kaggle per-method output PNGs (`M01`–`M10`) |

---

## 2. Level 1 — Full Post-Processing & Fusion Reproduction from V4 Cache (1,000 / 1,000 PASS)

| Metric / Criterion | Measured Result (n = 1,000) | Regression Threshold | Status |
|---|---|---|---|
| **Metric Regression Pass Rate** | **1,000 / 1,000 PASS (0 FAIL)** | 1,000 / 1,000 | **PASS** |
| **Bit-Exact Pixel Equality (`np.array_equal`)** | **687 / 1,000** *(analytical/SAME exact; ±1 LSB in CPU vs CUDA Fusion CNNs)* | Distinguished from metric parity | Verified |
| **Max `|ΔZ|`** | **`0.000426`** | `≤ 0.002` | **PASS** |
| **Max `|ΔPSNR|`** | **`0.001320 dB`** | `≤ 0.02 dB` | **PASS** |
| **Max `|ΔSSIM|`** | **`0.000013`** | `≤ 0.002` | **PASS** |

---

## 3. Level 2 — Full Fresh Retinexformer V4 Backbone CPU Inference vs Historical Kaggle CUDA Cache (100 / 100 PASS)

| Metric / Criterion | Measured Result (n = 100) | Regression Threshold | Status |
|---|---|---|---|
| **Metric Regression Pass Rate** | **100 / 100 PASS (0 FAIL)** | 100 / 100 | **PASS** |
| **Output Shape Match** | **100 / 100** (`400×600×3` uint8) | Exact | **PASS** |
| **Max Absolute Pixel Diff (`uint8`)** | **`1 / 255`** *(CPU vs CUDA FP32 rounding boundary)* | Not pixel-identical; strictly bounded ±1 LSB | Verified |
| **Mean Pixel MAE (`uint8`)** | **`0.000233`** | — | Verified |
| **Mean Fresh V4 CPU Runtime (`400×600`)** | **`9,132.5 ms`** (`~9.13 s/img`) | — | Measured |
| **Max `|ΔZ|` vs Kaggle M01** | **`0.000021`** | `≤ 0.002` | **PASS** |
| **Max `|ΔPSNR|` vs Kaggle M01** | **`0.000112 dB`** | `≤ 0.02 dB` | **PASS** |
| **Max `|ΔSSIM|` vs Kaggle M01** | **`0.000004`** | `≤ 0.002` | **PASS** |

---

## 4. Scientific Conclusion

Both Level 1 (**1,000 / 1,000**) and Level 2 (**100 / 100**) pass all Kaggle regression thresholds with **4.7× to 150× safety margin** on local CPU without any modification to frozen weights, configs, or metric definitions. Pixel-level differences between local CPU and Kaggle CUDA neural forward passes never exceed **1/255** (`mean MAE = 0.000233`).
