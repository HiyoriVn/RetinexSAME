# SCIENTIFIC VERIFICATION — Metrics & Final Benchmark V6

> **Verification Date:** 2026-12-27  
> **Official Competition Scoring Specification:** **`OFFICIAL SCORING NOT VERIFIED`** (no official competition prompt PDF/document specifying leaderboard aggregation was found on the local machine; Z-Reference is strictly reported as a fixed-reference research score).  
> **Machine-Readable Audit Artifacts:**
> - [`research/audit/benchmark_recomputed.csv`](../research/audit/benchmark_recomputed.csv)
> - [`research/audit/benchmark_parity.csv`](../research/audit/benchmark_parity.csv)
> - [`research/audit/metric_formula_verification.json`](../research/audit/metric_formula_verification.json)

---

## 1. Metric Evaluator Audit (`core/metrics.py` vs `algorithms/v6_research/competition_metrics.py`)

| Check | Specification | Verified Implementation | Status |
|---|---|---|---|
| 1. Channel order | RGB uint8 HWC | `core/image_io.py` converts BGR→RGB on load; evaluator takes RGB uint8 | **PASS** |
| 2. CIELAB L* | `clip(rgb2lab(rgb/255.0)[:, :, 0] / 100.0, 0, 1)` | Exact delegation to `competition_metrics.calculate_metrics` | **PASS** |
| 3. CI | Population std (`ddof=0`) | `L.std(ddof=0)` | **PASS** |
| 4. Entropy | `rint(L*255).astype(uint8)`, 256 bins, `log2` | `np.bincount(..., minlength=256)`, `-(p * np.log2(p)).sum()` | **PASS** |
| 5. AG | Shared forward differences, **no** `/ sqrt(2)` | `np.sqrt(dx**2 + dy**2).mean()` | **PASS** |
| 6. PSNR / SSIM | `data_range=255`, `channel_axis=-1` | `skimage.metrics` on uint8; `inf` when identical | **PASS** |
| 7. MAE / MSE | Float64 RGB normalized to `[0, 1]` | `np.abs(rgb - gt_float).mean()`, `((rgb - gt_float)**2).mean()` | **PASS** |
| 8. Reference Matrix | Fixed 5×4 `REFERENCE`, `MU`, `SIGMA` (`ddof=0`) | Exact hardcoded `REFERENCE` in `core/metrics.py` & `configs/metrics_reference.json` | **PASS** |
| 9. Frozen Reference | Never recomputed on user/test set | Verified static `MU`, `SIGMA` | **PASS** |
| 10. Missing GT | `PSNR/SSIM/MAE/MSE` must be `None` → `N/A` | Verified in `MetricReport` and GUI (`N/A`) | **PASS** |

---

## 2. Independent Recomputation from `test_metrics_per_image.csv` (1,000 Evaluations)

- **Integrity check:** 10 methods × 100 unique test image IDs = **1,000 rows**; zero duplicate IDs per method; identical 100-image ID set across all 10 methods (**PASS**).
- **Parity against `FINAL_RESULTS.csv`:**
  - Max `|ΔZ|`: **`4.44 × 10⁻¹⁶`**
  - Max `|ΔPSNR|`: **`3.55 × 10⁻¹⁵` dB**
  - Max `|ΔSSIM|`: **`2.22 × 10⁻¹⁶`**
- **Linearity equivalence (`mean(per-image Z)` vs `Z(mean metrics)`):** Max difference across all 10 methods is **`4.44 × 10⁻¹⁵`** (exact under fixed `MU`, `SIGMA`).

| ID | Method | Recomputed Z-Ref | Recomputed PSNR | Recomputed SSIM | Max Diff vs Kaggle |
|---|---|---:|---:|---:|---:|
| M05 | SAME_D *(Val-selected)* | 3.921185 | 12.056314 | 0.345156 | `< 1e-15` |
| M04 | SAME_F | 3.685309 | 12.601401 | 0.395501 | `< 1e-15` |
| M02 | D04 | 3.669304 | 12.558703 | 0.410407 | `< 1e-15` |
| M07 | C/500+D04 | 3.637086 | 12.735616 | 0.408386 | `< 1e-15` |
| M08 | D/500+D04 | 3.635184 | 12.746804 | 0.408861 | `< 1e-15` |
| M10 | E/250+D04 | 3.598980 | 12.942671 | 0.406112 | `< 1e-15` |
| M03 | Tone_pilot | 2.275641 | 16.555748 | 0.781265 | `< 1e-15` |
| M01 | V4 | 2.264101 | 16.631511 | 0.781735 | `< 1e-15` |
| M06 | B/500 | 2.097659 | 17.608755 | 0.793297 | `< 1e-15` |
| M09 | E/250 | 2.048726 | 18.060536 | 0.797415 | `< 1e-15` |

---

## 3. Paired Analysis, Bootstrap CI, Pareto Front & Validation Selection

- **Validation Selection Confirmation (`candidate_registry.csv`):** `M05 SAME_D` achieved the highest validation Z-Reference (`val_Z = 3.37212`, `val_PSNR = 14.304`, `val_SSIM = 0.40309`) prior to final test evaluation.
- **Paired Comparison (`M05 SAME_D` vs `M02 D04`, n = 100):**
  - Wins on Z-Reference: **100 / 100 test images**
  - Mean paired ΔZ: **+0.251881** — canonical Kaggle `paired_bootstrap.csv` 95% CI: **`[0.240312, 0.264415]`** *(independent 10,000-resample check with `seed=42`: `[0.240312, 0.264148]`, differing by `0.000267` on upper bound due to Monte Carlo RNG seed)*
  - Mean paired ΔPSNR: **−0.502390 dB**
  - Mean paired ΔSSIM: **−0.065251**
- **Pareto Fronts (independently verified):**
  - **Z vs PSNR:** `M09, M06, M01, M03, M10, M08, M07, M04, M05` (`M02` dominated by `M04` on both Z and PSNR)
  - **Z vs SSIM:** `M09, M06, M01, M03, M02, M04, M05`
