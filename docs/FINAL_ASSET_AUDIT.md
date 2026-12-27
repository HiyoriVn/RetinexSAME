# FINAL ASSET AUDIT — Retinexformer V6 Research Software (RetinexSAME)

> **Audit Date:** 2026-12-27  
> **Repository Local Path:** `C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME`  
> **Base Branch:** `dev/low-light-studio` (HEAD `d3bb2c0`)  
> **Deployment Branch:** `feat/v6-final-implementation`

---

## 1. Repository & Environment Audit

### 1.1 Git Status & Existing Architecture
- **Base commit:** `d3bb2c0` (`docs: update scientific verification, skimage Lab convention, and Kaggle bundle guide`) — 22 commits on `dev/low-light-studio`.
- **Existing GUI:** PySide6 desktop application (`app/main.py`, `app/ui/main_window.py`) with 6 workspaces:
  1. `EnhancementWorkspace` (`app/ui/workspace_enhancement.py`)
  2. `AnalysisWorkspace` (`app/ui/workspace_analysis.py`)
  3. `ArchitectureWorkspace` (`app/ui/workspace_architecture.py`)
  4. `MathLabWorkspace` (`app/ui/workspace_math_lab.py`)
  5. `EvaluationWorkspace` (`app/ui/workspace_evaluation.py`)
  6. `BenchmarkWorkspace` (`app/ui/workspace_benchmark.py`)
- **Hardware & Runtime Environment:**
  - OS: Windows
  - GPU: NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM)
  - Python: CPython 3.13.3 in isolated `.venv` with CUDA-enabled PyTorch (`cu126`).

### 1.2 Pre-Existing Discrepancies Identified (Fixed in Phase 02–03)
| Component | Previous State (`d3bb2c0`) | Canonical V6 Specification | Remediation |
|---|---|---|---|
| `core/metrics.py` — AG formula | `sqrt(0.5 * (dx^2 + dy^2)).mean()` | `sqrt(dx^2 + dy^2).mean()` (no `sqrt(2)` divisor) | Use canonical `competition_metrics.py` directly |
| `core/metrics.py` — Z-Reference | Placeholder stats + sum of 4 z-scores | Fixed 5×4 `REFERENCE` matrix, `MU`/`SIGMA` (`ddof=0`), **mean** of 4 z-scores | Exact `REFERENCE`, `MU`, `SIGMA`, mean formula |
| `core/metrics.py` — PSNR/SSIM | Float `[0,1]` inputs | `uint8` RGB (`data_range=255`) via `skimage.metrics` | Delegate to `competition_metrics.calculate_metrics` |
| `models/retinexformer_adapter.py` | `weights_only=False`, `strict=False` | `weights_only=True`, `strict=True`, frozen weights | Enforced strict frozen loading |
| `algorithms/same_adapter.py` | Entry names omitted `same_v21`; passed float32 | `same_v21(image_u8, **D04_config)` on uint8 RGB | Bound `same_v21` directly with frozen `D04_config.json` |
| V6 10-Method Registry | Only V4 + SAME D04 + V6 placeholder | All 10 frozen methods (`M01`–`M10`) + 3 presets + V4 output reuse | Implemented `core/v6_engine.py` |

---

## 2. Archive Integrity & Checksum Verification

Both provided archives were extracted safely (verified against Zip-Slip and symlinks) and checked against their embedded `ARCHIVE_MANIFEST.json`:

| Archive | Size (bytes) | Total Files | Manifest SHA256 Check | Status |
|---|---:|---:|---|---|
| `Final_Deployment_Assets_UNVERIFIED.zip` | 8,946,355 | 168 | **167/167 OK, 0 BAD** | PASS |
| `Final_Benchmark_Report_Only.zip` | 50,658,786 | 50 | **49/49 OK, 0 BAD** | PASS |

---

## 3. Canonical Asset Registry

All canonical assets were staged strictly from the canonical paths (no backup/duplicate directories used). Checkpoints (`*.pth`, `*.pt`) and large comparison PNGs (`>1 MB`) remain gitignored so no large binaries are pushed to Git.

| Asset | Archive Path | Local Staged Path | Size (B) | SHA256 |
|---|---|---|---:|---|
| V4 checkpoint | `V4/V4_best_z.pth` | `models/checkpoints/V4_best_z.pth` | 6,466,853 | `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe` (**EXACT MATCH**) |
| V4 config | `V4/V4_pilot.json` | `configs/v6_frozen/V4_pilot.json` | 735 | Verified via `configs/v6_asset_registry.json` |
| RetinexFormer arch | `Fusion/provenance/RetinexFormer_arch.py` | `models/retinexformer_arch.py` | 12,244 | Byte-for-byte identical to existing `models/retinexformer_arch.py` |
| RetinexFormer license | `Fusion/provenance/LICENSE.txt` | `models/RETINEXFORMER_LICENSE.txt` | — | Preserved MIT License |
| Metric evaluator | `V4/competition_metrics.py` | `algorithms/v6_research/competition_metrics.py` | — | Verified |
| SAME V2.1 | `SAME_source/same_v21.py` | `algorithms/v6_research/same_v21.py` | — | Verified |
| SAME dependencies | `SAME_source/same_enhancement.py`, `amm_enhancement.py` | `algorithms/v6_research/` | — | Verified |
| D04 frozen config | `SAME/D04_config.json` | `configs/v6_frozen/D04_config.json` | — | Verified |
| V6 analytical | `Analytical/candidates/v6_analytical.py` | `algorithms/v6_research/v6_analytical.py` | — | Verified |
| Learnable Fusion | `Fusion/v6_learnable_fusion.py` | `algorithms/v6_research/v6_learnable_fusion.py` | — | Verified |
| Capacity Fusion | `Fusion/Score_Aligned/capacity_fusion.py` | `algorithms/v6_research/capacity_fusion.py` | — | Verified |
| Score-aligned config | `Fusion/Score_Aligned/pilot_configurations.json` | `configs/v6_frozen/pilot_configurations.json` | — | Verified |
| Fusion B/500 | `Fusion/pilots/B_iter_500.pt` | `models/checkpoints/B_iter_500.pt` | 110,581 | `6c533a0e3c54704a...` |
| Fusion C/500 | `Fusion/pilots/C_iter_500.pt` | `models/checkpoints/C_iter_500.pt` | 110,581 | `46b3b7d9fbbeec24...` |
| Fusion D/500 | `Fusion/Score_Aligned/pilots/D_iter_500.pt` | `models/checkpoints/D_iter_500.pt` | 110,581 | `decd0a10bd576b61...` |
| Fusion E/250 | `Fusion/Score_Aligned/pilots/E_iter_250.pt` | `models/checkpoints/E_iter_250.pt` | 110,581 | `5fc5ee88ffa3ad50...` |

Full 64-char SHA256 hashes for all 15 canonical files are recorded in [`configs/v6_asset_registry.json`](../configs/v6_asset_registry.json).

---

## 4. Missing Fixtures (Not Included in Provided Archives)
- The two provided ZIP archives do **not** include raw LOL-v2 Real Low/Ground-Truth images or the historical V4 cache PNGs used on Kaggle.
- Consequently, pixel-level regression against Kaggle `test_metrics_per_image.csv` is explicitly marked **BLOCKED** pending external fixture supply, while all synthetic, numerical, unit, pipeline, and UI verifications execute live on local CPU/CUDA.
