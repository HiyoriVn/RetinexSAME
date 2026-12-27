# ASSET INTEGRITY FINAL — RetinexSAME V6

> **Audit Date:** 2026-12-27  
> **Branch:** `feat/v6-final-implementation`  
> **Inventory CSV:** [`research/audit/asset_inventory.csv`](../research/audit/asset_inventory.csv)

---

## 1. Reconciliation of Previous Audit Discrepancies

An independent byte-level check against the actual files on disk reconciled the following discrepancies from `docs/FINAL_ASSET_AUDIT.md`:

| Asset | Previously Documented in `FINAL_ASSET_AUDIT.md` | Actual Disk Size (Bytes) | Registry (`configs/v6_asset_registry.json`) | Resolution |
|---|---|---:|---:|---|
| `models/checkpoints/V4_best_z.pth` | 6,466,853 B (inaccurate estimate) | **6,478,539 B** | 6,478,539 B | Reconciled to exact **6,478,539 B**; SHA256 exact match `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe` |
| `configs/v6_frozen/V4_pilot.json` | 735 B (inaccurate estimate) | **805 B** | 805 B | Reconciled to exact **805 B** |
| `models/retinexformer_arch.py` | Claimed byte-identical (12,244 B) | **12,682 B** | — | **Not byte-identical** due to Git Windows CRLF line-ending normalization (`kaggle_copy_crlf_normalized`); identical after LF normalization, zero code changes |

---

## 2. Canonical Asset Verification Table (17 Files)

All 5 checkpoints passed strict PyTorch loading (`weights_only=True`, `strict=True`), frozen parameter checks (`requires_grad=False`, `eval()`), and exact parameter count verification.

| Asset | Kind | Local Path | Size (B) | SHA256 (Prefix) | Provenance Class | Strict Load | Params | Frozen | Git State |
|---|---|---|---:|---|---|---|---:|---|---|
| `V4_best_z.pth` | checkpoint | `models/checkpoints/V4_best_z.pth` | 6,478,539 | `fdd3c73bca95bd09` | `kaggle_original_byte_identical` | True | 1,605,701 | True | `gitignored` |
| `B_iter_500.pt` | checkpoint | `models/checkpoints/B_iter_500.pt` | 110,581 | `6c533a0e3c54704a` | `kaggle_original_byte_identical` | True | 26,642 | True | `gitignored` |
| `C_iter_500.pt` | checkpoint | `models/checkpoints/C_iter_500.pt` | 110,581 | `46b3b7d9fbbeec24` | `kaggle_original_byte_identical` | True | 26,642 | True | `gitignored` |
| `D_iter_500.pt` | checkpoint | `models/checkpoints/D_iter_500.pt` | 110,581 | `decd0a10bd576b61` | `kaggle_original_byte_identical` | True | 26,642 | True | `gitignored` |
| `E_iter_250.pt` | checkpoint | `models/checkpoints/E_iter_250.pt` | 110,581 | `5fc5ee88ffa3ad50` | `kaggle_original_byte_identical` | True | 26,642 | True | `gitignored` |
| `RetinexFormer_arch.py` | source | `models/retinexformer_arch.py` | 12,682 | `7a7cd9d3be146c24` | `kaggle_copy_crlf_normalized` | N/A | — | N/A | `tracked` |
| `RETINEXFORMER_LICENSE.txt` | license | `models/RETINEXFORMER_LICENSE.txt` | 1,068 | `8c9e6d5a7b28e0fb` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `same_v21.py` | source | `algorithms/v6_research/same_v21.py` | 3,206 | `8d17f169f8aa5935` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `same_enhancement.py` | source | `algorithms/v6_research/same_enhancement.py` | 8,768 | `834081471b68c924` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `amm_enhancement.py` | source | `algorithms/v6_research/amm_enhancement.py` | 10,039 | `92ab27448120dc74` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `v6_analytical.py` | source | `algorithms/v6_research/v6_analytical.py` | 23,032 | `38137d72996eba20` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `v6_learnable_fusion.py` | source | `algorithms/v6_research/v6_learnable_fusion.py` | 2,653 | `0d60fe6ba856ef4c` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `capacity_fusion.py` | source | `algorithms/v6_research/capacity_fusion.py` | 717 | `98eff3fcd5747bf4` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `competition_metrics.py` | source | `algorithms/v6_research/competition_metrics.py` | 1,546 | `55ec90a3315fe65a` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `D04_config.json` | config | `configs/v6_frozen/D04_config.json` | 347 | `1c6d6e111270c6af` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `V4_pilot.json` | config | `configs/v6_frozen/V4_pilot.json` | 805 | `3f39ed3f44644f28` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |
| `pilot_configurations.json` | config | `configs/v6_frozen/pilot_configurations.json` | 1,829 | `0daaa8e314a74c6c` | `kaggle_original_byte_identical` | N/A | — | N/A | `tracked` |

---

## 3. Provenance Classification
- **`kaggle_original_byte_identical` (16/17 files):** SHA256 identical bit-for-bit to `Final_Deployment_Assets_UNVERIFIED.zip`.
- **`kaggle_copy_crlf_normalized` (1/17 files):** `models/retinexformer_arch.py` differs only in line endings (Windows CRLF vs Kaggle LF); identical Python AST and mathematics.
- **`runtime_adapted_local` (0/17 canonical files):** Runtime integration wrappers live strictly in separate application modules (`core/v6_engine.py`, `core/metrics.py`, `models/retinexformer_adapter.py`, `algorithms/same_adapter.py`) so canonical research sources remain unmodified.
