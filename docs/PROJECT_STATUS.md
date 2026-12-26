# Project Status & QA Acceptance Matrix

- **Date:** 2026-12-24
- **GitHub Repository:** `https://github.com/HiyoriVn/RetinexSAME` (renamed from `LowLightEnhancement`)
- **Development Branch:** `dev/low-light-studio` (not merged to `main`)
- **Test Suite Result:** `31 passed, 2 skipped` (CUDA test skipped on CPU-only VM; live Kaggle bundle regression test skipped awaiting bundle import)

| # | Acceptance Criterion | Status | Evidence / Notes |
|---|---|---|---|
| 1 | Application launches successfully | **PASS** | Verified via `tests/test_gui_smoke.py` and `scripts/capture_screenshots.py` across all 6 workspaces. |
| 2 | GUI remains responsive during processing | **PASS** | All inference and batch evaluation execute inside `QThread` (`app/controllers/worker.py`) with progress & cancel support. |
| 3 | Actual inference works with available model assets | **PASS (Arch) / BLOCKED (V4 weights)** | Official `RetinexFormer(n_feat=40, stage=1, num_blocks=[1,2,2])` forward pass + 15 forward hooks verified on CPU. Trained `V4_best_z.pth` is awaiting Kaggle bundle import. |
| 4 | SAME runs using verified implementation | **BLOCKED (Authoritative Source)** | `AuthoritativeSameD04` (`same_d04`) is strictly separated from `SameReferencePrototype` (`same_reference_prototype`); awaiting `same_enhancement.py` / `same_v21.py` from Kaggle bundle. |
| 5 | Evaluator uses `skimage.color.rgb2lab` on `[0,1]` RGB | **PASS (Convention) / BLOCKED (Parity)** | Implemented in `core/metrics.py` & `core/image_io.py`; numerical parity NOT claimed until `competition_metrics.py` is imported and verified via `core/bundle_regression.py`. |
| 6 | Kaggle ZIP deployment bundle import & validation | **PASS** | Safe extraction (Zip-Slip/symlink/size guards), SHA256 manifest verification, AST dependency checking, GUI & CLI importers, and regression framework verified (`tests/test_bundle_importer.py`). |
| 7 | Images can be loaded and exported | **PASS** | Verified Unicode path load/save, enhanced export, side-by-side comparison strip, and multi-panel analysis grid export. |
| 8 | Metric calculations pass numerical tests | **PASS** | Constant images, identical PSNR/SSIM, known entropy (0/1/8 bits), upper-left AG, `ddof=0` CI, Z-score, and `skimage.color.rgb2lab` convention all pass (`tests/test_metrics.py`). |
| 9 | Mathematical demonstrations calculate real values | **PASS** | All 18 interactive small-matrix demos in Workspace 4 verified live in `tests/test_gui_smoke.py`. |
| 10 | Architecture diagrams match verified source code | **PASS** | Verified directly against `models/retinexformer_arch.py` (`caiyuanhao1998/Retinexformer`, MIT License) + live PyTorch forward-hook tensor shapes. |
| 11 | Benchmark imports work | **PASS** | Historical reference CSV loaded with strict validation/test split separation, Pareto front plotting, and live batch evaluation support. |
| 12 | Missing assets handled gracefully & V6 extensible | **PASS** | Missing Kaggle assets show clear status; V6 plugin slots remain cleanly extensible without modifying V4 pipeline. |
| 13 | Development branch pushed to GitHub | **PASS** | Pushed to `https://github.com/HiyoriVn/LowLightEnhancement` on branch `dev/low-light-studio` without rewriting history or merging to `main`. |
