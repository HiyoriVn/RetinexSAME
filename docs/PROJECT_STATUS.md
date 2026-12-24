# Project Status & QA Acceptance Matrix

- **Date:** 2026-12-24
- **Branch:** `dev/low-light-studio`
- **Test Suite Result:** `24 passed, 1 skipped` (CUDA test skipped on CPU-only VM)

| # | Acceptance Criterion | Status | Evidence / Notes |
|---|---|---|---|
| 1 | Application launches successfully | **PASS** | Verified via `tests/test_gui_smoke.py` and `scripts/capture_screenshots.py` across all 6 workspaces. |
| 2 | GUI remains responsive during processing | **PASS** | All inference and batch evaluation execute inside `QThread` (`app/controllers/worker.py`) with progress & cancel support. |
| 3 | Actual inference works with available model assets | **PASS (Arch) / BLOCKED (V4 weights)** | Official `RetinexFormer(n_feat=40, stage=1, num_blocks=[1,2,2])` forward pass + 15 forward hooks verified on CPU. Trained `V4_best_z.pth` is not present in the workspace (handled gracefully with SHA256 verifier). |
| 4 | SAME runs using verified implementation | **BLOCKED (Authoritative Source) / PASS (Reference Prototype)** | `SameAdapter` implements D04 parameters (`clip=6, gains=(12,6,0.5), detail_mix=0.25, gamma=0.95, parallel, alpha=1.0`) and external module hook; awaiting user's authoritative SAME Python file for bit-for-bit verification. |
| 5 | Images can be loaded and exported | **PASS** | Verified Unicode path load/save, enhanced export, side-by-side comparison strip, and multi-panel analysis grid export (`tests/test_image_io.py`, `tests/test_pipeline_export.py`). |
| 6 | Metric calculations pass numerical tests | **PASS** | Constant images, identical PSNR/SSIM, known entropy (0/1/8 bits), upper-left AG, `ddof=0` CI, and Z-score tests all pass (`tests/test_metrics.py`). |
| 7 | Mathematical demonstrations calculate real values | **PASS** | All 18 interactive small-matrix demos in Workspace 4 verified live in `tests/test_gui_smoke.py`. |
| 8 | Architecture diagrams match verified source code | **PASS** | Verified directly against `models/retinexformer_arch.py` (`caiyuanhao1998/Retinexformer`, MIT License) + live PyTorch forward-hook tensor shapes. |
| 9 | Benchmark imports work | **PASS** | Historical reference CSV loaded with strict validation/test split separation, Pareto front plotting, and live batch evaluation support. |
| 10 | Missing assets handled gracefully | **PASS** | Missing `V4_best_z.pth` and unimplemented V6 plugin show clear Vietnamese status & warnings without crashing. |
| 11 | Documentation consistent with implementation | **PASS** | Complete Vietnamese/English documentation suite + Mermaid diagram created and cross-checked. |
| 12 | Git commits logically separated | **PASS** | Clean, atomic commit history on `dev/low-light-studio`. |
| 13 | Development branch pushed to GitHub | **BLOCKED (Target Repo Pending)** | No target GitHub repository was attached to the workspace. All commits are preserved locally on `dev/low-light-studio` ready to push once the target repo is confirmed or created. |
