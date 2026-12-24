# Changelog

All notable changes to **Low-Light Image Enhancement Studio** are documented in this file.

## [1.0.0-rc1] — 2026-12-24

### Added
- **Phase 0 Audit & Architecture:** Created `docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, modular package tree, reproducible `requirements.txt`, `.gitignore`, and MIT license attribution (`THIRD_PARTY_LICENSES.md`).
- **Core Image IO & Device Management:** Canonical RGB/BGR conversion, `[0, 1]` float32 normalization, reflect padding/cropping to multiples of 4 for U-Net divisibility, SHA256 file hashing, and automatic CPU/CUDA detection.
- **Verified Retinexformer Integration:** Integrated official MIT-licensed `RetinexFormer` architecture (`in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2]`) with SHA256 checkpoint verification, runtime PyTorch forward hooks, and extensible `ModelRegistry` with V6 plugin slot.
- **SAME V2.1 D04 & Classical Algorithms:** Implemented `SameAdapter` (with external authoritative module hook + clearly labelled Reference Prototype D04), verified classical baselines (CLAHE, Gamma, Histogram Equalization, MSR, NoOp), and V6 placeholder plugin.
- **Scientific Metrics Evaluator:** Implemented OpenCV Lab L `[0,1]` pipeline for MLI, CI (`ddof=0`), 256-bin Shannon Entropy, upper-left finite-difference AG, configurable Z-Reference, and GT-gated PSNR/SSIM/MAE/MSE/Error Map.
- **PySide6 Desktop Application (6 Workspaces):** Image Enhancement, Algorithm Analysis, Architecture Explorer (with live forward-hook tensor probe), Mathematical Calculation Lab (18 interactive numerical demos), Quantitative Evaluation, and Benchmark Comparison (with split isolation, Pareto front, and batch evaluation).
- **Demo Mode & Windows Tooling:** Offline synthetic demo sample generator, `scripts/setup_windows.ps1`, `scripts/run_demo.ps1`, `run_windows.bat`, `scripts/verify_environment.py`, `scripts/smoke_test.py`, and automated screenshot capture.
- **Testing & Defense Documentation:** Full pytest suite covering IO, metrics, inference, algorithms, exports, and headless GUI; comprehensive Vietnamese/English defense documentation and Mermaid architecture diagrams.
