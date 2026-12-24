# Implementation Plan — Low-Light Image Enhancement Studio

- **Target Delivery:** Ready for oral defense on Monday, December 28, 2026
- **Branch:** `dev/low-light-studio`
- **Target Platform:** Windows 10/11 (developed and verified on Linux with cross-platform PySide6 + PyTorch)

---

## 1. Architectural Overview

The application strictly separates GUI presentation, execution orchestration, neural inference, enhancement algorithms, scientific metrics, visualization, and configuration:

```text
LowLightEnhancement/
├── app/
│   ├── main.py                  # Entry point, theme, QApplication bootstrap
│   ├── ui/                      # MainWindow and 6 workspace views
│   ├── widgets/                 # Reusable image viewer, comparison slider, zoom/pan, pixel inspector
│   ├── controllers/             # QThread background workers & pipeline orchestration
│   └── resources/               # QSS stylesheet and static UI metadata
├── core/
│   ├── device_manager.py        # CPU/CUDA auto-detection & memory reporting
│   ├── image_io.py              # RGB/BGR conversion, float32 [0,1] normalization, pad-to-multiple-of-4
│   ├── metrics.py               # MLI, CI, Entropy, AG, Z-Reference, PSNR, SSIM, MAE, MSE, error maps
│   ├── inference.py             # Unified model inference runner with forward-hook shape capture
│   ├── pipeline.py              # End-to-end Backbone -> Enhancement -> Metrics pipeline
│   └── visualization.py         # Matplotlib figure generators, heatmaps, Pareto charts, comparison exports
├── models/
│   ├── retinexformer_arch.py    # Verified official RetinexFormer (MIT License, Yuanhao Cai)
│   ├── retinexformer_adapter.py # Checkpoint loader, SHA256 verification, forward hooks, odd-size padding
│   ├── registry.py              # Extensible model registry (V4, baseline, V6 plugin slot)
│   └── checkpoints/             # External checkpoint directory (.gitignored, manifest-tracked)
├── algorithms/
│   ├── base.py                  # EnhancementAlgorithm ABC and EnhancementResult dataclass
│   ├── registry.py              # Extensible algorithm registry
│   ├── same_adapter.py          # SAME / SAME V2.1 D04 adapter + external authoritative module loader
│   ├── classical/               # Verified classical methods (Gamma, CLAHE, Histogram Eq, MSR)
│   └── plugins/                 # Future V6 placeholder plugin (explicitly marked unavailable)
├── configs/                     # JSON configurations for models, algorithms, Z-Reference statistics
├── samples/                     # Small offline demo images + generator script
├── scripts/                     # setup_windows.ps1, run_demo.ps1, verify_environment.py, smoke_test.py
├── tests/                       # pytest unit, numerical, inference, pipeline, and GUI tests
├── docs/                        # Vietnamese & English defense documentation + Mermaid diagrams
└── research/manifests/          # Reproducibility registries for checkpoints, datasets, notebooks, experiments
```

---

## 2. Phased Implementation & Commit Plan

1. **Commit 1 (`docs: audit repository and define implementation plan`)**
   - `docs/PROJECT_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`
2. **Commit 2 (`chore: initialize project structure and dependencies`)**
   - `.gitignore`, `requirements.txt`, `THIRD_PARTY_LICENSES.md`, `configs/*`, `research/manifests/*`, package `__init__.py`
3. **Commit 3 (`feat: implement image IO and device management`)**
   - `core/device_manager.py`, `core/image_io.py`
4. **Commit 4 (`feat: integrate model registry and Retinexformer inference`)**
   - `models/retinexformer_arch.py`, `models/retinexformer_adapter.py`, `models/registry.py`, `core/inference.py`
5. **Commit 5 (`feat: integrate SAME enhancement pipeline`)**
   - `algorithms/base.py`, `algorithms/classical/*`, `algorithms/same_adapter.py`, `algorithms/plugins/v6_placeholder.py`, `algorithms/registry.py`, `core/pipeline.py`
6. **Commit 6 (`feat: implement scientific metric evaluator`)**
   - `core/metrics.py`, `core/visualization.py`
7. **Commit 7 (`test: verify metric and inference correctness`)**
   - `tests/test_image_io.py`, `tests/test_metrics.py`, `tests/test_inference.py`, `tests/test_algorithms.py`
8. **Commit 8 (`feat: build desktop application shell`)**
   - `app/resources/style.qss`, `app/widgets/image_viewer.py`, `app/widgets/comparison_slider.py`, `app/controllers/worker.py`, `app/ui/main_window.py`, `app/main.py`
9. **Commit 9 (`feat: implement enhancement workspace`)**
   - `app/ui/workspace_enhancement.py`
10. **Commit 10 (`feat: implement intermediate result visualization`)**
    - `app/ui/workspace_analysis.py`
11. **Commit 11 (`feat: implement architecture explorer`)**
    - `app/ui/workspace_architecture.py` (with verified source references and live forward-hook tensor shapes)
12. **Commit 12 (`feat: implement mathematical calculation lab`)**
    - `app/ui/workspace_math_lab.py` (18 interactive small-matrix numerical demonstrations)
13. **Commit 13 (`feat: implement evaluation and benchmark workspaces`)**
    - `app/ui/workspace_evaluation.py`, `app/ui/workspace_benchmark.py`
14. **Commit 14 (`feat: add demo mode and export functionality`)**
    - `samples/generate_samples.py`, demo sample images, `scripts/setup_windows.ps1`, `scripts/run_demo.ps1`, `scripts/verify_environment.py`, `scripts/smoke_test.py`, `run_windows.bat`
15. **Commit 15 (`test: add integration and regression tests`)**
    - `tests/test_pipeline_export.py`, `tests/test_gui_smoke.py` (offscreen PySide6 verification + screenshot capture)
16. **Commit 16 (`docs: add scientific verification and user guide`)**
    - Full documentation suite (`README.md`, `CHANGELOG.md`, `docs/USER_GUIDE.md`, `docs/ARCHITECTURE.md`, `docs/MATHEMATICAL_FOUNDATIONS.md`, `docs/SCIENTIFIC_VERIFICATION.md`, `docs/MODEL_INTEGRATION.md`, `docs/DEMO_SCRIPT.md`, `docs/DEFENSE_QUESTIONS.md`, `docs/PROJECT_STATUS.md`, `docs/KNOWN_LIMITATIONS.md`, `docs/RESEARCH_REPRODUCIBILITY.md`, `docs/diagrams/*.mmd`)
17. **Commit 17 (`chore: prepare demo release`)**
    - Final QA pass, screenshot verification, clean status check.

---

## 3. Acceptance & Scientific Integrity Rules

- Never fabricate live inference results or disguise precomputed/untrained outputs as trained V4 outputs.
- Never display PSNR/SSIM when no ground truth image is provided.
- Never mix validation (69 images) and test (100 images) benchmark splits.
- Explicitly mark unavailable intermediate maps and missing external assets (`V4_best_z.pth`, authoritative SAME source, authoritative competition evaluator).
- Keep all GUI inference asynchronous via `QThread` so the interface never freezes.
