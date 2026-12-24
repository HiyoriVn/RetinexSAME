# Project Audit — Low-Light Image Enhancement Studio

- **Audit Date:** 2026-12-24
- **Workspace Root:** `/home/antigravity/LowLightEnhancement`
- **Development Branch:** `dev/low-light-studio`
- **Auditor:** Antigravity Engineering Agent

---

## 1. Workspace & Repository Inspection

| Check | Result | Details |
|---|---|---|
| Existing local workspace files | None | `/home/antigravity` contained no pre-existing project repository, source code, checkpoints, or datasets. |
| Connected GitHub account | `HiyoriVn` | Authenticated via `gh` CLI. Audited accessible repositories; no existing Low-Light Image Enhancement / Retinexformer repository was present in the accessible list. |
| Connected Google Drive | `hiro9395.gg@gmail.com` | Audited via `gdrive readonly search`; no Retinexformer, `V4_best_z.pth`, SAME, or LOL-v2 project files were found. |
| Local Git initialization | Completed | Initialized `/home/antigravity/LowLightEnhancement` with dedicated development branch `dev/low-light-studio`. |
| Remote push destination | **PENDING / BLOCKED** | No target GitHub repository was attached to this workspace. All commits are preserved locally on `dev/low-light-studio` until target repository confirmation or creation. |

---

## 2. Official Upstream Reference Verification

| Component | Source | License | Status |
|---|---|---|---|
| Retinexformer Architecture | `caiyuanhao1998/Retinexformer` (`basicsr/models/archs/RetinexFormer_arch.py`) | MIT License (Copyright 2023 Yuanhao Cai) | **VERIFIED** |

### Verified Retinexformer Configuration

Inspected directly from `RetinexFormer_arch.py` (370 lines, line 365 confirms `RetinexFormer(stage=1, n_feat=40, num_blocks=[1, 2, 2])`):

- `in_channels`: `3`
- `out_channels`: `3`
- `n_feat`: `40`
- `stage`: `1`
- `level`: `2` (hardcoded in `RetinexFormer.__init__` when instantiating `RetinexFormer_Single_Stage`)
- `num_blocks`: `[1, 2, 2]` (Encoder L0: 1 IGAB block, Encoder L1: 2 IGAB blocks, Bottleneck: 2 IGAB blocks, Decoder L1: 2 IGAB blocks, Decoder L0: 1 IGAB block)
- Spatial divisibility requirement: `H` and `W` must be divisible by `4` (`2^level`) due to two stride-2 `Conv2d(4, 2, 1)` downsamplers and `ConvTranspose2d(2, 2, 0)` upsamplers.
- Key architectural findings verified from source:
  - `Illumination_Estimator.depth_conv` uses `groups=n_fea_in` (`groups=4`), not `groups=n_fea_middle`.
  - `RetinexFormer_Single_Stage.forward` computes `input_img = img * illu_map + img` (residual illumination multiplication).
  - `IG_MSA` performs transposed channel-wise multi-head self-attention (`O(HW * d^2)`) with `v = v * illu_attn` modulation and a 2-layer 3×3 depthwise positional embedding branch `pos_emb`.
  - `Denoiser` applies `PreNorm(dim, FeedForward(dim))` with `mult=4` and adds global residual `self.mapping(fea) + x`.

---

## 3. Asset & Dependency Audit

### Available / Verified

- Python 3.12.16 runtime in Linux Ubuntu 24.04 environment.
- `xvfb-run` and X11/OpenGL/XCB/XKB libraries available for headless PySide6 GUI verification and screenshot capture.
- Official `RetinexFormer_arch.py` (MIT License) retrieved and verified.
- Reproducible virtual environment `.venv` provisioned with `PySide6`, `torch` (CPU in remote VM; CUDA-compatible via PyTorch index on Windows), `opencv-python-headless`, `numpy`, `Pillow`, `scikit-image`, `matplotlib`, `einops`, `pytest`.

### Missing / Blocked User Assets

| Asset | Expected Identifier / Path | Status | Impact & Mitigation |
|---|---|---|---|
| Trained V4 checkpoint | `models/checkpoints/V4_best_z.pth`<br>SHA256: `fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe` | **MISSING (BLOCKED)** | Model loader, SHA256 verifier, and real PyTorch `RetinexFormer` inference are fully implemented. Without the weight file, V4 live inference is marked as missing checkpoint in the UI; an explicitly labelled *Untrained Architecture Verification* mode and classical baselines remain runnable, and dropping `V4_best_z.pth` into `models/checkpoints/` activates full V4 inference immediately. |
| Authoritative SAME / SAME V2.1 source | External research script (`same.py` / notebook export) | **MISSING (BLOCKED)** | `SameAdapter` implements dynamic loading for an authoritative external SAME module plus a clearly labelled **Reference Prototype (SAME D04)** implementing CLAHE (`clip=6`), multiscale detail decomposition (`gains=(12, 6, 0.5)`, `detail_mix=0.25`), gamma (`0.95`), parallel/sequential fusion (`alpha=1.0`), and soft luminance limiting. Explicitly labelled as unverified against the original research script until supplied. |
| Authoritative competition evaluator source | External evaluation script | **MISSING (BLOCKED)** | `core/metrics.py` implements the exact documented specification (OpenCV Lab `L` normalized to `[0, 1]`, population std `ddof=0` for CI, 256-bin Shannon entropy, shared upper-left finite differences for AG, PSNR/SSIM/MAE/MSE with GT, and fixed-reference Z-Reference). Exact parity check against external evaluator script is pending supply. |
| Historical benchmark CSVs & LOL-v2 dataset | `research/benchmarks/*.csv`, `samples/` | **MISSING** | Historical reference summary rows from the project brief (V4 + SAME D04 val=69 and test=100) are stored in a clearly tagged historical reference manifest (`research/manifests/historical_reference_results.csv`). Synthetic deterministic low-light demo samples are generated locally for offline demo and automated testing without fabricating LOL-v2 images. |
| V6 source & checkpoint | `algorithms/plugins/` | **FUTURE / NOT IMPLEMENTED** | Extensible `EnhancementPlugin` and `ModelPlugin` registry interfaces are implemented with a clearly marked non-functional V6 placeholder registration stub. |
