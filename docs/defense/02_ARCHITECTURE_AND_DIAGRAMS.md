# 08B. Architecture & System Diagrams — RetinexSAME V6

> **Attribution Boundary:**
> - **Upstream (MIT License, Cai et al., ICCV 2023):** `models/retinexformer_arch.py` (`RetinexFormer`, `Illumination_Estimator`, `IG_MSA`, `IGAB`, `Denoiser`, `RetinexFormer_Single_Stage`).
> - **Team-Developed Research & Software:** V4 metric-aware fine-tuning, `same_v21.py` / `same_enhancement.py` / `amm_enhancement.py`, `v6_analytical.py` (`SAME_D`, `SAME_F`, `Tone_pilot`), `V6LearnableFusion` / `CapacityFusion` (`M06`–`M10`), `competition_metrics.py` Z-Reference integration, and the 7-workspace PySide6 desktop application (`app/`, `core/`).

---

## 1. End-to-End Processing & 10-Method V6 Registry

```mermaid
flowchart LR
    IN["Low RGB uint8 (H, W, 3)"] --> PAD["Reflect Pad to 4k (1, 3, Hp, Wp)"]
    PAD --> V4["Frozen Retinexformer V4 (1,605,701 params)"]
    V4 --> CROP["Crop & Quantize uint8 (H, W, 3)"]
    CROP --> M01["M01: V4"]
    CROP --> D04["SAME V2.1 D04 (Frozen)"] --> M02["M02: V4 -> D04"]
    IN --> ANA["v6_analytical.py"]
    CROP --> ANA
    ANA --> M03["M03: Tone_pilot"]
    ANA --> M04["M04: SAME_F (Balanced)"]
    ANA --> M05["M05: SAME_D (Competition)"]
    IN --> FUS["Learnable / Capacity Fusion (26,642 params)"]
    CROP --> FUS
    FUS --> M06["M06: B/500"]
    FUS --> M09["M09: E/250 (Restoration)"]
    FUS --> D04F["Quantize uint8 -> SAME D04"]
    D04F --> M07["M07: C/500 + D04"]
    D04F --> M08["M08: D/500 + D04"]
    D04F --> M10["M10: E/250 + D04"]
```

---

## 2. Retinexformer V4 Architecture & Verified Tensor Shapes (`n_feat=40, stage=1, num_blocks=[1,2,2]`)

For an example input `(1, 3, H, W)` (padded to multiple of 4, e.g., `H=400, W=600`):

```mermaid
flowchart TD
    X["Input x: (1, 3, H, W)"] --> MEAN["mean_c = mean(x, dim=1): (1, 1, H, W)"]
    X --> CAT["concat([x, mean_c]): (1, 4, H, W)"]
    MEAN --> CAT
    CAT --> IE["Illumination_Estimator (Conv1x1->DWConv5x5->Conv1x1)"]
    IE --> IFEA["illu_fea: (1, 40, H, W)"]
    IE --> IMAP["illu_map: (1, 3, H, W)"]
    X --> MUL["input_lu = x * illu_map + x: (1, 3, H, W)"]
    IMAP --> MUL
    MUL --> EMB["Denoiser.embedding Conv3x3: (1, 40, H, W)"]
    EMB --> E0["Encoder 0 IGAB (1 blk, heads=1): (1, 40, H, W)"]
    IFEA --> E0
    E0 --> D0["FeaDownSample Conv4x4 s2: (1, 80, H/2, W/2)"]
    D0 --> E1["Encoder 1 IGAB (2 blks, heads=2): (1, 80, H/2, W/2)"]
    E1 --> D1["FeaDownSample Conv4x4 s2: (1, 160, H/4, W/4)"]
    D1 --> BN["Bottleneck IGAB (2 blks, heads=4): (1, 160, H/4, W/4)"]
    BN --> U0["FeaUpSample ConvT2x2 s2: (1, 80, H/2, W/2)"]
    U0 --> F0["Skip Fusion Conv1x1: (1, 80, H/2, W/2)"]
    E1 --> F0
    F0 --> DEC0["Decoder 0 IGAB (2 blks, heads=2): (1, 80, H/2, W/2)"]
    DEC0 --> U1["FeaUpSample ConvT2x2 s2: (1, 40, H, W)"]
    U1 --> F1["Skip Fusion Conv1x1: (1, 40, H, W)"]
    E0 --> F1
    F1 --> DEC1["Decoder 1 IGAB (1 blk, heads=1): (1, 40, H, W)"]
    DEC1 --> MAP["Denoiser.mapping Conv3x3: (1, 3, H, W)"]
    MAP --> OUT["Residual Add (+ input_lu): (1, 3, H, W)"]
    MUL --> OUT
```

### Illumination-Guided Multi-Head Self-Attention (`IG_MSA`)
```mermaid
flowchart LR
    FIN["Feature x: (B, H*W, C)"] --> QKV["Linear Q, K, V: (B, heads, H*W, dim_head)"]
    IFE["Illu Feature: (B, H*W, C)"] --> MOD["Element-wise V = V * Illu_Proj"]
    QKV --> MOD
    QKV --> ATT["Transpose-Channel Attention softmax(K^T Q * rescale)"]
    ATT --> MAT["Attn * V -> Linear Proj + PosEmb DWConv3x3"]
    MOD --> MAT
```

---

## 3. SAME V2.1 D04 Multi-Frequency Pipeline (`same_v21.py`)

```mermaid
flowchart LR
    RGB["Input RGB uint8 (H, W, 3)"] --> LAB["skimage rgb2lab -> L in [0,1]"]
    LAB --> EST["estimate_structure(L) -> Structure S, Noise_sigma"]
    LAB --> CLAHE["Contrast Branch: adaptive_clahe (clip=6.0, alpha=1.0, min_w=0.3)"]
    EST --> CLAHE
    CLAHE --> CD["contrast_delta = Lc - L"]
    LAB --> DSRC["detail_source = 0.75*L + 0.25*Lc"]
    CLAHE --> DSRC
    DSRC --> MSD["Multi-Scale Gaussian Decomposition (sigmas=[0.7, 1.5, 3.0])"]
    MSD --> FINE["Fine (gain=12.0)"]
    MSD --> MED["Medium (gain=6.0)"]
    MSD --> COARSE["Coarse (gain=0.5)"]
    FINE --> GATE["Structure & Noise Gating * exposure_weight"]
    MED --> GATE
    COARSE --> GATE
    EST --> GATE
    CD --> FUSE["Parallel Fusion: total_delta = contrast_delta + detail_delta"]
    GATE --> FUSE
    FUSE --> SL["soft_luminance_limit(L, total_delta) -> L^0.95"]
    SL --> GSAFE["gamut_safe_lab2rgb -> uint8 RGB"]
```

---

## 4. V6 Analytical (`SAME_D` & `SAME_F`) vs Learnable Fusion CNN (`V6LearnableFusion` / `CapacityFusion`)

```mermaid
flowchart TD
    subgraph Analytical["V6 Analytical (v6_analytical.py)"]
        A1["Low Lab + V4 Lab"] --> A2["SAME_D: parallel(v4_hf detail + local_high tone) -> SAME D04"]
        A1 --> A3["SAME_F: confidence-weighted input-guided detail -> SAME D04"]
    end
    subgraph FusionCNN["V6 Learnable / Capacity Fusion (26,642 frozen params)"]
        F1["Low + V4 float32 (1, 3, H, W)"] --> F2["12-ch Handcrafted Feature Tensor (1, 12, H, W)"]
        F2 --> F3["Trunk: Conv3x3(12->32->32->32->16) + SiLU"]
        F3 --> F4["Head Conv1x1(16->2) -> gate sigmoid, tone tanh*bound*4y(1-y)"]
        F4 --> F5["residual = gate*reliability*proposal + tone; gamut-clamped + v4"]
    end
```

---

## 5. Metric Evaluator, Experimental Protocol & Software Architecture

```mermaid
flowchart LR
    subgraph Metric["Metric Evaluator (competition_metrics.py)"]
        M1["RGB uint8 HWC"] --> M2["skimage rgb2lab -> L/100"]
        M2 --> M3["MLI, CI(ddof=0), Entropy(256), AG(sqrt(dx^2+dy^2))"]
        M3 --> M4["Fixed 5x4 REFERENCE -> Z-Reference = mean((v-MU)/SIGMA)"]
        M1 --> M5["If GT present: PSNR(255), SSIM(255), MAE, MSE; else N/A"]
    end
    subgraph App["RetinexSAME Desktop Software (PySide6)"]
        UI["MainWindow (7 Workspaces)"] --> WRK["QThread Workers (Non-blocking)"]
        WRK --> ENG["V6InferenceEngine + EnhancementPipeline"]
        ENG --> MET["core/metrics.py"]
        UI --> CSV["Saved Kaggle Benchmark CSVs & Figures"]
    end
```

### Offline Deployment Flow
```mermaid
flowchart LR
    ZIP["RetinexSAME_V6_Release.zip"] --> VER["python verify_assets.py (15/15 SHA256)"]
    VER --> ENV["python check_environment.py (CPU / CUDA)"]
    ENV --> RUN["run_windows.bat / python -m app.main --demo"]
```
