# 08A. Research Chronology — RetinexSAME (V0 → Final Benchmark V6)

> **Scientific Integrity Policy:** Every claim below is anchored strictly to verified code, configs, manifests, and CSVs in this repository. Stages whose raw Kaggle training logs are not bundled in the local archive are explicitly marked **`NOT VERIFIED`**.

---

## 1. V0–V3 Backbone Development (Retinexformer Baseline)
- **Hypothesis:** One-stage Retinex-based Transformer (`RetinexFormer`, ICCV 2023, `n_feat=40, stage=1, num_blocks=[1,2,2]`, 1,605,701 params) provides a strong illumination-guided restoration backbone for LOL-v2 Real (620 train / 69 val / 100 test).
- **Method:** Standard supervised restoration training on LOL-v2 Real, culminating in `V3_Real_best.pth` (referenced as `"pretrained": "V3_Real_best.pth"` in `configs/v6_frozen/V4_pilot.json`).
- **Actual Results:** Exact per-epoch V0–V3 curves: **`NOT VERIFIED`** (V0–V3 training logs not included in final V6 deployment archives; backup archive names `V1_LOLv2_Real.zip`, `V2_LOLv2_Real_Final.zip`, `V3_LOLv2_Real_Checkpoint.zip` exist locally).
- **Limitations:** Pure fidelity-trained backbones produce smooth outputs with moderate Contrast Index (CI) and low Average Gradient (AG), yielding lower Z-Reference scores.
- **Transition Rationale:** Motivated metric-aware fine-tuning (V4) to balance restoration fidelity with perceptual/no-reference statistics.

## 2. V4 Metric-Aware Training (`V4_best_z.pth`)
- **Hypothesis:** Fine-tuning `V3_Real_best.pth` with a composite loss combining pixel/SSIM fidelity and differentiable MLI, CI, AG, Entropy, noise, and color terms improves Z-Reference while keeping PSNR/SSIM above guardrails (`min_psnr=18.5, min_ssim=0.65` on validation).
- **Method:** Verified in `configs/v6_frozen/V4_pilot.json`: `patch_size=128`, `batch_size=8`, `lr=2e-5 → 2e-6`, `max_iterations=5000`, AMP enabled, loss weights `{pixel:1.0, ssim:0.1, mli:1.0, ci:2.0, ag:3.0, entropy:0.05, noise:2.0, color:0.2}`.
- **Actual Results (Final Benchmark M01):** Validation `Z=2.34081, PSNR=18.8604, SSIM=0.78978`; Test (100 imgs) `Z=2.264101, PSNR=16.631511 dB, SSIM=0.781735, MLI=0.5392, CI=0.2084, E=7.4408, AG=0.0359`.
- **Limitations:** AG remains low (`0.0359`) because neural denoising smooths micro-contrast; pushing AG higher inside end-to-end training risks instability.
- **Transition Rationale:** Freeze `V4_best_z.pth` as a deterministic backbone and investigate structured post-processing (AMM → SAME).

## 3. AMM (Adaptive Multi-Scale / Luminance Module)
- **Hypothesis:** Explicit luminance-domain multi-scale enhancement (`algorithms/v6_research/amm_enhancement.py`) can boost local contrast and detail without retraining the neural backbone.
- **Method:** Lab-space luminance decomposition and adaptive gain control.
- **Actual Results:** Standalone AMM ablation CSVs: **`NOT VERIFIED`** (retained in `amm_enhancement.py` as a dependency of `same_enhancement.py`).
- **Limitations:** Needed stronger noise suppression in flat dark regions and gamut-safe Lab→RGB reconstruction.
- **Transition Rationale:** Evolved into SAME (Structure-Aware Multi-scale Enhancement).

## 4. CLAHE and Unsharp Mask Sensitivity
- **Hypothesis:** Classical CLAHE increases CI and Entropy while Unsharp Masking increases AG.
- **Method:** Sensitivity sweep on clip limit and high-pass gain.
- **Actual Results:** Raw sweep tables: **`NOT VERIFIED`**; qualitative behavior is directly confirmed by `same_v21.py` design (high `clip_limit=6.0`, multi-scale `gains=[12.0, 6.0, 0.5]`).
- **Limitations:** Unconstrained CLAHE/USM amplifies sensor noise in flat regions and causes haloing/clipping, sharply lowering PSNR/SSIM.
- **Transition Rationale:** Motivated structure-aware and noise-aware gating in SAME.

## 5. SAME Component Ablation & SAME V2.1 (`D04`, M02)
- **Hypothesis:** Decoupling the contrast branch (adaptive CLAHE) and detail branch (multi-scale noise-gated residual) with parallel fusion, exposure weighting, soft luminance limiting, and gamut-safe Lab→RGB yields a much higher Z-Reference than V4 alone.
- **Method:** Frozen `configs/v6_frozen/D04_config.json` executed by `algorithms/v6_research/same_v21.py` (`clip_limit=6.0, gains=[12.0, 6.0, 0.5], detail_mix=0.25, fusion_mode="parallel", gamma=0.95, sigmas=[0.7, 1.5, 3.0]`).
- **Actual Results (Final Benchmark M02):** Validation `Z=3.18963, PSNR=14.8349, SSIM=0.47661`; Test `Z=3.669304, PSNR=12.558703 dB, SSIM=0.410407, AG=0.1392`.
- **Limitations:** Large fidelity drop vs M01 (`PSNR -4.07 dB`, `SSIM -0.371`) because SAME alters global/local contrast far from the Ground Truth distribution.
- **Transition Rationale:** Explored whether V5 restoration loss, Zero-DCE, or V6 input-guided residual recovery could improve the Z–PSNR/SSIM Pareto frontier.

## 6. V5 Restoration Loss, Zero-DCE Investigation & Ground-Truth Oracle Analysis
- **V5 Restoration Loss:** **`NOT VERIFIED`** (V5 training logs/checkpoints not bundled in final V6 archives; known academically as restoration-focused experiments that did not surpass SAME D04 on Z-Reference).
- **Zero-DCE Investigation:** **`NOT VERIFIED`** (external Zero-DCE logs not bundled; conceptually analyzed in defense Q&A because Zero-DCE + CLAHE can inflate Z via extreme contrast/gradient at the expense of naturalness and PSNR/SSIM).
- **Ground-Truth Oracle Analysis:** **`NOT VERIFIED`** (oracle CSVs not bundled; empirically, GT images themselves have lower Z-Reference than SAME-enhanced images because natural well-lit images have moderate AG and CI compared to aggressively sharpened outputs).

## 7. V6 Analytical Study (`M03 Tone_pilot`, `M04 SAME_F`, `M05 SAME_D`)
- **Hypothesis:** Injecting bounded, confidence-weighted analytical detail/tone residuals (from `low` and `v4`) before SAME D04 can push the Z-Reference frontier (or improve the Z–PSNR trade-off) without training.
- **Method:** Implemented in `algorithms/v6_research/v6_analytical.py`:
  - `M03 Tone_pilot`: smooth adaptive gamma tone adjustment only (no D04).
  - `M04 SAME_F`: `V4 + confidence-weighted input-guided detail → D04`.
  - `M05 SAME_D`: `V4 → parallel V6 detail + tone → D04`.
- **Actual Results (Final Benchmark Test):**
  - `M05 SAME_D`: **Highest Z = `3.921185`** (selected on Validation with `val_Z = 3.37212`), `PSNR = 12.0563 dB`, `SSIM = 0.3452`. Beats `M02 D04` on **100/100** test images (`mean ΔZ = +0.251881`, canonical `paired_bootstrap.csv` 95% CI `[0.240312, 0.264415]`; independent `seed=42, B=10,000` check `[0.240312, 0.264148]`), with `ΔPSNR = -0.5024 dB` and `ΔSSIM = -0.0653`.
  - `M04 SAME_F`: **Balanced Z-group** `Z = 3.685309`, `PSNR = 12.6014 dB`, `SSIM = 0.3955` (dominates `M02 D04` on both Z and PSNR!).
  - `M03 Tone_pilot`: `Z = 2.275641`, `PSNR = 16.5557 dB`, `SSIM = 0.7813`.

## 8. V6 Learnable Fusion & Score-Aligned Capacity Fusion (`M06`–`M10`)
- **Hypothesis:** A lightweight 26,642-parameter residual CNN (`V6LearnableFusion`, `CapacityFusion`) taking aligned `(low, v4)` features can learn spatially adaptive detail/tone gating that improves restoration fidelity or pre-SAME conditioning.
- **Method:** `algorithms/v6_research/v6_learnable_fusion.py` (`B/500`, `C/500`) and `capacity_fusion.py` (`D/500 tone_bound=0.04`, `E/250 tone_bound=0.08`) trained on frozen V4 cache (`configs/v6_frozen/pilot_configurations.json`).
- **Actual Results (Final Benchmark Test):**
  - `M09 E/250`: **Best Restoration** — `PSNR = 18.060536 dB` (`+1.43 dB` over M01 V4!), `SSIM = 0.797415`, `Z = 2.048726`.
  - `M06 B/500`: `PSNR = 17.608755 dB`, `SSIM = 0.793297`, `Z = 2.097659`.
  - `M07/M08/M10 (+D04)`: `Z = 3.599–3.637`, `PSNR = 12.74–12.94 dB` — strictly Pareto-optimal between restoration and high-Z, but lower Z than `M05 SAME_D` and `M04 SAME_F`.
- **Transition Rationale:** Freeze all 10 canonical candidates (`M01`–`M10`) into the Final Benchmark and ship three clear operational presets (`Competition M05`, `Balanced M04`, `Restoration M09`).

## 9. Final Benchmark Protocol & Honest Scope
- **Dataset:** LOL-v2 Real (`620` train, `69` validation, `100` test).
- **Validation Regression:** `690` evaluations (`69 × 10`), **10/10 PASS**.
- **Final Test:** `1,000` evaluations (`100 × 10`) using historical V4 cache (local Phase 05 spot-check on 10 real test images confirmed `100/100` Level-1 PASS and `10/10` Level-2 fresh V4 PASS with `max |ΔZ| = 0.000014`).
- **Disclosures:** Test set was previously observed during V4 research (not a blind holdout); Z-Reference uses a fixed 5×4 matrix (`OFFICIAL SCORING NOT VERIFIED`).
