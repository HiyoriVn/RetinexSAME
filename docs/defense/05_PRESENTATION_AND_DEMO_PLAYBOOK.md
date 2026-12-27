# 08E. Presentation Outline (18 Slides) & Defense Demo Playbook

---

## 1. Slide Deck Outline (18 Slides — Visual-First, Low Text)

| Slide | Title | Core Visual / Data Element |
|---:|---|---|
| 1 | **RetinexSAME — Low-Light Enhancement V6** | Title, team/author, GitHub `HiyoriVn/RetinexSAME`, 1 hero Before/After image |
| 2 | **Problem Statement & Research Goal** | Low-light degradation diagram (darkness, low contrast, noise) + dual objective (Z-Ref vs PSNR/SSIM) |
| 3 | **Dataset & Strict Split Protocol** | LOL-v2 Real visual bar: Train 620 / Val 69 / Test 100 + disclosure on previously observed test |
| 4 | **Upstream Backbone: Retinexformer V4** | Clean Mermaid/SVG diagram of ORF + 2-level IGT (`1,605,701` frozen params) + MIT attribution |
| 5 | **Metric Engine & Z-Reference Formula** | Formula card: `skimage rgb2lab`, MLI, CI (`ddof=0`), Entropy, AG (no `sqrt(2)`), fixed 5×4 `REFERENCE` |
| 6 | **Why V4 Alone Isn't Enough** | Side-by-side M01 V4 (`PSNR 16.63, Z 2.26`) showing smooth output & low AG (`0.0359`) |
| 7 | **SAME V2.1 D04 Architecture** | Parallel Contrast (CLAHE) + Multi-Scale Detail (`[12, 6, 0.5]`) + Soft Limiting diagram |
| 8 | **V6 Analytical Branch (`M03`, `M04`, `M05`)** | Diagram contrasting `SAME_F` (input-guided detail) vs `SAME_D` (parallel detail+tone → D04) |
| 9 | **V6 Learnable & Capacity Fusion (`M06`–`M10`)** | 12-ch feature → 26,642-param CNN diagram + `tone_bound` (`0.04` vs `0.08`) gamut-safe clamp |
| 10 | **Final Benchmark Summary (10 Methods, 1,000 Evals)** | Compact table from `FINAL_RESULTS.csv` highlighting M05 (`Z=3.921`), M04 (`Z=3.685`), M09 (`PSNR=18.06`) |
| 11 | **Pareto Frontier: Z-Reference vs PSNR** | Saved Kaggle figure `research/final_benchmark/figures/pareto_PSNR.png` |
| 12 | **Pareto Frontier: Z-Reference vs SSIM** | Saved Kaggle figure `research/final_benchmark/figures/pareto_SSIM.png` |
| 13 | **Statistical Evidence: M05 vs M02 Paired Bootstrap** | 100/100 wins, `ΔZ = +0.2519`, canonical 95% CI `[0.2403, 0.2644]`, honest trade-off (`ΔPSNR -0.50 dB`) |
| 14 | **Visual Trade-Off Inspection** | 3-way crop (`M05 SAME_D` vs `M04 SAME_F` vs `M09 E/250`) showing texture, noise, flat regions |
| 15 | **Reproducibility & Verification Audit** | Phase 02–05 scoreboard: 15/15 SHA256, `4.44e-16` CSV parity, 100/100 Level-1 & 10/10 Level-2 Kaggle repro |
| 16 | **RetinexSAME Desktop Software (7 Workspaces)** | Real screenshots: `01_v6_enhancement.png`, `06_v6_research_benchmark.png`, `07_v6_compare_batch.png` |
| 17 | **Live Demo Transition** | 3-Preset card (Competition M05 / Balanced M04 / Restoration M09) |
| 18 | **Limitations, Conclusions & Q&A** | Honest scientific disclosures (Z-Ref unconfirmed official, trade-off, CPU fallback) + Thank you |

---

## 2. Live Demo Script (3–5 Minutes)

1. **0:00–0:30 — Readiness Check:** Open Workspace 1 (`--demo`), point to bottom-left status (`V4_best_z.pth: Sẵn sàng`, `SAME D04: Chính thức`, `V6 M01–M10: Sẵn sàng`).
2. **0:30–1:45 — Three Presets Live:** Click **Competition (M05)** → **Balanced (M04)** → **Restoration (M09)** on `scene_01_low.png`; show live Z-Ref / PSNR / SSIM switching, slide Before/After, zoom 1:1, export PNG + JSON.
3. **1:45–3:00 — Compare Methods with V4 Reuse:** Switch to **Workspace 7**, select 3 Presets (or all 10), click **Chạy so sánh (Tái sử dụng V4)** — highlight that V4 runs once (`~2.36 s` CPU) and all methods populate table, Z/PSNR/SSIM bar chart, and 3 synced zoom canvases.
4. **3:00–3:45 — Math & Metric Transparency:** Show **Workspace 5** (exact `competition_metrics.py`, `N/A` when GT cleared) and **Workspace 4** (18 live Math Lab demos).
5. **3:45–4:30 — Saved Kaggle Benchmark:** Open **Workspace 6**, point out `[KAGGLE BENCHMARK ĐÃ LƯU]` badge, separate `test_100` vs `val_69`, `paired_bootstrap.csv` (100/100 wins), and `figures/pareto_PSNR.png`.

---

## 3. CPU Fallback & Saved-Benchmark Contingency Plans

- **CPU Fallback (Default on this machine):** Always demo on `samples/low/scene_01_low.png` (`240×320`) where V4 takes `~2.36 s` and M05 takes `~0.41 s` — total `< 3 s` per preset! Avoid running all 10 methods on a 4K photo live on CPU.
- **No-Live-Inference Fallback:** If hardware fails, open Workspace 6 (`Research Benchmark`) to present all 1,000 saved Kaggle evaluations and `figures/`, plus pre-rendered screenshots in `docs/screenshots/`.

---

## 4. Recommended Sample Images for Explaining Trade-Offs

- **Offline fast demo (CPU):** `samples/low/scene_01_low.png` + `samples/gt/scene_01_gt.png` (`240×320`: M05 `Z=3.72, PSNR=14.08` vs M09 `Z=1.90, PSNR=18.46`).
- **Real LOL-v2 visual selection (from `visual_selection.json`):** `00693`, `00699`, `00715`, `00752`, `00788` (saved comparison grids in `research/final_benchmark/figures/comparison_*.png` locally).

---

## 5. Pre-Defense Checklist (5 Minutes Before Presentation)

- [ ] Run `.\.venv\Scripts\python.exe verify_assets.py` → confirm `15/15 OK`.
- [ ] Run `.\.venv\Scripts\python.exe check_environment.py` → confirm `STATUS: READY`.
- [ ] Launch `$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m app.main --demo` once to warm up PyTorch & Qt.
- [ ] Keep `RetinexSAME_V6_Release.zip` and `RetinexSAME_V6_Research_Evidence.zip` on USB backup.
- [ ] Rehearse the 10 core defense questions from `docs/defense/04_DEFENSE_QA_80PLUS.md`.
