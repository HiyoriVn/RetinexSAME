"""Phase 12 — Generate all publication-grade diagrams (SVG+PNG), 00690 real visual cases,
all 7 workspace screenshots, consolidated CSV tables, and REPORT_EVIDENCE_MANIFEST.json.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.image_io import load_image_rgb_float
from core.metrics import evaluate_image
from core.v6_engine import CANONICAL_METHODS, V6InferenceEngine

REPORT_DIR = REPO_ROOT / "docs" / "report_assets"
DIAG_DIR = REPORT_DIR / "diagrams"
SHOT_DIR = REPORT_DIR / "screenshots"
TABLE_DIR = REPORT_DIR / "tables"
LOCAL_VIS_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME_Releases\report_visual_cases_local")

for d in (DIAG_DIR, SHOT_DIR, TABLE_DIR, LOCAL_VIS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _draw_box(ax, x, y, w, h, text, fc="#1e293b", ec="#38bdf8", tc="#f8fafc", fontsize=8.5, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=1.4,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        color=tc, ha="center", va="center",
        fontsize=fontsize, fontweight="bold" if bold else "normal",
    )


def _arrow(ax, x1, y1, x2, y2, color="#94a3b8", label=None):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=1.4, shrinkA=2, shrinkB=2),
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.025, label, color="#cbd5e1", ha="center", va="bottom", fontsize=7.5)


def _save_diagram(fig, stem: str):
    fig.savefig(DIAG_DIR / f"{stem}.svg", format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(DIAG_DIR / f"{stem}.png", format="png", dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_11_diagrams() -> None:
    specs = [
        (
            "01_system_overview",
            "RetinexSAME V6 — End-to-End System Flow",
            [
                (0.02, 0.40, 0.14, 0.22, "Low RGB uint8\n(H, W, 3)", "#0f172a", "#38bdf8"),
                (0.20, 0.40, 0.18, 0.22, "Retinexformer V4\nFrozen (1,605,701)\nReflect Pad 4k", "#1e3a5f", "#60a5fa"),
                (0.44, 0.72, 0.22, 0.20, "M01: V4\nM02: V4 -> SAME D04", "#1e293b", "#a78bfa"),
                (0.44, 0.41, 0.22, 0.22, "V6 Analytical\nM03 Tone | M04 SAME_F\nM05 SAME_D (Comp.)", "#14332a", "#22c55e"),
                (0.44, 0.10, 0.22, 0.22, "V6 Fusion CNN (26,642)\nM06 B | M07 C+D04\nM08 D+D04 | M09 E | M10 E+D04", "#3b1d36", "#f472b6"),
                (0.73, 0.40, 0.24, 0.24, "competition_metrics.py\nMLI, CI, Entropy, AG\nFixed 5x4 Z-Ref\nOptional GT: PSNR/SSIM", "#2b2112", "#f59e0b"),
            ],
            [(0.16, 0.51, 0.20, 0.51), (0.38, 0.55, 0.44, 0.82), (0.38, 0.51, 0.44, 0.52), (0.38, 0.47, 0.44, 0.21), (0.66, 0.82, 0.73, 0.56), (0.66, 0.52, 0.73, 0.52), (0.66, 0.21, 0.73, 0.48)],
        ),
        (
            "02_retinexformer_v4_arch",
            "Retinexformer V4 Architecture (n_feat=40, stage=1, num_blocks=[1,2,2], 1,605,701 params)",
            [
                (0.03, 0.40, 0.14, 0.20, "Input x\n(1, 3, H, W)", "#0f172a", "#38bdf8"),
                (0.22, 0.65, 0.22, 0.22, "Illumination_Estimator\nillu_fea (1,40,H,W)\nillu_map (1,3,H,W)", "#1e3a5f", "#60a5fa"),
                (0.24, 0.25, 0.18, 0.20, "Light-Up\nx_lu = x * map + x\n(1, 3, H, W)", "#14332a", "#22c55e"),
                (0.50, 0.35, 0.24, 0.32, "Denoiser U-Net (IGT)\n2-Level Enc/Dec + Bottleneck\nIG_MSA + FeedForward", "#3b1d36", "#f472b6"),
                (0.80, 0.40, 0.17, 0.20, "Residual Add\nOut = x_lu + D(x_lu)\nClamp [0,1] -> u8", "#2b2112", "#f59e0b"),
            ],
            [(0.17, 0.55, 0.22, 0.76), (0.17, 0.45, 0.24, 0.35), (0.33, 0.65, 0.33, 0.45), (0.44, 0.76, 0.50, 0.58), (0.42, 0.35, 0.50, 0.46), (0.74, 0.51, 0.80, 0.50)],
        ),
        (
            "03_illumination_estimator",
            "Illumination Estimator (models/retinexformer_arch.py)",
            [
                (0.03, 0.40, 0.15, 0.22, "Input x (1,3,H,W)\nmean_c (1,1,H,W)\nCat -> (1,4,H,W)", "#0f172a", "#38bdf8"),
                (0.23, 0.40, 0.16, 0.22, "conv1\nConv2d(4->40, 1x1)", "#1e3a5f", "#60a5fa"),
                (0.44, 0.40, 0.19, 0.22, "depth_conv\nDWConv2d(40->40, 5x5)\n-> illu_fea (1,40,H,W)", "#14332a", "#22c55e"),
                (0.69, 0.40, 0.25, 0.22, "conv2\nConv2d(40->3, 1x1)\n-> illu_map (1,3,H,W)", "#2b2112", "#f59e0b"),
            ],
            [(0.18, 0.51, 0.23, 0.51), (0.39, 0.51, 0.44, 0.51), (0.63, 0.51, 0.69, 0.51)],
        ),
        (
            "04_ig_msa_attention",
            "Illumination-Guided Multi-Head Self-Attention (IG_MSA)",
            [
                (0.03, 0.55, 0.18, 0.22, "Feature X\n(B, H*W, C)", "#0f172a", "#38bdf8"),
                (0.03, 0.20, 0.18, 0.22, "Illu Feature F_lu\n(B, H*W, C)", "#1e3a5f", "#60a5fa"),
                (0.27, 0.55, 0.19, 0.22, "Linear Q, K, V\nL2-norm Q, K", "#1e293b", "#a78bfa"),
                (0.27, 0.20, 0.19, 0.22, "V_mod = V * Proj(F_lu)\nIllumination Guidance", "#14332a", "#22c55e"),
                (0.52, 0.38, 0.22, 0.26, "Channel Attention\nsoftmax(tau * K^T Q)\nO(HW * C^2 / h)", "#3b1d36", "#f472b6"),
                (0.79, 0.38, 0.18, 0.26, "Attn * V_mod\n+ PosEmb DWConv3x3\n-> Output", "#2b2112", "#f59e0b"),
            ],
            [(0.21, 0.66, 0.27, 0.66), (0.21, 0.31, 0.27, 0.31), (0.36, 0.55, 0.36, 0.42), (0.46, 0.66, 0.52, 0.54), (0.46, 0.31, 0.52, 0.46), (0.74, 0.51, 0.79, 0.51)],
        ),
        (
            "05_encoder_decoder_shapes",
            "Denoiser Encoder-Decoder & Verified Runtime Tensor Shapes (400x600 Example)",
            [
                (0.03, 0.68, 0.18, 0.20, "Embedding + Enc0\nIGAB(1, h=1)\n(1, 40, 400, 600)", "#1e3a5f", "#60a5fa"),
                (0.24, 0.40, 0.19, 0.20, "Down0 + Enc1\nIGAB(2, h=2)\n(1, 80, 200, 300)", "#1e293b", "#38bdf8"),
                (0.43, 0.12, 0.20, 0.20, "Down1 + Bottleneck\nIGAB(2, h=4)\n(1, 160, 100, 150)", "#3b1d36", "#f472b6"),
                (0.62, 0.40, 0.19, 0.20, "Up0 + Skip + Dec0\nIGAB(2, h=2)\n(1, 80, 200, 300)", "#14332a", "#22c55e"),
                (0.79, 0.68, 0.19, 0.20, "Up1 + Skip + Dec1\nMapping Conv3x3\n(1, 3, 400, 600)", "#2b2112", "#f59e0b"),
            ],
            [(0.12, 0.68, 0.24, 0.50), (0.33, 0.40, 0.43, 0.22), (0.63, 0.22, 0.71, 0.40), (0.71, 0.60, 0.85, 0.68), (0.21, 0.78, 0.79, 0.78), (0.43, 0.50, 0.62, 0.50)],
        ),
        (
            "06_same_d04_pipeline",
            "SAME V2.1 D04 Frozen Pipeline (same_v21.py + D04_config.json)",
            [
                (0.02, 0.40, 0.14, 0.22, "RGB uint8\n-> rgb2lab\nL in [0,1]", "#0f172a", "#38bdf8"),
                (0.20, 0.72, 0.20, 0.20, "estimate_structure(L)\nStructure S\nNoise_sigma", "#1e3a5f", "#60a5fa"),
                (0.20, 0.40, 0.20, 0.22, "Contrast Branch\nadaptive_clahe\nclip=6.0, min_w=0.3", "#1e293b", "#a78bfa"),
                (0.20, 0.08, 0.20, 0.22, "Detail Branch\nsigmas=[0.7,1.5,3.0]\ngains=[12,6,0.5], mix=0.25", "#14332a", "#22c55e"),
                (0.47, 0.40, 0.22, 0.24, "Parallel Fusion\ntotal = dC + dD*exp_w\nsoft_luminance_limit", "#3b1d36", "#f472b6"),
                (0.75, 0.40, 0.22, 0.24, "Gamma (0.95)\ngamut_safe_lab2rgb\n-> RGB uint8", "#2b2112", "#f59e0b"),
            ],
            [(0.16, 0.56, 0.20, 0.82), (0.16, 0.51, 0.20, 0.51), (0.16, 0.46, 0.20, 0.19), (0.40, 0.82, 0.47, 0.56), (0.40, 0.51, 0.47, 0.52), (0.40, 0.19, 0.47, 0.48), (0.69, 0.52, 0.75, 0.52)],
        ),
        (
            "07_same_d_and_same_f",
            "V6 Analytical Candidates: M05 SAME_D vs M04 SAME_F (v6_analytical.py)",
            [
                (0.03, 0.42, 0.15, 0.22, "Low Lab\n+ V4 Lab", "#0f172a", "#38bdf8"),
                (0.24, 0.62, 0.34, 0.26, "M05 SAME_D (Competition)\nParallel: v4_hf detail (sigma=1.3, cap=0.018)\n+ local_high tone (anchor=0.55, lc=0.1)", "#14332a", "#22c55e"),
                (0.24, 0.16, 0.34, 0.26, "M04 SAME_F (Balanced)\nConfidence-weighted input_guided detail\nnoise=0.012, mask(blur(g,1.3)) blend", "#1e3a5f", "#60a5fa"),
                (0.66, 0.62, 0.30, 0.26, "Frozen SAME V2.1 D04\nTest Z=3.9212 | PSNR=12.06\n100/100 wins vs D04", "#2b2112", "#f59e0b"),
                (0.66, 0.16, 0.30, 0.26, "Frozen SAME V2.1 D04\nTest Z=3.6853 | PSNR=12.60\nPareto-dominates D04 on (Z,PSNR)", "#3b1d36", "#f472b6"),
            ],
            [(0.18, 0.56, 0.24, 0.75), (0.18, 0.48, 0.24, 0.29), (0.58, 0.75, 0.66, 0.75), (0.58, 0.29, 0.66, 0.29)],
        ),
        (
            "08_v6_learnable_fusion_cnn",
            "V6 Learnable & Capacity Fusion CNN (26,642 Frozen Parameters)",
            [
                (0.02, 0.38, 0.18, 0.26, "Aligned Low & V4\nfloat32 (1,3,H,W)\n-> 12-ch Features\n(low,v4,y,base,hf,prop,rel)", "#0f172a", "#38bdf8"),
                (0.25, 0.38, 0.22, 0.26, "CNN Trunk (SiLU)\nConv3x3: 12->32->32\n->32->16\nHead Conv1x1: 16->2", "#1e3a5f", "#60a5fa"),
                (0.52, 0.62, 0.20, 0.24, "Gate Branch\ng = sigmoid(z0)\nres_d = g*rel*proposal", "#14332a", "#22c55e"),
                (0.52, 0.14, 0.20, 0.24, "Tone Branch\nt = B*tanh(z1)*4y(1-y)\nB=0.04 (B/C/D), 0.08 (E)", "#3b1d36", "#f472b6"),
                (0.77, 0.38, 0.21, 0.26, "Gamut-Safe Clamp\n[-min(v4), 1-max(v4)]\n+ v4 -> Quantize u8", "#2b2112", "#f59e0b"),
            ],
            [(0.20, 0.51, 0.25, 0.51), (0.47, 0.56, 0.52, 0.74), (0.47, 0.46, 0.52, 0.26), (0.72, 0.74, 0.77, 0.56), (0.72, 0.26, 0.77, 0.46)],
        ),
        (
            "09_training_eval_protocol",
            "LOL-v2 Real Split, Validation Selection & Final Benchmark Protocol",
            [
                (0.03, 0.40, 0.20, 0.24, "Train Split\n620 paired images\nV4 & Fusion Pilots\n(Frozen before test)", "#1e3a5f", "#60a5fa"),
                (0.28, 0.40, 0.21, 0.24, "Validation Split\n69 images (690 evals)\n10/10 PASS\nSelect M05 (val_Z=3.372)", "#14332a", "#22c55e"),
                (0.54, 0.40, 0.21, 0.24, "Final Test Split\n100 images (1,000 evals)\nZero tuning on test\n(Observed in prior V4)", "#3b1d36", "#f472b6"),
                (0.79, 0.40, 0.19, 0.24, "Local Verification\n100-img Level 1 & 2\nBootstrap CI + Pareto\nAudit Manifest", "#2b2112", "#f59e0b"),
            ],
            [(0.23, 0.52, 0.28, 0.52), (0.49, 0.52, 0.54, 0.52), (0.75, 0.52, 0.79, 0.52)],
        ),
        (
            "10_z_reference_pipeline",
            "Exact Metric Engine & Fixed-Reference Z-Reference (competition_metrics.py)",
            [
                (0.03, 0.40, 0.16, 0.22, "RGB uint8 HWC\nrgb = img / 255.0\nskim.rgb2lab", "#0f172a", "#38bdf8"),
                (0.24, 0.65, 0.22, 0.24, "L = clip(L*/100, 0, 1)\nMLI = mean(L)\nCI = std(L, ddof=0)", "#1e3a5f", "#60a5fa"),
                (0.24, 0.15, 0.22, 0.24, "E = H(256-bin rint(L*255))\nAG = mean(sqrt(dx^2+dy^2))\n(No sqrt(2) divisor)", "#14332a", "#22c55e"),
                (0.52, 0.40, 0.21, 0.26, "Fixed 5x4 REFERENCE\nMU, SIGMA (ddof=0)\nNever recomputed", "#3b1d36", "#f472b6"),
                (0.78, 0.40, 0.20, 0.26, "Z-Reference\nmean((v - MU)/SIGMA)\n+ Optional GT:\nPSNR/SSIM/MAE/MSE", "#2b2112", "#f59e0b"),
            ],
            [(0.19, 0.55, 0.24, 0.77), (0.19, 0.46, 0.24, 0.27), (0.46, 0.77, 0.52, 0.56), (0.46, 0.27, 0.52, 0.48), (0.73, 0.53, 0.78, 0.53)],
        ),
        (
            "11_software_7_workspaces",
            "RetinexSAME Desktop Software Architecture (PySide6 — 7 Workspaces)",
            [
                (0.03, 0.65, 0.28, 0.24, "MainWindow (PySide6)\nWS1 Enhancement (3 Presets+M01-10)\nWS2 Analysis | WS3 Architecture", "#1e3a5f", "#60a5fa"),
                (0.03, 0.15, 0.28, 0.24, "WS4 Math Lab (18 Demos)\nWS5 Evaluation (N/A w/o GT)\nWS6 Benchmark | WS7 Compare+Batch", "#14332a", "#22c55e"),
                (0.38, 0.40, 0.23, 0.26, "Async QThread Workers\nPipelineWorker\nV6Method / V6Compare\nV6BatchWorker", "#3b1d36", "#f472b6"),
                (0.68, 0.62, 0.29, 0.24, "Core Frozen Engines\nV6InferenceEngine (V4 Reuse)\nEnhancementPipeline + Metrics", "#2b2112", "#f59e0b"),
                (0.68, 0.16, 0.29, 0.24, "Offline Research Assets\n5 Frozen Checkpoints (SHA256)\nSaved Kaggle CSVs & Figures", "#1e293b", "#a78bfa"),
            ],
            [(0.31, 0.77, 0.38, 0.56), (0.31, 0.27, 0.38, 0.48), (0.61, 0.56, 0.68, 0.74), (0.61, 0.48, 0.68, 0.28)],
        ),
    ]

    for stem, title, boxes, arrows in specs:
        fig, ax = plt.subplots(figsize=(11.5, 4.4))
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
        for x, y, w, h, txt, fc, ec in boxes:
            _draw_box(ax, x, y, w, h, txt, fc=fc, ec=ec)
        for x1, y1, x2, y2 in arrows:
            _arrow(ax, x1, y1, x2, y2)
        _save_diagram(fig, stem)
    print("Generated 11 SVG + 11 PNG technical diagrams.")


def _read_zip_u8(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    with zf.open(member, "r") as f:
        return np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB"), dtype=np.uint8)


def _save_u8(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def _save_heatmap(arr2d: np.ndarray, path: Path, title: str, cmap: str = "inferno") -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    im = ax.imshow(arr2d, cmap=cmap)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_real_visual_cases() -> None:
    lolv2_zip = Path(r"C:\Users\Admin\Downloads\LOL-v2.zip")
    v4_zip = Path(r"C:\Users\Admin\Downloads\RetinexSAME\Training Backup Soucre\V4_Test_Inference_Cache.zip")
    if not (lolv2_zip.exists() and v4_zip.exists()):
        print("Skipping local LOL-v2 visual cases (ZIPs not found).")
        return

    # Find worst-PSNR M05 case from test_metrics_per_image.csv as a real failure/trade-off example
    fb = REPO_ROOT / "research" / "final_benchmark"
    m05_rows = [r for r in csv.DictReader((fb / "test_metrics_per_image.csv").open("r", encoding="utf-8-sig")) if r["id"] == "M05"]
    worst_psnr_id = min(m05_rows, key=lambda r: float(r["PSNR"]))["image"]
    best_z_id = max(m05_rows, key=lambda r: float(r["Z"]))["image"]
    case_ids = []
    for cid in ["00690", "00693", "00715", best_z_id, worst_psnr_id]:
        if cid not in case_ids:
            case_ids.append(cid)

    engine = V6InferenceEngine(project_root=REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "algorithms" / "v6_research"))
    from same_v21 import same_v21

    summary_cases = []
    with zipfile.ZipFile(lolv2_zip, "r") as z_lol, zipfile.ZipFile(v4_zip, "r") as z_v4:
        lol_map = {Path(n).name: n for n in z_lol.namelist() if "Real_captured/Test/" in n and not n.endswith("/")}
        v4_map = {Path(n).stem: n for n in z_v4.namelist() if n.endswith(".png")}

        for cid in case_ids:
            digits = "".join(c for c in cid if c.isdigit())
            low_u8 = _read_zip_u8(z_lol, lol_map[f"low{digits}.png"])
            gt_u8 = _read_zip_u8(z_lol, lol_map[f"normal{digits}.png"])
            v4_u8 = _read_zip_u8(z_v4, v4_map[digits])

            cdir = LOCAL_VIS_DIR / cid
            cdir.mkdir(parents=True, exist_ok=True)
            _save_u8(low_u8, cdir / f"{cid}_Low.png")
            _save_u8(gt_u8, cdir / f"{cid}_GT.png")

            rows = []
            outs = {}
            for spec in CANONICAL_METHODS:
                res = engine.run_method(spec.id, low_u8, v4_u8=v4_u8, gt_rgb=gt_u8, device_preference="cpu")
                outs[spec.id] = res.output_u8
                _save_u8(res.output_u8, cdir / f"{cid}_{spec.id}_{spec.short_name.replace('/', '_')}.png")
                m = res.metrics
                rows.append({
                    "image": cid, "id": spec.id, "method": spec.short_name,
                    "MLI": m.mli, "CI": m.ci, "Entropy": m.entropy, "AG": m.ag,
                    "Z_Reference": m.z_reference, "PSNR": m.psnr, "SSIM": m.ssim, "MAE": m.mae, "MSE": m.mse,
                })

            # Save metric CSV both locally and in docs/report_assets/tables/
            with (cdir / f"{cid}_metrics.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            if cid == "00690":
                with (TABLE_DIR / "case_00690_metrics.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

            # Contact sheet (Low, GT, M01, M02, M04, M05, M09)
            fig, axes = plt.subplots(2, 4, figsize=(15, 7))
            fig.patch.set_facecolor("#0f172a")
            panels = [("Low Input", low_u8), ("Ground Truth", gt_u8), ("M01 V4", outs["M01"]), ("M02 D04", outs["M02"]),
                      ("M04 SAME_F", outs["M04"]), ("M05 SAME_D", outs["M05"]), ("M06 B/500", outs["M06"]), ("M09 E/250", outs["M09"])]
            for ax, (lbl, im) in zip(axes.ravel(), panels):
                ax.imshow(im)
                ax.set_title(lbl, color="#f8fafc", fontsize=10)
                ax.axis("off")
            fig.suptitle(f"LOL-v2 Real Test ID {cid} — Method Comparison", color="#f8fafc", fontsize=12)
            fig.savefig(cdir / f"{cid}_contact_sheet.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)

            # Extra deep diagnostic maps & crops for 00690
            if cid == "00690":
                h, w = low_u8.shape[:2]
                # Structure crop (center-high-grad) & flat crop (low-grad patch)
                l_v4 = cv2.cvtColor(v4_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                gx = cv2.Sobel(l_v4, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(l_v4, cv2.CV_32F, 0, 1, ksize=3)
                gmag = np.sqrt(gx * gx + gy * gy)
                _save_heatmap(gmag, cdir / "00690_gradient_map.png", "00690 Gradient Magnitude (V4)")

                # Find 96x96 patch with highest mean grad (structure) and lowest mean grad (flat)
                ps = 96
                best_g, best_xy = -1.0, (0, 0)
                min_g, flat_xy = 1e9, (0, 0)
                for yy in range(0, h - ps, 32):
                    for xx in range(0, w - ps, 32):
                        val = float(gmag[yy:yy + ps, xx:xx + ps].mean())
                        if val > best_g:
                            best_g, best_xy = val, (xx, yy)
                        if val < min_g:
                            min_g, flat_xy = val, (xx, yy)

                for tag, (cx, cy) in [("structure_crop", best_xy), ("flat_crop", flat_xy)]:
                    fig, axes = plt.subplots(1, 5, figsize=(14, 3.0))
                    fig.patch.set_facecolor("#0f172a")
                    for ax, (lbl, im) in zip(axes, [("GT", gt_u8), ("M01 V4", outs["M01"]), ("M04 SAME_F", outs["M04"]), ("M05 SAME_D", outs["M05"]), ("M09 E/250", outs["M09"])]):
                        ax.imshow(im[cy:cy + ps, cx:cx + ps])
                        ax.set_title(lbl, color="#f8fafc", fontsize=9)
                        ax.axis("off")
                    fig.suptitle(f"00690 {tag} (x={cx}, y={cy}, {ps}x{ps})", color="#f8fafc", fontsize=11)
                    fig.savefig(cdir / f"00690_{tag}.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
                    plt.close(fig)

                # SAME V2.1 real maps (structure confidence + frequency bands)
                _, smaps = same_v21(v4_u8, **engine.d04_config, return_maps=True)
                if "Structure" in smaps:
                    _save_heatmap(smaps["Structure"], cdir / "00690_structure_confidence_map.png", "00690 SAME Structure Confidence S", cmap="viridis")
                # Frequency bands (fine/medium/coarse Gaussian residuals on L)
                L_in = smaps["L_input"]
                b0 = cv2.GaussianBlur(L_in.astype(np.float32), (0, 0), sigmaX=0.7)
                b1 = cv2.GaussianBlur(L_in.astype(np.float32), (0, 0), sigmaX=1.5)
                b2 = cv2.GaussianBlur(L_in.astype(np.float32), (0, 0), sigmaX=3.0)
                fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
                for ax, (t, arr) in zip(axes, [("Fine (L - G0.7)", L_in - b0), ("Medium (G0.7 - G1.5)", b0 - b1), ("Coarse (G1.5 - G3.0)", b1 - b2)]):
                    im = ax.imshow(arr, cmap="coolwarm", vmin=-0.1, vmax=0.1)
                    ax.set_title(t, fontsize=9)
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.savefig(cdir / "00690_frequency_bands.png", dpi=180, bbox_inches="tight")
                plt.close(fig)

                # CapacityFusion E/250 real reliability, detail_proposal, tone, correction maps
                m09_spec = [m for m in CANONICAL_METHODS if m.id == "M09"][0]
                fmod = engine._load_fusion(m09_spec, torch.device("cpu"))
                with torch.inference_mode():
                    lt = torch.from_numpy(low_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                    vt = torch.from_numpy(v4_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
                    _, fmaps = fmod(lt, vt, return_maps=True)
                _save_heatmap(fmaps["reliability"].squeeze().numpy(), cdir / "00690_noise_reliability_map.png", "00690 Fusion Reliability / Noise Gate", cmap="viridis")
                fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
                for ax, (t, key) in zip(axes, [("Detail Proposal", "detail_proposal"), ("Tone Correction (E/250)", "tone"), ("Total Clamped Correction", "correction")]):
                    im = ax.imshow(fmaps[key].squeeze().numpy(), cmap="coolwarm", vmin=-0.08, vmax=0.08)
                    ax.set_title(t, fontsize=9)
                    ax.axis("off")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.savefig(cdir / "00690_detail_tone_correction_maps.png", dpi=180, bbox_inches="tight")
                plt.close(fig)

            m05_r = [r for r in rows if r["id"] == "M05"][0]
            m09_r = [r for r in rows if r["id"] == "M09"][0]
            summary_cases.append({"image": cid, "role": "primary_report_case" if cid == "00690" else ("lowest_M05_PSNR_failure_case" if cid == worst_psnr_id else ("highest_M05_Z" if cid == best_z_id else "representative")), "M05_Z": round(m05_r["Z_Reference"], 4), "M05_PSNR": round(m05_r["PSNR"], 2), "M09_PSNR": round(m09_r["PSNR"], 2), "local_dir": str(cdir)})

    (REPORT_DIR / "VISUAL_CASES_INDEX.md").write_text(
        "# Real LOL-v2 Visual Cases Index (Stored Locally — Outside Git)\n\n"
        "> Per dataset distribution policy, raw/derived LOL-v2 Real images are stored locally at:\n"
        f"> `{LOCAL_VIS_DIR}` (not committed to GitHub).\n\n"
        "| Image ID | Role | M05 Z-Ref | M05 PSNR (dB) | M09 PSNR (dB) | Local Folder |\n|---|---|---:|---:|---:|---|\n"
        + "\n".join(f"| `{c['image']}` | {c['role']} | {c['M05_Z']} | {c['M05_PSNR']} | {c['M09_PSNR']} | `{c['local_dir']}` |" for c in summary_cases)
        + "\n",
        encoding="utf-8",
    )
    print(f"Generated real visual cases for {len(case_ids)} LOL-v2 images: {case_ids}")


def generate_7_workspace_screenshots() -> None:
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(project_root=REPO_ROOT)
    win.resize(1400, 860)
    win.show()
    app.processEvents()

    low_p = REPO_ROOT / "samples" / "low" / "scene_01_low.png"
    gt_p = REPO_ROOT / "samples" / "gt" / "scene_01_gt.png"
    low = load_image_rgb_float(low_p)
    gt = load_image_rgb_float(gt_p)

    # Run real pipeline with hooks for WS1/2/3/5
    win.ws_enhancement.load_input_path(low_p, gt_path=gt_p)
    pipe_res = win.pipeline.run(low, model_id="retinexformer_v4", algorithm_id="same_d04", device_preference="cpu", ground_truth_rgb=gt, capture_hooks=True)
    win.ws_enhancement._on_worker_done(pipe_res)
    app.processEvents()

    # Populate WS7 compare with 3 presets
    v4_u8, v4_ms, cmp_res = win.v6_engine.compare_methods(low, ["M05", "M04", "M09", "M01"], gt_rgb=gt, device_preference="cpu")
    win.ws_compare.set_shared_input(low, gt, label="scene_01_low.png")
    win.ws_compare._on_cmp_done({"v4_u8": v4_u8, "v4_ms": v4_ms, "results": cmp_res})
    app.processEvents()

    names = [
        "ws01_enhancement.png",
        "ws02_analysis.png",
        "ws03_architecture.png",
        "ws04_math_lab.png",
        "ws05_evaluation.png",
        "ws06_research_benchmark.png",
        "ws07_compare_batch.png",
    ]
    for idx, fname in enumerate(names):
        win._switch_workspace(idx)
        app.processEvents()
        win.grab().save(str(SHOT_DIR / fname))
    win.close()
    print("Captured real screenshots for all 7 workspaces.")


def generate_consolidated_tables() -> None:
    fb = REPO_ROOT / "research" / "final_benchmark"
    audit = REPO_ROOT / "research" / "audit"

    # 1. Research history table (with honest NOT VERIFIED notes for missing raw logs)
    hist_rows = [
        {"stage": "V0-V3 Backbone", "model_or_method": "RetinexFormer Baseline -> V3_Real_best.pth", "status": "NOT VERIFIED (raw logs not bundled)", "notes": "Pretrained starting checkpoint referenced in V4_pilot.json"},
        {"stage": "V4 Metric-Aware", "model_or_method": "M01 V4_best_z.pth", "status": "VERIFIED", "notes": "Val Z=2.3408, PSNR=18.86; Test Z=2.2641, PSNR=16.6315, SSIM=0.7817"},
        {"stage": "SAME V2.1 D04", "model_or_method": "M02 V4 -> D04", "status": "VERIFIED", "notes": "Val Z=3.1896, PSNR=14.83; Test Z=3.6693, PSNR=12.5587, SSIM=0.4104"},
        {"stage": "V5 Restoration / Zero-DCE / GT Oracle / Regional Grad", "model_or_method": "Historical exploratory studies", "status": "NOT VERIFIED (raw CSVs not bundled)", "notes": "Conceptual findings documented in defense kit; not interpolated"},
        {"stage": "V6 Analytical", "model_or_method": "M03 Tone_pilot, M04 SAME_F, M05 SAME_D", "status": "VERIFIED", "notes": "M05 highest Test Z=3.9212 (Val-selected); M04 Pareto-dominates D04 on (Z,PSNR)"},
        {"stage": "V6 Learnable & Capacity Fusion", "model_or_method": "M06 B/500, M07 C+D04, M08 D+D04, M09 E/250, M10 E+D04", "status": "VERIFIED", "notes": "M09 best restoration PSNR=18.0605 dB, SSIM=0.7974 (+1.43 dB vs V4)"},
    ]
    with (TABLE_DIR / "01_research_history_v0_v6.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist_rows[0].keys()))
        w.writeheader()
        w.writerows(hist_rows)

    # Copy canonical benchmark & audit CSVs into tables/
    for src, dst in [
        (fb / "candidate_registry.csv", TABLE_DIR / "02_validation_69_candidates.csv"),
        (fb / "validation_regression_summary.csv", TABLE_DIR / "02b_validation_69_regression.csv"),
        (fb / "FINAL_RESULTS.csv", TABLE_DIR / "03_test_100_final_results.csv"),
        (fb / "pareto.csv", TABLE_DIR / "04_pareto_analysis.csv"),
        (fb / "paired_bootstrap.csv", TABLE_DIR / "04b_paired_bootstrap_canonical.csv"),
        (fb / "runtime_summary.csv", TABLE_DIR / "05_kaggle_runtime_summary.csv"),
        (audit / "benchmark_parity.csv", TABLE_DIR / "06_independent_benchmark_parity.csv"),
    ]:
        if src.exists():
            dst.write_bytes(src.read_bytes())
    print("Consolidated CSV tables written.")


def write_evidence_manifest() -> None:
    entries = []
    for p in sorted(REPORT_DIR.rglob("*")):
        if p.is_file() and p.name != "REPORT_EVIDENCE_MANIFEST.json":
            rel = p.relative_to(REPO_ROOT).as_posix()
            data = p.read_bytes()
            entries.append({
                "path": rel,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "category": p.parent.name,
            })
    manifest = {
        "generated_by": "scripts/generate_report_assets.py",
        "total_files": len(entries),
        "canonical_bootstrap_M05_vs_M02_Z": {
            "source": "research/final_benchmark/paired_bootstrap.csv",
            "delta": 0.25188082466981143,
            "ci95_lo": 0.2403117131461983,
            "ci95_hi": 0.2644150444915125,
            "wins": 100,
            "independent_check_seed42_B10000_ci95": [0.2403119426075801, 0.26414811194593396],
        },
        "files": entries,
    }
    (REPORT_DIR / "REPORT_EVIDENCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote REPORT_EVIDENCE_MANIFEST.json ({len(entries)} files).")


if __name__ == "__main__":
    generate_11_diagrams()
    generate_real_visual_cases()
    generate_7_workspace_screenshots()
    generate_consolidated_tables()
    write_evidence_manifest()
    print("PHASE 12 REPORT ASSETS COMPLETE.")
