"""Phase 05 — Real Kaggle Pixel-Level Reproducibility Verifier (Level 1 & Level 2).

Reads LOL-v2 Real Test Low/Normal, historical V4 Test Cache, and Final_Benchmark_Complete
directly from ZIP archives in memory (zero disk extraction overhead).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.metrics import evaluate_image
from core.v6_engine import CANONICAL_METHODS, V6InferenceEngine


def _read_png_rgb_u8(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    with zf.open(member, "r") as f:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def _pixel_compare(a: np.ndarray, b: np.ndarray) -> dict:
    assert a.shape == b.shape, f"Shape mismatch {a.shape} vs {b.shape}"
    exact = bool(np.array_equal(a, b))
    diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
    max_abs = int(diff.max())
    mae_u8 = float(diff.mean())
    psnr = float("inf") if exact else float(peak_signal_noise_ratio(b, a, data_range=255))
    ssim = 1.0 if exact else float(structural_similarity(b, a, channel_axis=-1, data_range=255))
    return {
        "pixel_exact_equal": exact,
        "raw_sha256_match": hashlib.sha256(a.tobytes()).hexdigest() == hashlib.sha256(b.tobytes()).hexdigest(),
        "max_abs_diff_u8": max_abs,
        "pixel_mae_u8": mae_u8,
        "pair_psnr_db": psnr,
        "pair_ssim": ssim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Level 1 & Level 2 Kaggle reproducibility.")
    parser.add_argument("--lolv2-zip", default=r"C:\Users\Admin\Downloads\LOL-v2.zip")
    parser.add_argument("--v4-cache-zip", default=r"C:\Users\Admin\Downloads\RetinexSAME\Training Backup Soucre\V4_Test_Inference_Cache.zip")
    parser.add_argument("--complete-zip", default=r"C:\Users\Admin\OneDrive\Pictures\Final_Benchmark_Complete.zip")
    parser.add_argument("--limit", type=int, default=10, help="Number of LOL-v2 Real Test images to verify (max 100).")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    lolv2_p = Path(args.lolv2_zip)
    v4cache_p = Path(args.v4_cache_zip)
    complete_p = Path(args.complete_zip)
    for p in (lolv2_p, v4cache_p, complete_p):
        if not p.exists():
            raise FileNotFoundError(f"Required Kaggle fixture archive not found: {p}")

    fb = REPO_ROOT / "research" / "final_benchmark"
    audit_dir = REPO_ROOT / "research" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Load Kaggle per-image reference table
    kaggle_rows = {}
    with (fb / "test_metrics_per_image.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            kaggle_rows[(r["id"], r["image"])] = r

    # Pick deterministic image IDs (prioritizing visual_selection.json if available)
    vis_ids = []
    vis_json = fb / "visual_selection.json"
    if vis_json.exists():
        raw_vis = json.loads(vis_json.read_text(encoding="utf-8"))
        if isinstance(raw_vis, list):
            vis_ids = [str(x) for x in raw_vis]
        elif isinstance(raw_vis, dict):
            for v in raw_vis.values():
                if isinstance(v, list):
                    vis_ids.extend(str(x) for x in v)

    all_ids = sorted({img for (_, img) in kaggle_rows.keys()})
    selected_ids = []
    for vid in vis_ids:
        stem = Path(vid).stem
        for aid in all_ids:
            if stem in aid and aid not in selected_ids:
                selected_ids.append(aid)
    for aid in all_ids:
        if len(selected_ids) >= args.limit:
            break
        if aid not in selected_ids:
            selected_ids.append(aid)
    selected_ids = selected_ids[: args.limit]
    print(f"Selected {len(selected_ids)} real LOL-v2 Real Test images: {selected_ids}")

    engine = V6InferenceEngine(project_root=REPO_ROOT)

    level1_rows = []
    level2_rows = []

    with zipfile.ZipFile(lolv2_p, "r") as z_lol, zipfile.ZipFile(v4cache_p, "r") as z_v4, zipfile.ZipFile(complete_p, "r") as z_comp:
        lol_names = {Path(n).name: n for n in z_lol.namelist() if "Real_captured/Test/" in n and not n.endswith("/")}
        v4_names = {Path(n).stem: n for n in z_v4.namelist() if n.endswith(".png")}
        comp_names = [n for n in z_comp.namelist() if n.endswith(".png")]

        def find_complete_member(mid: str, img_id: str) -> str | None:
            stem = Path(img_id).stem
            for n in comp_names:
                if f"/{mid}/" in f"/{n}" and Path(n).stem == stem:
                    return n
            return None

        for img_id in selected_ids:
            stem = Path(img_id).stem
            digits = "".join(ch for ch in stem if ch.isdigit())
            low_member = lol_names.get(f"low{digits}.png")
            gt_member = lol_names.get(f"normal{digits}.png")
            v4_member = v4_names.get(digits) or v4_names.get(stem)
            assert low_member and gt_member and v4_member, f"Missing members for {img_id}"

            low_u8 = _read_png_rgb_u8(z_lol, low_member)
            gt_u8 = _read_png_rgb_u8(z_lol, gt_member)
            v4_cache_u8 = _read_png_rgb_u8(z_v4, v4_member)

            # LEVEL 2: Fresh V4 inference from Low RGB vs historical V4 cache
            fresh_v4_u8, v4_ms, dev_str = engine.run_v4_backbone(low_u8, device_preference=args.device)
            l2_cmp = _pixel_compare(fresh_v4_u8, v4_cache_u8)
            m_fresh = evaluate_image(fresh_v4_u8, gt_rgb=gt_u8)
            k_m01 = kaggle_rows[("M01", img_id)]
            l2_row = {
                "image": img_id,
                "device": dev_str,
                "v4_ms": round(v4_ms, 2),
                "shape": f"{fresh_v4_u8.shape[0]}x{fresh_v4_u8.shape[1]}",
                **l2_cmp,
                "delta_Z": abs(m_fresh.z_reference - float(k_m01["Z"])),
                "delta_PSNR": abs(m_fresh.psnr - float(k_m01["PSNR"])),
                "delta_SSIM": abs(m_fresh.ssim - float(k_m01["SSIM"])),
            }
            level2_rows.append(l2_row)

            # LEVEL 1: Post-processing/fusion reproduction from historical V4 cache (M01..M10)
            for spec in CANONICAL_METHODS:
                res = engine.run_method(spec.id, low_u8, v4_u8=v4_cache_u8, gt_rgb=gt_u8, device_preference=args.device)
                k_row = kaggle_rows[(spec.id, img_id)]
                comp_m = find_complete_member(spec.id, img_id)
                pix_cmp = (
                    _pixel_compare(res.output_u8, _read_png_rgb_u8(z_comp, comp_m))
                    if comp_m
                    else {"pixel_exact_equal": None, "raw_sha256_match": None, "max_abs_diff_u8": None, "pixel_mae_u8": None, "pair_psnr_db": None, "pair_ssim": None}
                )
                dz = abs(res.metrics.z_reference - float(k_row["Z"]))
                dp = abs(res.metrics.psnr - float(k_row["PSNR"]))
                ds = abs(res.metrics.ssim - float(k_row["SSIM"]))
                level1_rows.append({
                    "id": spec.id,
                    "method": spec.short_name,
                    "image": img_id,
                    **pix_cmp,
                    "delta_Z": dz,
                    "delta_PSNR": dp,
                    "delta_SSIM": ds,
                    "metric_pass": (dz <= 0.002 and dp <= 0.02 and ds <= 0.002),
                })

    with (audit_dir / "kaggle_repro_level1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(level1_rows[0].keys()))
        w.writeheader()
        w.writerows(level1_rows)

    with (audit_dir / "kaggle_repro_level2.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(level2_rows[0].keys()))
        w.writeheader()
        w.writerows(level2_rows)

    l1_pass = sum(1 for r in level1_rows if r["metric_pass"])
    l1_exact = sum(1 for r in level1_rows if r["pixel_exact_equal"] is True)
    l1_max_dz = max(r["delta_Z"] for r in level1_rows)
    l1_max_dp = max(r["delta_PSNR"] for r in level1_rows)
    l1_max_ds = max(r["delta_SSIM"] for r in level1_rows)

    l2_max_dz = max(r["delta_Z"] for r in level2_rows)
    l2_max_dp = max(r["delta_PSNR"] for r in level2_rows)
    l2_max_ds = max(r["delta_SSIM"] for r in level2_rows)
    l2_max_pix = max(r["max_abs_diff_u8"] for r in level2_rows)
    l2_mean_mae = float(np.mean([r["pixel_mae_u8"] for r in level2_rows]))

    print(f"LEVEL 1 ({len(level1_rows)} evals): metric_pass={l1_pass}/{len(level1_rows)}, pixel_exact={l1_exact}/{len(level1_rows)}, max |dZ|={l1_max_dz:.6f}, max |dPSNR|={l1_max_dp:.6f}, max |dSSIM|={l1_max_ds:.6f}")
    print(f"LEVEL 2 ({len(level2_rows)} evals): max_abs_diff_u8={l2_max_pix}, mean_pixel_mae_u8={l2_mean_mae:.6f}, max |dZ|={l2_max_dz:.6f}, max |dPSNR|={l2_max_dp:.6f}, max |dSSIM|={l2_max_ds:.6f}")


if __name__ == "__main__":
    main()
