"""Phase 10 — Full 100-Image Kaggle Pixel-Level Reproducibility Verifier (Level 1 & Level 2).

Reads LOL-v2 Real Test Low/Normal, historical V4 Test Cache, and Final_Benchmark_Complete
directly from ZIP archives in memory (zero disk extraction overhead), with per-image
progress persistence and `--resume` support.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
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
    parser.add_argument("--limit", type=int, default=100, help="Number of LOL-v2 Real Test images to verify (max 100).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true", help="Resume from existing partial CSV files.")
    parser.add_argument("--out-prefix", default="kaggle_repro_full100", help="Output filename prefix in research/audit/.")
    parser.add_argument("--save-outputs", action="store_true", help="Save locally inferred PNG outputs (origin=local_inference).")
    parser.add_argument("--output-dir", default="", help="Directory to save local inference outputs when --save-outputs is set.")
    args = parser.parse_args()

    t_total_start = time.perf_counter()
    lolv2_p = Path(args.lolv2_zip)
    v4cache_p = Path(args.v4_cache_zip)
    complete_p = Path(args.complete_zip)
    for p in (lolv2_p, v4cache_p, complete_p):
        if not p.exists():
            raise FileNotFoundError(f"Required Kaggle fixture archive not found: {p}")

    fb = REPO_ROOT / "research" / "final_benchmark"
    audit_dir = REPO_ROOT / "research" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    l1_path = audit_dir / f"{args.out_prefix}_level1.csv"
    l2_path = audit_dir / f"{args.out_prefix}_level2.csv"
    summary_path = audit_dir / f"{args.out_prefix}_summary.json"

    kaggle_rows = {}
    with (fb / "test_metrics_per_image.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            kaggle_rows[(r["id"], r["image"])] = r

    all_ids = sorted({img for (_, img) in kaggle_rows.keys()})
    selected_ids = all_ids[: args.limit]

    # Resume support
    level1_rows = []
    level2_rows = []
    done_images = set()
    if args.resume and l1_path.exists() and l2_path.exists():
        with l2_path.open("r", encoding="utf-8", newline="") as f:
            level2_rows = list(csv.DictReader(f))
        with l1_path.open("r", encoding="utf-8", newline="") as f:
            level1_rows = list(csv.DictReader(f))
        l2_imgs = {r["image"] for r in level2_rows}
        l1_counts = {}
        for r in level1_rows:
            l1_counts[r["image"]] = l1_counts.get(r["image"], 0) + 1
        done_images = {img for img in l2_imgs if l1_counts.get(img, 0) == 10}
        # Trim any incomplete image rows
        level1_rows = [r for r in level1_rows if r["image"] in done_images]
        level2_rows = [r for r in level2_rows if r["image"] in done_images]
        print(f"Resuming: {len(done_images)}/{len(selected_ids)} images already completed.", flush=True)

    engine = V6InferenceEngine(project_root=REPO_ROOT)

    l1_fields = [
        "id", "method", "image", "pixel_exact_equal", "raw_sha256_match",
        "max_abs_diff_u8", "pixel_mae_u8", "pair_psnr_db", "pair_ssim",
        "delta_Z", "delta_PSNR", "delta_SSIM", "method_ms", "metric_pass",
    ]
    l2_fields = [
        "image", "device", "v4_ms", "shape", "pixel_exact_equal", "raw_sha256_match",
        "max_abs_diff_u8", "pixel_mae_u8", "pair_psnr_db", "pair_ssim",
        "delta_Z", "delta_PSNR", "delta_SSIM", "metric_pass",
    ]

    with zipfile.ZipFile(lolv2_p, "r") as z_lol, zipfile.ZipFile(v4cache_p, "r") as z_v4, zipfile.ZipFile(complete_p, "r") as z_comp:
        lol_names = {Path(n).name: n for n in z_lol.namelist() if "Real_captured/Test/" in n and not n.endswith("/")}
        v4_names = {Path(n).stem: n for n in z_v4.namelist() if n.endswith(".png")}
        comp_map = {}
        for n in z_comp.namelist():
            if n.endswith(".png"):
                parts = n.split("/")
                for spec in CANONICAL_METHODS:
                    if spec.id in parts:
                        comp_map[(spec.id, Path(n).stem)] = n
                        break

        for idx, img_id in enumerate(selected_ids, 1):
            if img_id in done_images:
                continue
            t_img = time.perf_counter()
            stem = Path(img_id).stem
            digits = "".join(ch for ch in stem if ch.isdigit())
            low_member = lol_names.get(f"low{digits}.png")
            gt_member = lol_names.get(f"normal{digits}.png")
            v4_member = v4_names.get(digits) or v4_names.get(stem)
            assert low_member and gt_member and v4_member, f"Missing members for {img_id}"

            low_u8 = _read_png_rgb_u8(z_lol, low_member)
            gt_u8 = _read_png_rgb_u8(z_lol, gt_member)
            v4_cache_u8 = _read_png_rgb_u8(z_v4, v4_member)

            # LEVEL 2: Fresh V4 inference vs historical V4 cache
            fresh_v4_u8, v4_ms, dev_str = engine.run_v4_backbone(low_u8, device_preference=args.device)
            l2_cmp = _pixel_compare(fresh_v4_u8, v4_cache_u8)
            m_fresh = evaluate_image(fresh_v4_u8, gt_rgb=gt_u8)
            k_m01 = kaggle_rows[("M01", img_id)]
            l2_dz = abs(m_fresh.z_reference - float(k_m01["Z"]))
            l2_dp = abs(m_fresh.psnr - float(k_m01["PSNR"]))
            l2_ds = abs(m_fresh.ssim - float(k_m01["SSIM"]))
            level2_rows.append({
                "image": img_id,
                "device": dev_str,
                "v4_ms": round(v4_ms, 2),
                "shape": f"{fresh_v4_u8.shape[0]}x{fresh_v4_u8.shape[1]}",
                **l2_cmp,
                "delta_Z": l2_dz,
                "delta_PSNR": l2_dp,
                "delta_SSIM": l2_ds,
                "metric_pass": (l2_dz <= 0.002 and l2_dp <= 0.02 and l2_ds <= 0.002),
            })

            # LEVEL 1: 10 pipelines reusing historical V4 cache
            save_root = Path(args.output_dir) if (args.save_outputs and args.output_dir) else None
            for spec in CANONICAL_METHODS:
                res = engine.run_method(spec.id, low_u8, v4_u8=v4_cache_u8, gt_rgb=gt_u8, device_preference=args.device)
                if save_root is not None:
                    out_sub = save_root / spec.id
                    out_sub.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(res.output_u8).save(out_sub / f"{stem}_local.png")
                k_row = kaggle_rows[(spec.id, img_id)]
                comp_m = comp_map.get((spec.id, stem))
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
                    "method_ms": round(res.method_ms, 2),
                    "metric_pass": (dz <= 0.002 and dp <= 0.02 and ds <= 0.002),
                })

            # Persist checkpoint after every image
            with l1_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=l1_fields)
                w.writeheader()
                w.writerows(level1_rows)
            with l2_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=l2_fields)
                w.writeheader()
                w.writerows(level2_rows)

            if idx % 10 == 0 or idx == len(selected_ids):
                elapsed = time.perf_counter() - t_total_start
                print(f"[{idx}/{len(selected_ids)}] {img_id} done ({time.perf_counter()-t_img:.1f}s) | total={elapsed:.1f}s", flush=True)

    # Aggregate summary
    def _to_bool(v):
        return v is True or str(v).lower() == "true"

    l1_pass = sum(1 for r in level1_rows if _to_bool(r["metric_pass"]))
    l1_exact = sum(1 for r in level1_rows if _to_bool(r["pixel_exact_equal"]))
    l2_pass = sum(1 for r in level2_rows if _to_bool(r["metric_pass"]))
    l2_exact = sum(1 for r in level2_rows if _to_bool(r["pixel_exact_equal"]))

    per_method = {}
    for spec in CANONICAL_METHODS:
        mrows = [r for r in level1_rows if r["id"] == spec.id]
        per_method[spec.id] = {
            "method": spec.short_name,
            "n": len(mrows),
            "metric_pass": sum(1 for r in mrows if _to_bool(r["metric_pass"])),
            "pixel_exact": sum(1 for r in mrows if _to_bool(r["pixel_exact_equal"])),
            "max_delta_Z": max(float(r["delta_Z"]) for r in mrows),
            "max_delta_PSNR": max(float(r["delta_PSNR"]) for r in mrows),
            "max_delta_SSIM": max(float(r["delta_SSIM"]) for r in mrows),
            "mean_method_ms": float(np.mean([float(r["method_ms"]) for r in mrows])),
        }

    summary = {
        "n_images": len(selected_ids),
        "device": args.device,
        "total_elapsed_s": round(time.perf_counter() - t_total_start, 2),
        "thresholds": {"delta_Z": 0.002, "delta_PSNR": 0.02, "delta_SSIM": 0.002},
        "level1": {
            "total_evals": len(level1_rows),
            "metric_pass": l1_pass,
            "metric_fail": len(level1_rows) - l1_pass,
            "pixel_exact": l1_exact,
            "max_delta_Z": max(float(r["delta_Z"]) for r in level1_rows),
            "max_delta_PSNR": max(float(r["delta_PSNR"]) for r in level1_rows),
            "max_delta_SSIM": max(float(r["delta_SSIM"]) for r in level1_rows),
            "per_method": per_method,
        },
        "level2": {
            "total_evals": len(level2_rows),
            "metric_pass": l2_pass,
            "metric_fail": len(level2_rows) - l2_pass,
            "pixel_exact": l2_exact,
            "max_abs_diff_u8": max(int(r["max_abs_diff_u8"]) for r in level2_rows),
            "mean_pixel_mae_u8": float(np.mean([float(r["pixel_mae_u8"]) for r in level2_rows])),
            "mean_v4_ms": float(np.mean([float(r["v4_ms"]) for r in level2_rows])),
            "max_delta_Z": max(float(r["delta_Z"]) for r in level2_rows),
            "max_delta_PSNR": max(float(r["delta_PSNR"]) for r in level2_rows),
            "max_delta_SSIM": max(float(r["delta_SSIM"]) for r in level2_rows),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== FULL REPRODUCIBILITY SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "level1"}, indent=2), flush=True)
    print(f"LEVEL 1: {l1_pass}/{len(level1_rows)} PASS, pixel_exact={l1_exact}/{len(level1_rows)}, max dZ={summary['level1']['max_delta_Z']:.6f}, dPSNR={summary['level1']['max_delta_PSNR']:.6f}, dSSIM={summary['level1']['max_delta_SSIM']:.6f}", flush=True)


if __name__ == "__main__":
    main()
