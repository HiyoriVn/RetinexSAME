"""Phase 16B — Export Full 1,000 Kaggle Test Outputs (M01–M10 x 100 LOL-v2 Real Test images).

Restores and verifies all 1,000 original Kaggle benchmark PNGs from `Final_Benchmark_Complete.zip`
into `RetinexSAME_Releases/Test_Results/LOLv2_Real_Test/M01..M10/` without re-running inference,
and writes a complete SHA256 + dimension manifest distinguishing `kaggle_original_benchmark`
from `local_inference`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image

CANONICAL_IDS = [f"M{i:02d}" for i in range(1, 11)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export all 1,000 original Kaggle test outputs.")
    parser.add_argument(
        "--complete-zip",
        default=r"C:\Users\Admin\OneDrive\Pictures\Final_Benchmark_Complete.zip",
    )
    parser.add_argument(
        "--out-dir",
        default=r"C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME_Releases\Test_Results\LOLv2_Real_Test",
    )
    args = parser.parse_args()

    zpath = Path(args.complete_zip)
    if not zpath.exists():
        raise FileNotFoundError(f"Missing Final_Benchmark_Complete.zip: {zpath}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    counts = {mid: 0 for mid in CANONICAL_IDS}
    total_bytes = 0

    with zipfile.ZipFile(zpath, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir() or not info.filename.lower().endswith(".png"):
                continue
            parts = info.filename.replace("\\", "/").split("/")
            matched_mid = next((p for p in parts if p in counts), None)
            if matched_mid is None:
                continue

            img_name = Path(info.filename).name
            img_id = Path(info.filename).stem
            data = zf.read(info.filename)
            sha = hashlib.sha256(data).hexdigest()

            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size

            dest_dir = out_root / matched_mid
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / img_name
            dest_file.write_bytes(data)

            counts[matched_mid] += 1
            total_bytes += len(data)
            manifest_rows.append(
                {
                    "image_id": img_id,
                    "method": matched_mid,
                    "origin": "kaggle_original_benchmark",
                    "width": w,
                    "height": h,
                    "size_bytes": len(data),
                    "sha256": sha,
                    "relative_path": f"{matched_mid}/{img_name}",
                    "absolute_path": str(dest_file),
                }
            )

    # Verify exact 100 images per pipeline = 1,000 total
    for mid, cnt in counts.items():
        if cnt != 100:
            raise RuntimeError(f"Expected 100 images for {mid}, got {cnt}")
    assert len(manifest_rows) == 1000, f"Expected 1000 total images, got {len(manifest_rows)}"

    csv_path = out_root / "kaggle_test_outputs_manifest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    summary = {
        "origin": "kaggle_original_benchmark",
        "source_archive": str(zpath),
        "output_root": str(out_root),
        "total_images": len(manifest_rows),
        "total_bytes": total_bytes,
        "counts_per_method": counts,
        "dataset_distribution_note": "LOL-v2 Real Test derived images are stored locally outside Git.",
        "files": manifest_rows,
    }
    json_path = out_root / "kaggle_test_outputs_manifest.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"EXPORTED: {len(manifest_rows)} PNGs ({total_bytes:,} bytes / {total_bytes / 1e6:.2f} MB) -> {out_root}")
    print(f"COUNTS  : {counts}")
    print(f"MANIFEST: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
