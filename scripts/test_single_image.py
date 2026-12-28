"""Run the enhancement pipeline on a single image and export result + metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.image_io import load_image_rgb_float, save_image_rgb
from core.pipeline import EnhancementPipeline
from core.visualization import create_side_by_side_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="Test low-light enhancement on one image.")
    parser.add_argument("image", type=Path, help="Duong dan anh dau vao (.png, .jpg, ...)")
    parser.add_argument("--gt", type=Path, help="Anh Ground Truth (tuy chon, de tinh PSNR/SSIM)")
    parser.add_argument("--model", default="retinexformer_v4", help="Model ID (mac dinh: retinexformer_v4)")
    parser.add_argument(
        "--algorithm",
        default="same_d04",
        help="Algorithm ID (mac dinh: same_d04)",
    )
    parser.add_argument("--device", default="auto", help="Thiet bi: auto / cpu / cuda")
    parser.add_argument("--output", type=Path, help="Duong dan anh ket qua (mac dinh: <ten>_enhanced.png)")
    args = parser.parse_args()

    if not args.image.is_file():
        print(f"ERROR: Khong tim thay anh: {args.image}")
        return 1

    low = load_image_rgb_float(args.image)
    gt = load_image_rgb_float(args.gt) if args.gt else None
    if gt is not None and gt.shape != low.shape:
        print("WARNING: Kich thuoc Ground Truth khong khop -> bo qua Ground Truth.")
        gt = None

    pipeline = EnhancementPipeline(project_root=PROJECT_ROOT)
    result = pipeline.run(
        image_rgb=low,
        model_id=args.model,
        algorithm_id=args.algorithm,
        device_preference=args.device,
        ground_truth_rgb=gt,
    )

    out_path = args.output or args.image.with_name(f"{args.image.stem}_enhanced.png")
    save_image_rgb(result.enhanced_rgb, out_path)
    cmp_path = out_path.with_name(f"{out_path.stem}_comparison.png")
    create_side_by_side_comparison(
        [("Original", low), ("Enhanced", result.enhanced_rgb)],
        output_path=cmp_path,
    )

    inp, enh = result.input_metrics, result.enhanced_metrics
    print(f"Anh vao    : {args.image} ({low.shape[1]}x{low.shape[0]})")
    print(f"Model/Algo : {result.model_id} + {result.algorithm_id} | {result.device_str}")
    print(f"Thoi gian  : {result.total_ms:.1f} ms")
    print(f"Truoc      : MLI={inp.mli:.4f}, CI={inp.ci:.4f}, H={inp.entropy:.4f}, AG={inp.ag:.4f}")
    print(f"Sau        : MLI={enh.mli:.4f}, CI={enh.ci:.4f}, H={enh.entropy:.4f}, AG={enh.ag:.4f}")
    if gt is not None:
        print(f"Full-ref   : PSNR={enh.psnr:.2f}, SSIM={enh.ssim:.4f}, MAE={enh.mae:.4f}, MSE={enh.mse:.4f}")
    print(f"Xuat anh   : {out_path}")
    print(f"Xuat so sanh: {cmp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
