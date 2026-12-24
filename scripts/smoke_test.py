"""End-to-end headless smoke test covering sample loading, pipeline execution, metrics, and export."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.image_io import load_image_rgb_float, save_image_rgb
from core.pipeline import EnhancementPipeline
from core.visualization import create_side_by_side_comparison


def main() -> int:
    print("=== Running Low-Light Studio Smoke Test ===")
    low_path = PROJECT_ROOT / "samples" / "low" / "scene_01_low.png"
    gt_path = PROJECT_ROOT / "samples" / "gt" / "scene_01_gt.png"
    if not low_path.exists():
        print(f"ERROR: Missing demo sample {low_path}")
        return 1

    low = load_image_rgb_float(low_path)
    gt = load_image_rgb_float(gt_path) if gt_path.exists() else None
    pipeline = EnhancementPipeline(project_root=PROJECT_ROOT)

    # 1. Identity + SAME Reference Prototype (authoritative SAME D04 requires Kaggle bundle)
    res_same = pipeline.run(
        image_rgb=low,
        model_id="identity_passthrough",
        algorithm_id="same_reference_prototype",
        ground_truth_rgb=gt,
        device_preference="cpu",
    )
    print(
        f"[PASS] Identity + SAME Reference Prototype: {res_same.total_ms:.1f} ms | "
        f"MLI={res_same.enhanced_metrics.mli:.4f}, CI={res_same.enhanced_metrics.ci:.4f}, "
        f"H={res_same.enhanced_metrics.entropy:.4f}, AG={res_same.enhanced_metrics.ag:.4f}"
    )

    # 2. Retinexformer architecture forward pass + hooks (on small crop for speed)
    res_rf = pipeline.run(
        image_rgb=low[:64, :64],
        model_id="retinexformer_untrained_verify",
        algorithm_id="none",
        device_preference="cpu",
        capture_hooks=True,
    )
    assert len(res_rf.hook_shapes) >= 10
    print(f"[PASS] Retinexformer Architecture Forward + {len(res_rf.hook_shapes)} Hooks: {res_rf.total_ms:.1f} ms")

    # 3. Export test
    with tempfile.TemporaryDirectory() as tmp:
        out_img = save_image_rgb(res_same.enhanced_rgb, Path(tmp) / "enhanced.png")
        out_cmp = Path(tmp) / "comparison.png"
        create_side_by_side_comparison(
            [("Original", low), ("Enhanced", res_same.enhanced_rgb)],
            output_path=out_cmp,
        )
        assert out_img.exists() and out_cmp.exists()
        print("[PASS] Image & comparison export verified.")

    print("SMOKE TEST PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
