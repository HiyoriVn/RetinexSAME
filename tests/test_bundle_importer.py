"""Security, SHA256 validation, dependency checking, and regression tests for Kaggle ZIP bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import zipfile

import numpy as np
import pytest

from core.bundle_importer import (
    UnsafeArchiveError,
    check_python_dependencies,
    import_kaggle_bundle,
    safe_extract_zip,
)
from core.bundle_regression import (
    compare_image_arrays,
    run_bundle_regression,
    verify_evaluator_parity,
)
from core.image_io import save_image_rgb


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_safe_extract_rejects_zip_slip_and_absolute_paths(tmp_path: Path) -> None:
    evil_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.py", "print('pwn')")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(evil_zip, tmp_path / "out1")

    abs_zip = tmp_path / "abs.zip"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr("/etc/passwd", "root:x:0:0")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(abs_zip, tmp_path / "out2")


def test_safe_extract_rejects_symlinks(tmp_path: Path) -> None:
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link.py")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/hosts")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(sym_zip, tmp_path / "out_sym")


def test_dependency_checker_identifies_satisfied_and_missing(tmp_path: Path) -> None:
    mod = tmp_path / "sample_mod.py"
    mod.write_text(
        "import os\nimport numpy as np\nimport torch\nimport nonexistent_kaggle_pkg_xyz\n",
        encoding="utf-8",
    )
    res = check_python_dependencies([mod])
    assert "numpy" in res.satisfied
    assert "torch" in res.satisfied
    assert "nonexistent_kaggle_pkg_xyz" in res.missing
    assert "os" not in res.missing


def test_bundle_import_manifest_validation_and_staging(tmp_path: Path) -> None:
    fake_root = tmp_path / "repo"
    (fake_root / "algorithms" / "plugins").mkdir(parents=True)
    v6_sentinel = fake_root / "algorithms" / "plugins" / "v6_placeholder.py"
    v6_sentinel.write_text("# V6 untouched", encoding="utf-8")

    same_src = (
        b"import numpy as np\n"
        b"def apply_same_v21(img, **kwargs):\n"
        b"    return np.clip(img * 1.2, 0.0, 1.0)\n"
    )
    comp_src = (
        b"from core.metrics import evaluate_image as _eval\n"
        b"def evaluate_image(img):\n"
        b"    r = _eval(img)\n"
        b"    return {'MLI': r.mli, 'CI': r.ci, 'Entropy': r.entropy, 'AG': r.ag}\n"
    )
    csv_bytes = b"method,split,num_images,MLI,CI,Entropy,AG,PSNR,SSIM,Z_Reference,record_type\nV4,validation,69,0.54,0.26,7.67,0.08,14.8,0.47,3.18,historical\n"
    cfg_bytes = json.dumps({"candidate": "V4+D04"}).encode("utf-8")

    # Create valid bundle with manifest
    bundle_zip = tmp_path / "valid_bundle.zip"
    manifest = {
        "files": {
            "same_v21.py": _sha256_bytes(same_src),
            "competition_metrics.py": _sha256_bytes(comp_src),
            "benchmarks/ablation.csv": _sha256_bytes(csv_bytes),
            "final_candidates.json": _sha256_bytes(cfg_bytes),
        }
    }
    with zipfile.ZipFile(bundle_zip, "w") as zf:
        zf.writestr("same_v21.py", same_src)
        zf.writestr("competition_metrics.py", comp_src)
        zf.writestr("benchmarks/ablation.csv", csv_bytes)
        zf.writestr("final_candidates.json", cfg_bytes)
        zf.writestr("asset_manifest.json", json.dumps(manifest))

    report = import_kaggle_bundle(bundle_zip, project_root=fake_root, strict_sha256=True)
    assert report.ok is True
    assert (fake_root / "algorithms" / "authoritative" / "same_v21.py").exists()
    assert (fake_root / "research" / "imported_bundle" / "code" / "competition_metrics.py").exists()
    assert (fake_root / "research" / "imported_bundle" / "benchmarks" / "ablation.csv").exists()
    assert (fake_root / "research" / "imported_bundle" / "import_receipt.json").exists()
    assert v6_sentinel.read_text(encoding="utf-8") == "# V6 untouched"

    # Tampered SHA256 must fail in strict mode
    bad_zip = tmp_path / "bad_hash.zip"
    manifest["files"]["same_v21.py"] = "0" * 64
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("same_v21.py", same_src)
        zf.writestr("asset_manifest.json", json.dumps(manifest))
    bad_report = import_kaggle_bundle(bad_zip, project_root=fake_root, strict_sha256=True)
    assert bad_report.ok is False
    assert any("SHA256 mismatch" in e for e in bad_report.errors)


def test_regression_comparison_and_evaluator_parity_helpers(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ref = rng.random((32, 32, 3), dtype=np.float32)
    near = np.clip(ref + 1e-4, 0.0, 1.0).astype(np.float32)
    far = np.clip(ref + 0.2, 0.0, 1.0).astype(np.float32)

    ok_item = compare_image_arrays(near, ref, filename="ok.png", mae_tol=1e-2, psnr_min_db=40.0)
    assert ok_item.passed is True
    bad_item = compare_image_arrays(far, ref, filename="far.png", mae_tol=1e-2, psnr_min_db=40.0)
    assert bad_item.passed is False

    img_path = tmp_path / "img.png"
    save_image_rgb(ref, img_path)
    comp_path = tmp_path / "competition_metrics.py"
    comp_path.write_text(
        "from core.metrics import evaluate_image as _eval\n"
        "def evaluate_image(img):\n"
        "    r = _eval(img)\n"
        "    return {'MLI': r.mli, 'CI': r.ci, 'Entropy': r.entropy, 'AG': r.ag}\n",
        encoding="utf-8",
    )
    parity = verify_evaluator_parity(comp_path, [img_path], atol=1e-6)
    assert len(parity) == 1 and parity[0].passed is True


def test_live_kaggle_bundle_regression_when_imported() -> None:
    """Runs real numerical regression when a Kaggle bundle is imported; skips cleanly otherwise."""
    summary = run_bundle_regression()
    if summary.status == "SKIPPED_AWAITING_BUNDLE":
        pytest.skip("Kaggle deployment bundle not yet imported — trained-model regression awaiting bundle.")
    assert summary.status == "PASSED", f"Bundle regression failed: {summary.notes}"
