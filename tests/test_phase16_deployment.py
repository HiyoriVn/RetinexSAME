"""Phase 16C — Verification Tests for Model Downloader, Offline Install, Corrupt/Network Edge Cases & Output Export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import threading
import zipfile

import pytest

from core.model_downloader import (
    ALL_15_CANONICAL_ASSETS,
    REQUIRED_CHECKPOINTS,
    check_checkpoints_status,
    download_checkpoints_zip,
    install_checkpoints_from_zip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prepare_clean_project_copy(tmp_path: Path, include_checkpoints: bool = False) -> Path:
    """Create a minimal clean project directory with registry + frozen configs/sources."""
    proj = tmp_path / "clean_retinexsame"
    shutil.copy2(REPO_ROOT / "configs" / "v6_asset_registry.json", (proj / "configs" / "v6_asset_registry.json").parent.mkdir(parents=True, exist_ok=True) or (proj / "configs" / "v6_asset_registry.json"))
    for name, rel in ALL_15_CANONICAL_ASSETS.items():
        if not include_checkpoints and name in REQUIRED_CHECKPOINTS:
            continue
        dst = proj / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    return proj


def test_all_5_checkpoints_ready_does_not_require_download():
    status = check_checkpoints_status(REPO_ROOT)
    assert status.all_checkpoints_ready is True
    assert status.all_15_assets_ready is True
    assert len(status.ok_checkpoints) == 5
    assert status.missing_checkpoints == []
    assert status.corrupted_checkpoints == []


def test_missing_and_corrupted_checkpoints_detected(tmp_path: Path):
    proj = _prepare_clean_project_copy(tmp_path, include_checkpoints=False)
    st_missing = check_checkpoints_status(proj)
    assert st_missing.all_checkpoints_ready is False
    assert set(st_missing.missing_checkpoints) == set(REQUIRED_CHECKPOINTS.keys())

    # Write corrupted V4 checkpoint -> detected in corrupted_checkpoints
    bad_v4 = proj / "models" / "checkpoints" / "V4_best_z.pth"
    bad_v4.parent.mkdir(parents=True, exist_ok=True)
    bad_v4.write_bytes(b"corrupted-checkpoint-bytes")
    st_corrupt = check_checkpoints_status(proj)
    assert st_corrupt.all_checkpoints_ready is False
    assert "V4_best_z.pth" in st_corrupt.corrupted_checkpoints


def test_offline_zip_install_and_clean_15_of_15_verification(tmp_path: Path):
    ckpt_zip = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME_Releases\v6.0.0\RetinexSAME_V6_Checkpoints.zip")
    if not ckpt_zip.exists():
        pytest.skip("Local RetinexSAME_V6_Checkpoints.zip not found")

    proj = _prepare_clean_project_copy(tmp_path, include_checkpoints=False)
    status = install_checkpoints_from_zip(ckpt_zip, proj)
    assert status.all_checkpoints_ready is True
    assert status.all_15_assets_ready is True
    assert len(status.ok_checkpoints) == 5


def test_zip_slip_rejected_by_checkpoint_installer(tmp_path: Path):
    proj = _prepare_clean_project_copy(tmp_path, include_checkpoints=False)
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")
    with pytest.raises(ValueError, match="Zip-Slip"):
        install_checkpoints_from_zip(evil_zip, proj)


def test_network_failure_and_interrupted_download_cleanup(tmp_path: Path):
    dest = tmp_path / "ckpt.zip"

    # 1. Pre-cancelled download raises InterruptedError and leaves no partial file
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        download_checkpoints_zip(
            url="https://127.0.0.1:1/nonexistent.zip",
            dest_path=dest,
            expected_sha256=None,
            timeout_s=1.0,
            max_retries=1,
            cancel_event=cancel,
        )
    assert not dest.exists()
    assert not dest.with_suffix(".zip.part").exists()

    # 2. Unreachable host / network outage raises clean ConnectionError after retries
    with pytest.raises(ConnectionError):
        download_checkpoints_zip(
            url="http://127.0.0.1:1/unreachable.zip",
            dest_path=dest,
            expected_sha256=None,
            timeout_s=1.0,
            max_retries=1,
        )
    assert not dest.exists()
    assert not dest.with_suffix(".zip.part").exists()


def test_reproducibility_cli_supports_save_outputs_flags():
    script_txt = (REPO_ROOT / "scripts" / "verify_kaggle_reproducibility.py").read_text(encoding="utf-8")
    assert "--save-outputs" in script_txt
    assert "--output-dir" in script_txt
