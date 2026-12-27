"""Phase 16A — Automatic Model Checkpoint Verifier & Safe Downloader.

Checks all 5 frozen deployment checkpoints against `configs/v6_asset_registry.json`:
- V4_best_z.pth, B_iter_500.pt, C_iter_500.pt, D_iter_500.pt, E_iter_250.pt
If all 5 exist and match their exact SHA256 checksums, no download is performed.
Supports authenticated download for private GitHub Releases (via user-provided token
or GITHUB_TOKEN env var; NEVER hardcoded or logged), retry + timeout, streaming progress,
safe Zip-Slip/symlink extraction, and full 15/15 canonical asset SHA256 verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import zipfile


DEFAULT_RELEASE_TAG = "v6.0.0"
DEFAULT_CHECKPOINTS_URL = (
    "https://github.com/HiyoriVn/RetinexSAME/releases/download/v6.0.0/RetinexSAME_V6_Checkpoints.zip"
)
DEFAULT_CHECKPOINTS_ZIP_SHA256 = (
    "3265f139458f10504555ab88d2641e9e9f95f179f3ece85db3a50869ef49f59b"
)

REQUIRED_CHECKPOINTS: Dict[str, str] = {
    "V4_best_z.pth": "models/checkpoints/V4_best_z.pth",
    "B_iter_500.pt": "models/checkpoints/B_iter_500.pt",
    "C_iter_500.pt": "models/checkpoints/C_iter_500.pt",
    "D_iter_500.pt": "models/checkpoints/D_iter_500.pt",
    "E_iter_250.pt": "models/checkpoints/E_iter_250.pt",
}

ALL_15_CANONICAL_ASSETS: Dict[str, str] = {
    **REQUIRED_CHECKPOINTS,
    "V4_pilot.json": "configs/v6_frozen/V4_pilot.json",
    "D04_config.json": "configs/v6_frozen/D04_config.json",
    "pilot_configurations.json": "configs/v6_frozen/pilot_configurations.json",
    "competition_metrics.py": "algorithms/v6_research/competition_metrics.py",
    "same_v21.py": "algorithms/v6_research/same_v21.py",
    "same_enhancement.py": "algorithms/v6_research/same_enhancement.py",
    "amm_enhancement.py": "algorithms/v6_research/amm_enhancement.py",
    "v6_analytical.py": "algorithms/v6_research/v6_analytical.py",
    "v6_learnable_fusion.py": "algorithms/v6_research/v6_learnable_fusion.py",
    "capacity_fusion.py": "algorithms/v6_research/capacity_fusion.py",
}


@dataclass
class CheckpointAuditStatus:
    """Verification status of the 5 frozen checkpoints and 15 canonical assets."""

    all_checkpoints_ready: bool
    all_15_assets_ready: bool
    ok_checkpoints: List[str] = field(default_factory=list)
    missing_checkpoints: List[str] = field(default_factory=list)
    corrupted_checkpoints: List[str] = field(default_factory=list)
    failed_canonical_assets: List[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_asset_registry(project_root: Path) -> Dict[str, Dict[str, object]]:
    reg_path = project_root / "configs" / "v6_asset_registry.json"
    if not reg_path.exists():
        raise FileNotFoundError(f"Missing canonical asset registry: {reg_path}")
    return json.loads(reg_path.read_text(encoding="utf-8"))


def check_checkpoints_status(project_root: Path) -> CheckpointAuditStatus:
    """Verify all 5 frozen checkpoints and all 15 canonical assets against registry SHA256."""
    reg = load_asset_registry(project_root)
    ok_ckpts: List[str] = []
    missing: List[str] = []
    corrupted: List[str] = []

    for name, rel in REQUIRED_CHECKPOINTS.items():
        p = project_root / rel
        exp = str(reg[name]["sha256"]).lower()
        if not p.exists():
            missing.append(name)
        elif sha256_file(p).lower() != exp:
            corrupted.append(name)
        else:
            ok_ckpts.append(name)

    failed_15: List[str] = []
    for name, rel in ALL_15_CANONICAL_ASSETS.items():
        p = project_root / rel
        exp = str(reg[name]["sha256"]).lower()
        if not p.exists() or sha256_file(p).lower() != exp:
            failed_15.append(name)

    return CheckpointAuditStatus(
        all_checkpoints_ready=(len(missing) == 0 and len(corrupted) == 0),
        all_15_assets_ready=(len(failed_15) == 0),
        ok_checkpoints=ok_ckpts,
        missing_checkpoints=missing,
        corrupted_checkpoints=corrupted,
        failed_canonical_assets=failed_15,
    )


def download_checkpoints_zip(
    url: str,
    dest_path: Path,
    expected_sha256: Optional[str] = DEFAULT_CHECKPOINTS_ZIP_SHA256,
    token: Optional[str] = None,
    timeout_s: float = 30.0,
    max_retries: int = 3,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Download checkpoints ZIP with streaming progress, timeout, retry, and SHA256 check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    auth_token = (token or os.environ.get("GITHUB_TOKEN") or "").strip()
    headers = {"User-Agent": "RetinexSAME-ModelDownloader/6.0.1"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        headers["Accept"] = "application/octet-stream"

    last_err: Optional[Exception] = None
    for attempt in range(1, max(1, max_retries) + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Quá trình tải đã bị hủy bởi người dùng.")
        try:
            if progress_cb:
                progress_cb(0, 0, f"Đang kết nối (lần thử {attempt}/{max_retries})...")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                read_bytes = 0
                with tmp_path.open("wb") as out_f:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Quá trình tải đã bị hủy bởi người dùng.")
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        read_bytes += len(chunk)
                        if progress_cb:
                            progress_cb(read_bytes, total, f"Đang tải... {read_bytes / 1e6:.2f} MB")
            if expected_sha256:
                got = sha256_file(tmp_path).lower()
                if got != expected_sha256.lower():
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Sai lệch SHA256 gói ZIP tải về: kỳ vọng {expected_sha256[:16]}..., nhận được {got[:16]}..."
                    )
            tmp_path.replace(dest_path)
            return dest_path
        except InterruptedError:
            tmp_path.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp_path.unlink(missing_ok=True)
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 5.0))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    raise ConnectionError(
        f"Không thể tải gói checkpoint sau {max_retries} lần thử ({type(last_err).__name__}: {last_err}). "
        "Nếu repository đang ở chế độ Private, hãy nhập GitHub Personal Access Token hoặc dùng nút 'Nhập tệp ZIP thủ công'."
    )


def install_checkpoints_from_zip(
    zip_path: Path,
    project_root: Path,
) -> CheckpointAuditStatus:
    """Safely extract checkpoints from a local/downloaded ZIP (anti Zip-Slip & symlink) and verify 15/15 assets."""
    zpath = Path(zip_path)
    if not zpath.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ZIP: {zpath}")

    root_resolved = project_root.resolve()
    allowed_prefixes = ("models/checkpoints/", "configs/v6_frozen/")

    with zipfile.ZipFile(zpath, "r") as zf:
        if zf.testzip() is not None:
            raise zipfile.BadZipFile("Tệp ZIP bị hỏng (CRC check thất bại).")
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Reject symlinks
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError(f"Từ chối symlink không an toàn trong ZIP: {info.filename}")
            # Reject absolute paths or traversal (Zip-Slip)
            norm = info.filename.replace("\\", "/")
            if norm.startswith("/") or ".." in Path(norm).parts:
                raise ValueError(f"Phát hiện đường dẫn Zip-Slip không an toàn: {info.filename}")
            if not norm.startswith(allowed_prefixes):
                # Only extract checkpoints/frozen configs; ignore README/manifests/other files
                continue
            target = (root_resolved / norm).resolve()
            if not str(target).startswith(str(root_resolved)):
                raise ValueError(f"Đường dẫn giải nén vượt ngoài thư mục dự án: {info.filename}")
            # Do not overwrite already-valid frozen configs; only install checkpoints (or missing configs)
            if norm.startswith("configs/v6_frozen/") and target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())

    status = check_checkpoints_status(project_root)
    if not status.all_checkpoints_ready:
        raise ValueError(
            f"Xác minh sau giải nén thất bại — thiếu: {status.missing_checkpoints}, sai SHA256: {status.corrupted_checkpoints}."
        )
    return status
