"""Safe Kaggle ZIP deployment bundle importer, SHA256 validator, and dependency checker.

Supports importing a deployment ZIP bundle exported from the Kaggle research workflow containing:
- V4_best_z.pth
- model_utils.py
- same_enhancement.py
- same_v21.py
- competition_metrics.py
- final_candidates.json
- Model configuration JSON files
- Benchmark CSV files
- Asset manifest with SHA256 hashes (manifest.json / asset_manifest.json)
- Paired demonstration images (demo_images/ or samples/)
- Reference inference outputs (reference_outputs/ or reference_inference/)

Security & Integrity:
- Prevents Zip-Slip path traversal, absolute paths, symlinks, and zip-bomb oversized archives.
- Validates manifest SHA256 hashes and verifies V4_best_z.pth against the known V4 SHA256.
- Inspects Python AST imports of bundled .py files to check dependencies before staging.
- Never overwrites V6 plugin slots or fabricates missing assets.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple
import zipfile

from core.image_io import compute_sha256


EXPECTED_V4_SHA256 = "fdd3c73bca95bd092cb1c9798eae9addf30e26cc6c7bc4774a829fd6224b29fe"

REQUIRED_BUNDLE_COMPONENTS = (
    "V4_best_z.pth",
    "model_utils.py",
    "same_enhancement.py",
    "same_v21.py",
    "competition_metrics.py",
    "final_candidates.json",
)

MANIFEST_FILENAMES = (
    "asset_manifest.json",
    "manifest.json",
    "sha256_manifest.json",
    "checksums.json",
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

MAX_ARCHIVE_FILES = 2000
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap


class UnsafeArchiveError(ValueError):
    """Raised when a ZIP archive fails security checks (Zip-Slip, symlink, zip-bomb)."""


@dataclass
class HashCheckResult:
    relative_path: str
    expected_sha256: str
    actual_sha256: Optional[str]
    status: str  # "matched", "mismatch", "missing"


@dataclass
class DependencyCheckResult:
    checked_modules: List[str] = field(default_factory=list)
    satisfied: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)


@dataclass
class BundleImportReport:
    bundle_path: str
    dry_run: bool
    extracted_file_count: int = 0
    manifest_found: Optional[str] = None
    hash_checks: List[HashCheckResult] = field(default_factory=list)
    v4_sha256_status: str = "not_present"  # matched, mismatch, not_present
    missing_expected_assets: List[str] = field(default_factory=list)
    staged_files: Dict[str, str] = field(default_factory=dict)
    benchmark_csvs: List[str] = field(default_factory=list)
    demo_images: List[str] = field(default_factory=list)
    reference_outputs: List[str] = field(default_factory=list)
    dependency_check: DependencyCheckResult = field(default_factory=DependencyCheckResult)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bundle_path": self.bundle_path,
            "dry_run": self.dry_run,
            "ok": self.ok,
            "extracted_file_count": self.extracted_file_count,
            "manifest_found": self.manifest_found,
            "v4_sha256_status": self.v4_sha256_status,
            "missing_expected_assets": self.missing_expected_assets,
            "hash_checks": [
                {
                    "relative_path": h.relative_path,
                    "expected_sha256": h.expected_sha256,
                    "actual_sha256": h.actual_sha256,
                    "status": h.status,
                }
                for h in self.hash_checks
            ],
            "staged_files": self.staged_files,
            "benchmark_csvs": self.benchmark_csvs,
            "demo_images": self.demo_images,
            "reference_outputs": self.reference_outputs,
            "dependency_check": {
                "checked_modules": self.dependency_check.checked_modules,
                "satisfied": self.dependency_check.satisfied,
                "missing": self.dependency_check.missing,
            },
            "warnings": self.warnings,
            "errors": self.errors,
        }


def _is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_files: int = MAX_ARCHIVE_FILES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> List[Path]:
    """Safely extract a ZIP archive preventing Zip-Slip, symlinks, and zip bombs."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Bundle archive not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise UnsafeArchiveError(f"Not a valid ZIP archive: {zip_path}")

    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise UnsafeArchiveError(
                f"Archive contains {len(infos)} entries, exceeding safety limit of {max_files}."
            )

        total_size = 0
        for info in infos:
            name = info.filename
            if "\x00" in name:
                raise UnsafeArchiveError(f"Null byte in archive entry: {name!r}")
            if _is_symlink_zipinfo(info):
                raise UnsafeArchiveError(f"Symbolic links are not allowed in bundle: {name}")

            # Normalize Windows backslashes before checking traversal
            norm_parts = Path(name.replace("\\", "/")).parts
            if name.startswith(("/", "\\")) or (len(norm_parts) > 0 and ":" in norm_parts[0]):
                raise UnsafeArchiveError(f"Absolute path not allowed in bundle: {name}")
            if ".." in norm_parts:
                raise UnsafeArchiveError(f"Path traversal ('..') not allowed in bundle: {name}")

            target_path = (dest_root / Path(*norm_parts)).resolve()
            try:
                target_path.relative_to(dest_root)
            except ValueError as exc:
                raise UnsafeArchiveError(f"Entry escapes destination root: {name}") from exc

            if info.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            total_size += info.file_size
            if total_size > max_uncompressed_bytes:
                raise UnsafeArchiveError(
                    f"Uncompressed archive size exceeds limit ({max_uncompressed_bytes} bytes)."
                )

            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(target_path)

    return extracted


def _parse_manifest(manifest_path: Path) -> Dict[str, str]:
    """Parse flexible SHA256 manifest formats into {relative_path: sha256_hex}."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}

    if isinstance(raw, dict):
        entries = raw.get("files") or raw.get("assets") or raw.get("sha256")
        if isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(v, str):
                    mapping[k.replace("\\", "/")] = v.strip().lower()
                elif isinstance(v, dict) and "sha256" in v:
                    mapping[k.replace("\\", "/")] = str(v["sha256"]).strip().lower()
        elif isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict):
                    rel = item.get("path") or item.get("file") or item.get("filename") or item.get("asset_name")
                    digest = item.get("sha256")
                    if rel and digest:
                        mapping[str(rel).replace("\\", "/")] = str(digest).strip().lower()
        else:
            # Direct flat dict {"V4_best_z.pth": "<hex>", ...}
            for k, v in raw.items():
                if isinstance(v, str) and len(v.strip()) == 64:
                    mapping[k.replace("\\", "/")] = v.strip().lower()
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "sha256" in item:
                rel = item.get("path") or item.get("file") or item.get("filename")
                if rel:
                    mapping[str(rel).replace("\\", "/")] = str(item["sha256"]).strip().lower()

    return mapping


def check_python_dependencies(py_files: List[Path]) -> DependencyCheckResult:
    """Inspect AST imports of bundled Python files and verify third-party dependencies are installed."""
    stdlib_names: Set[str] = set(getattr(sys, "stdlib_module_names", set()))
    local_stems: Set[str] = {p.stem for p in py_files}
    discovered: Set[str] = set()
    checked_modules: List[str] = []

    for py_path in py_files:
        checked_modules.append(py_path.name)
        try:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    discovered.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                discovered.add(top)

    satisfied: List[str] = []
    missing: List[str] = []
    for pkg in sorted(discovered):
        if pkg in stdlib_names or pkg in local_stems or pkg in ("__future__", "core", "models", "algorithms"):
            continue
        if importlib.util.find_spec(pkg) is not None:
            satisfied.append(pkg)
        else:
            missing.append(pkg)

    return DependencyCheckResult(
        checked_modules=checked_modules,
        satisfied=satisfied,
        missing=missing,
    )


def _find_extracted_by_name(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None


def import_kaggle_bundle(
    zip_path: str | Path,
    project_root: Optional[Path] = None,
    strict_sha256: bool = True,
    dry_run: bool = False,
) -> BundleImportReport:
    """Validate and safely import a Kaggle ZIP deployment bundle into the workspace."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    zp = Path(zip_path).resolve()
    report = BundleImportReport(bundle_path=str(zp), dry_run=dry_run)

    with tempfile.TemporaryDirectory(prefix="kaggle_bundle_stage_") as tmp_str:
        stage_dir = Path(tmp_str)
        try:
            extracted = safe_extract_zip(zp, stage_dir)
        except Exception as exc:
            report.errors.append(f"Safe ZIP extraction failed: {exc}")
            return report

        report.extracted_file_count = len(extracted)

        # 1. Locate and verify manifest SHA256 hashes
        manifest_path: Optional[Path] = None
        for mf_name in MANIFEST_FILENAMES:
            found = _find_extracted_by_name(stage_dir, mf_name)
            if found is not None:
                manifest_path = found
                break

        if manifest_path is not None:
            report.manifest_found = str(manifest_path.relative_to(stage_dir))
            try:
                expected_hashes = _parse_manifest(manifest_path)
            except Exception as exc:
                report.errors.append(f"Failed to parse manifest {report.manifest_found}: {exc}")
                return report

            for rel_key, exp_sha in expected_hashes.items():
                candidate = stage_dir / rel_key
                if not candidate.exists():
                    # Try relative to manifest directory or basename lookup
                    alt = manifest_path.parent / rel_key
                    candidate = alt if alt.exists() else (_find_extracted_by_name(stage_dir, Path(rel_key).name) or candidate)
                if not candidate.exists():
                    report.hash_checks.append(HashCheckResult(rel_key, exp_sha, None, "missing"))
                    msg = f"Manifest file missing from archive: {rel_key}"
                    if strict_sha256:
                        report.errors.append(msg)
                    else:
                        report.warnings.append(msg)
                    continue
                actual = compute_sha256(candidate)
                if actual.lower() == exp_sha.lower():
                    report.hash_checks.append(HashCheckResult(rel_key, exp_sha, actual, "matched"))
                else:
                    report.hash_checks.append(HashCheckResult(rel_key, exp_sha, actual, "mismatch"))
                    msg = f"SHA256 mismatch for {rel_key}: expected {exp_sha[:12]}..., got {actual[:12]}..."
                    if strict_sha256:
                        report.errors.append(msg)
                    else:
                        report.warnings.append(msg)
        else:
            report.warnings.append(
                "No SHA256 manifest (manifest.json / asset_manifest.json) found in bundle."
            )

        # 2. Check V4_best_z.pth SHA256 explicitly if present
        v4_file = _find_extracted_by_name(stage_dir, "V4_best_z.pth")
        if v4_file is not None:
            actual_v4 = compute_sha256(v4_file)
            if actual_v4.lower() == EXPECTED_V4_SHA256:
                report.v4_sha256_status = "matched"
            else:
                report.v4_sha256_status = "mismatch"
                msg = (
                    f"V4_best_z.pth SHA256 mismatch: expected {EXPECTED_V4_SHA256[:12]}..., "
                    f"got {actual_v4[:12]}..."
                )
                if strict_sha256:
                    report.errors.append(msg)
                else:
                    report.warnings.append(msg)
        else:
            report.v4_sha256_status = "not_present"

        # 3. Audit presence of expected research bundle files
        for asset_name in REQUIRED_BUNDLE_COMPONENTS:
            if _find_extracted_by_name(stage_dir, asset_name) is None:
                report.missing_expected_assets.append(asset_name)
        if report.missing_expected_assets:
            report.warnings.append(
                f"Bundle is partial; missing expected assets: {', '.join(report.missing_expected_assets)}"
            )

        # 4. Dependency check on all Python files in the bundle
        py_files = sorted(p for p in extracted if p.suffix.lower() == ".py")
        report.dependency_check = check_python_dependencies(py_files)
        if report.dependency_check.missing:
            report.warnings.append(
                f"Missing Python dependencies required by bundled scripts: {', '.join(report.dependency_check.missing)}"
            )

        # Abort staging if strict validation failed or dry_run requested
        if report.errors or dry_run:
            return report

        # 5. Stage validated assets into clean workspace destinations (never touching V6 plugins)
        bundle_root = root / "research" / "imported_bundle"
        code_dir = bundle_root / "code"
        cfg_dir = bundle_root / "configs"
        bench_dir = bundle_root / "benchmarks"
        ref_dir = bundle_root / "reference_outputs"
        auth_same_dir = root / "algorithms" / "authoritative"
        ckpt_dir = root / "models" / "checkpoints"
        demo_dir = root / "samples" / "imported_demo"

        def _stage(src: Path, dst: Path, key: str) -> None:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            report.staged_files[key] = str(dst.relative_to(root))

        if v4_file is not None:
            _stage(v4_file, ckpt_dir / "V4_best_z.pth", "V4_best_z.pth")

        for py_path in py_files:
            if py_path.name in ("same_enhancement.py", "same_v21.py"):
                _stage(py_path, auth_same_dir / py_path.name, py_path.name)
            else:
                _stage(py_path, code_dir / py_path.name, py_path.name)

        for f in extracted:
            rel_parts_lower = [part.lower() for part in f.relative_to(stage_dir).parts]
            suffix = f.suffix.lower()

            if suffix == ".csv":
                dst = bench_dir / f.name
                _stage(f, dst, f"benchmark:{f.name}")
                report.benchmark_csvs.append(str(dst.relative_to(root)))
            elif suffix == ".json":
                dst = cfg_dir / f.name
                _stage(f, dst, f"config:{f.name}")
            elif suffix in IMAGE_EXTENSIONS:
                if any(k in rel_parts_lower for k in ("reference_outputs", "reference_inference", "ref_outputs")):
                    # Preserve subfolder structure under reference_outputs
                    idx = next(
                        i
                        for i, p in enumerate(rel_parts_lower)
                        if p in ("reference_outputs", "reference_inference", "ref_outputs")
                    )
                    sub_rel = Path(*f.relative_to(stage_dir).parts[idx + 1 :])
                    dst = ref_dir / sub_rel
                    _stage(f, dst, f"reference:{sub_rel}")
                    report.reference_outputs.append(str(dst.relative_to(root)))
                elif any(k in rel_parts_lower for k in ("demo_images", "paired_demo", "demo", "samples", "low", "gt", "high")):
                    sub_rel = f.relative_to(stage_dir)
                    dst = demo_dir / sub_rel
                    _stage(f, dst, f"demo:{sub_rel}")
                    report.demo_images.append(str(dst.relative_to(root)))

        # Write audit receipt
        receipt_path = bundle_root / "import_receipt.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report
