"""Phase 14 — Build & Verify all 5 Official GitHub Release Assets for RetinexSAME V6."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\RetinexSAME_Releases\v6.0.0")
DEP_ARCHIVE = Path(r"C:\Users\Admin\.gemini\antigravity\brain\e2182c14-6979-44cd-9e3b-5b3b602d4af9\scratch\v6_archives\deployment")
HIST_BACKUP_DIR = Path(r"C:\Users\Admin\Downloads\RetinexSAME\Training Backup Soucre")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_all() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1. RetinexSAME_V6_Release.zip
    rel_zip = OUT_DIR / "RetinexSAME_V6_Release.zip"
    rel_manifest = {}
    include_roots = [
        "app", "core", "models", "algorithms", "configs", "samples",
        "scripts", "tests", "research/final_benchmark", "research/manifests", "research/audit",
    ]
    include_files = [
        "README.md", "requirements.txt", "run_windows.bat", "check_environment.py",
        "verify_assets.py", "THIRD_PARTY_LICENSES.md", "CHANGELOG.md",
        "docs/OFFLINE_DEPLOYMENT.md", "docs/TROUBLESHOOTING.md", "docs/FINAL_DEMO_GUIDE.md",
        "docs/ASSET_INTEGRITY_FINAL.md", "docs/SCIENTIFIC_VERIFICATION.md",
        "docs/KAGGLE_REPRODUCIBILITY_REPORT.md", "docs/FINAL_READINESS_REPORT.md",
    ]
    with zipfile.ZipFile(rel_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        added = set()
        for f_rel in include_files:
            p = REPO / f_rel
            if p.exists() and f_rel not in added:
                data = p.read_bytes()
                zf.writestr(f_rel, data)
                rel_manifest[f_rel] = {"size": len(data), "sha256": sha256_bytes(data)}
                added.add(f_rel)
        for r_rel in include_roots:
            base = REPO / r_rel
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(REPO).as_posix()
                if "__pycache__" in rel or rel.endswith(".pyc") or "comparison_" in p.name or rel in added:
                    continue
                data = p.read_bytes()
                zf.writestr(rel, data)
                rel_manifest[rel] = {"size": len(data), "sha256": sha256_bytes(data)}
                added.add(rel)
        zf.writestr("RELEASE_MANIFEST.json", json.dumps(rel_manifest, indent=2))
    results["RetinexSAME_V6_Release.zip"] = {"path": str(rel_zip), "size": rel_zip.stat().st_size, "files": len(rel_manifest), "sha256": sha256_file(rel_zip)}

    # 2. RetinexSAME_V6_Checkpoints.zip
    ckpt_zip = OUT_DIR / "RetinexSAME_V6_Checkpoints.zip"
    ckpt_manifest = {}
    ckpt_files = [
        "models/checkpoints/V4_best_z.pth",
        "models/checkpoints/B_iter_500.pt",
        "models/checkpoints/C_iter_500.pt",
        "models/checkpoints/D_iter_500.pt",
        "models/checkpoints/E_iter_250.pt",
        "configs/v6_frozen/V4_pilot.json",
        "configs/v6_frozen/D04_config.json",
        "configs/v6_frozen/pilot_configurations.json",
        "configs/v6_asset_registry.json",
        "models/RETINEXFORMER_LICENSE.txt",
    ]
    ckpt_readme = (
        "# RetinexSAME V6 Frozen Checkpoints\n\n"
        "Extract this archive directly into the root of the `RetinexSAME` repository.\n"
        "All paths (`models/checkpoints/...` and `configs/v6_frozen/...`) are loader-compatible.\n"
        "Run `python verify_assets.py` after extraction to verify all SHA256 checksums.\n"
    ).encode("utf-8")
    with zipfile.ZipFile(ckpt_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ckpt_files:
            p = REPO / rel
            assert p.exists(), f"Missing checkpoint asset: {p}"
            data = p.read_bytes()
            zf.writestr(rel, data)
            ckpt_manifest[rel] = {"size": len(data), "sha256": sha256_bytes(data)}
        zf.writestr("CHECKPOINTS_README.md", ckpt_readme)
        zf.writestr("CHECKPOINTS_MANIFEST.json", json.dumps(ckpt_manifest, indent=2))
    results["RetinexSAME_V6_Checkpoints.zip"] = {"path": str(ckpt_zip), "size": ckpt_zip.stat().st_size, "files": len(ckpt_manifest), "sha256": sha256_file(ckpt_zip)}

    # 3. RetinexSAME_Research_Checkpoints.zip (Historical V1-V6 group checkpoints + configs)
    res_ckpt_zip = OUT_DIR / "RetinexSAME_Research_Checkpoints.zip"
    res_manifest = {}
    with zipfile.ZipFile(res_ckpt_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Include V4 + all V6 pilot checkpoints (A/B/C/D/E + shared init) from deployment archive
        if DEP_ARCHIVE.exists():
            for rel_pat in [
                "V4/V4_best_z.pth", "V4/V4_pilot.json",
                "Fusion/pilots/shared_iter_000.pt",
                "Fusion/pilots/A_iter_250.pt", "Fusion/pilots/A_iter_500.pt",
                "Fusion/pilots/B_iter_250.pt", "Fusion/pilots/B_iter_500.pt",
                "Fusion/pilots/C_iter_250.pt", "Fusion/pilots/C_iter_500.pt",
                "Fusion/pilots/pilot_configs.json",
                "Fusion/Score_Aligned/pilots/D_iter_250.pt", "Fusion/Score_Aligned/pilots/D_iter_500.pt",
                "Fusion/Score_Aligned/pilots/E_iter_250.pt", "Fusion/Score_Aligned/pilots/E_iter_500.pt",
                "Fusion/Score_Aligned/pilot_configurations.json",
            ]:
                p = DEP_ARCHIVE / rel_pat
                if p.exists():
                    arc_name = f"V4_V6/{rel_pat}"
                    data = p.read_bytes()
                    zf.writestr(arc_name, data)
                    res_manifest[arc_name] = {"size": len(data), "sha256": sha256_bytes(data), "source": "Final_Deployment_Assets"}
        # Extract only checkpoint & config files (.pth/.pt/.json) from local historical V1-V3 backups
        for hist_name in ["V1_LOLv2_Real.zip", "V2_LOLv2_Real_Final.zip", "V3_LOLv2_Real_Checkpoint.zip"]:
            hp = HIST_BACKUP_DIR / hist_name
            if hp.exists():
                stage = hist_name.split("_")[0]
                with zipfile.ZipFile(hp, "r") as hzf:
                    for info in hzf.infolist():
                        if info.is_dir():
                            continue
                        low = info.filename.lower()
                        if low.endswith((".pth", ".pt", ".json", ".yml", ".yaml")):
                            data = hzf.read(info.filename)
                            arc_name = f"{stage}/{Path(info.filename).name}"
                            if arc_name not in res_manifest:
                                zf.writestr(arc_name, data)
                                res_manifest[arc_name] = {"size": len(data), "sha256": sha256_bytes(data), "source": hist_name}
        zf.writestr("RESEARCH_CHECKPOINTS_MANIFEST.json", json.dumps(res_manifest, indent=2))
    results["RetinexSAME_Research_Checkpoints.zip"] = {"path": str(res_ckpt_zip), "size": res_ckpt_zip.stat().st_size, "files": len(res_manifest), "sha256": sha256_file(res_ckpt_zip)}

    # 4. RetinexSAME_V6_Research_Evidence.zip
    ev_zip = OUT_DIR / "RetinexSAME_V6_Research_Evidence.zip"
    ev_manifest = {}
    with zipfile.ZipFile(ev_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r_rel in ["research", "docs", "configs/v6_asset_registry.json", "configs/metrics_reference.json", "configs/v6_frozen"]:
            base = REPO / r_rel
            if not base.exists():
                continue
            files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
            for p in files:
                rel = p.relative_to(REPO).as_posix()
                if "comparison_" in p.name:
                    continue
                data = p.read_bytes()
                zf.writestr(rel, data)
                ev_manifest[rel] = {"size": len(data), "sha256": sha256_bytes(data)}
        zf.writestr("EVIDENCE_MANIFEST.json", json.dumps(ev_manifest, indent=2))
    results["RetinexSAME_V6_Research_Evidence.zip"] = {"path": str(ev_zip), "size": ev_zip.stat().st_size, "files": len(ev_manifest), "sha256": sha256_file(ev_zip)}

    # 5. SHA256SUMS.txt
    sums_lines = [f"{meta['sha256']}  {name}" for name, meta in results.items()]
    sums_path = OUT_DIR / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    results["SHA256SUMS.txt"] = {"path": str(sums_path), "size": sums_path.stat().st_size, "files": 1, "sha256": sha256_file(sums_path)}

    # Verify ZIP integrity & clean-directory extraction + demo inference test
    for name in ["RetinexSAME_V6_Release.zip", "RetinexSAME_V6_Checkpoints.zip", "RetinexSAME_Research_Checkpoints.zip", "RetinexSAME_V6_Research_Evidence.zip"]:
        with zipfile.ZipFile(OUT_DIR / name, "r") as zf:
            assert zf.testzip() is None, f"Corrupt ZIP: {name}"

    with tempfile.TemporaryDirectory(prefix="retinexsame_clean_test_") as td:
        td_p = Path(td)
        with zipfile.ZipFile(rel_zip, "r") as zf:
            zf.extractall(td_p)
        env = dict(__import__("os").environ)
        env["PYTHONPATH"] = str(td_p)
        r1 = subprocess.run([sys.executable, str(td_p / "verify_assets.py")], cwd=td_p, env=env, capture_output=True, text=True)
        assert r1.returncode == 0, f"Clean extract verify_assets failed:\n{r1.stdout}\n{r1.stderr}"
        r2 = subprocess.run(
            [sys.executable, "-c", "from pathlib import Path; from core.image_io import load_image_rgb_float; from core.v6_engine import V6InferenceEngine; e=V6InferenceEngine(Path('.')); img=load_image_rgb_float('samples/low/scene_01_low.png'); res=e.run_method('M05', img, device_preference='cpu'); print('CLEAN_DEMO_OK', res.output_u8.shape, round(res.metrics.z_reference, 4))"],
            cwd=td_p, env=env, capture_output=True, text=True,
        )
        assert r2.returncode == 0 and "CLEAN_DEMO_OK" in r2.stdout, f"Clean demo failed:\n{r2.stdout}\n{r2.stderr}"
        print("CLEAN EXTRACT & DEMO VERIFICATION:", r2.stdout.strip())

    (OUT_DIR / "RELEASE_SUMMARY.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, meta in results.items():
        print(f"ASSET OK: {name:38s} | {meta['size']:11,d} B | {meta['files']:3d} files | {meta['sha256']}")
    return results


if __name__ == "__main__":
    build_all()
