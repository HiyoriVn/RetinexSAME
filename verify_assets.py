"""RetinexSAME Canonical Asset & SHA256 Verifier (Phase 07)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

ASSET_MAP = {
    "V4_best_z.pth": "models/checkpoints/V4_best_z.pth",
    "B_iter_500.pt": "models/checkpoints/B_iter_500.pt",
    "C_iter_500.pt": "models/checkpoints/C_iter_500.pt",
    "D_iter_500.pt": "models/checkpoints/D_iter_500.pt",
    "E_iter_250.pt": "models/checkpoints/E_iter_250.pt",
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    reg_path = REPO_ROOT / "configs" / "v6_asset_registry.json"
    if not reg_path.exists():
        print(f"ERROR: Missing registry {reg_path}")
        return 1
    reg = json.loads(reg_path.read_text(encoding="utf-8"))

    ok_count = 0
    bad = []
    print("=== RetinexSAME Canonical Asset SHA256 Verification ===")
    for name, rel in ASSET_MAP.items():
        p = REPO_ROOT / rel
        exp = reg[name]["sha256"]
        if not p.exists():
            print(f"  [MISSING]  {rel}")
            bad.append((name, "MISSING"))
            continue
        got = sha256_file(p)
        if got.lower() == exp.lower():
            print(f"  [OK]       {rel:48s} {p.stat().st_size:9d} B  {got[:16]}...")
            ok_count += 1
        else:
            print(f"  [MISMATCH] {rel}: expected {exp[:16]} != got {got[:16]}")
            bad.append((name, "SHA256_MISMATCH"))

    print(f"\nVerified: {ok_count}/{len(ASSET_MAP)} OK, {len(bad)} FAILED")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
