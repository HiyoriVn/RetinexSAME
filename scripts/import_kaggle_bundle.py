"""CLI tool to validate, safely extract, and import a Kaggle ZIP deployment bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.bundle_importer import import_kaggle_bundle
from core.bundle_regression import run_bundle_regression


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and import a Kaggle Low-Light Enhancement ZIP deployment bundle."
    )
    parser.add_argument("bundle_zip", help="Path to the Kaggle deployment bundle (.zip)")
    parser.add_argument(
        "--allow-sha256-mismatch",
        action="store_true",
        help="Warn instead of failing on SHA256 mismatches (not recommended for defense).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate archive safety, manifest SHA256, and dependencies without staging files.",
    )
    parser.add_argument(
        "--run-regression",
        action="store_true",
        help="Run numerical regression against imported reference outputs and competition_metrics.py.",
    )
    args = parser.parse_args(argv)

    report = import_kaggle_bundle(
        zip_path=args.bundle_zip,
        project_root=PROJECT_ROOT,
        strict_sha256=not args.allow_sha256_mismatch,
        dry_run=args.dry_run,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))

    if not report.ok:
        print("\nBUNDLE IMPORT FAILED.", file=sys.stderr)
        return 1

    if args.run_regression and not args.dry_run:
        reg = run_bundle_regression(PROJECT_ROOT)
        print(f"\nRegression status: {reg.status}")
        for note in reg.notes:
            print(f"  - {note}")
        if reg.status == "FAILED":
            return 2

    print("\nBUNDLE IMPORT COMPLETED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
