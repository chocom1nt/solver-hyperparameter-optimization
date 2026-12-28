"""Validate MIPLIB files, extract structural features and create data splits."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from milp_tuner.data.dataset_manager import prepare_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/metadata/miplib2017_benchmark_v2.test",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "data/processed/features.csv",
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "data/processed/inventory.csv",
    )
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument(
        "--family-csv",
        type=Path,
        default=None,
        help="Optional CSV with name,family labels",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow missing manifest instances",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    report = prepare_dataset(
        args.data_dir,
        manifest_path=args.manifest if args.manifest.exists() else None,
        features_path=args.features,
        inventory_path=args.inventory,
        split_dir=args.splits_dir,
        family_csv=args.family_csv,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    missing = report["validation"].get("missing_instances", [])
    if missing and not args.allow_partial:
        raise SystemExit(
            f"Dataset is incomplete: {len(missing)} manifest instances are missing. "
            "Use --allow-partial for a pilot run."
        )


if __name__ == "__main__":
    main()
