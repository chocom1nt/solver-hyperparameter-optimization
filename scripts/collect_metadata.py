"""Extract structural MPS features into a CSV file."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from milp_tuner.data.dataset_manager import extract_feature_table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/features.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/metadata/miplib2017_benchmark_v2.test",
    )
    parser.add_argument("--family-csv", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features = extract_feature_table(
        args.data_dir,
        existing_features=args.output if args.output.exists() else None,
        manifest_path=args.manifest if args.manifest.exists() else None,
        family_csv=(
            args.family_csv
            if args.family_csv and args.family_csv.exists()
            else None
        ),
    )
    features.to_csv(args.output, index=False)
    print(f"Saved {len(features)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
