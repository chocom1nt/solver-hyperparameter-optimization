"""Export the SCIP parameter catalogue available in the active PySCIPOpt install."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> int:
    from milp_tuner.solvers.scip_parameter_catalog import (
        KNOWN_CATEGORIES,
        export_scip_parameter_catalog,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=sorted(KNOWN_CATEGORIES),
        default=None,
        help="SCIP namespaces to export; by default the full catalogue is exported",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/scip_parameter_catalog.csv"),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("data/processed/scip_parameter_catalog.json"),
    )
    args = parser.parse_args()

    def rooted(path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    try:
        rows = export_scip_parameter_catalog(
            csv_path=rooted(args.csv),
            json_path=rooted(args.json),
            categories=args.categories,
        )
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"ERROR: {type(exc).__name__}: {exc}\n")

    counts: dict[str, int] = {}
    for row in rows:
        key = row["category"]
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({
        "parameters": len(rows),
        "categories": counts,
        "csv": str(rooted(args.csv)),
        "json": str(rooted(args.json)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
