"""Public metadata extraction API for MPS instances."""

from __future__ import annotations

from pathlib import Path

from milp_tuner.data.mps_parser import parse_mps_metadata


def extract_metadata(mps_file: str) -> dict:
    """Extract pre-solve structural features from an MPS or MPS.GZ file."""
    path = Path(mps_file)
    if not path.is_file():
        raise FileNotFoundError(path)
    return parse_mps_metadata(path)
