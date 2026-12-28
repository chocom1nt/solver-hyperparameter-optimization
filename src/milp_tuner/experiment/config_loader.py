"""Load YAML experiment configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(yaml_path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping without rewriting its relative paths.

    Path resolution is deliberately owned by the component that consumes each
    path, so the same configuration can be run from a project checkout or CI.
    """
    config_path = Path(yaml_path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ValueError("YAML configuration root must be a mapping")
    return config
