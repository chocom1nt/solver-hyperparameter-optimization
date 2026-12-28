"""Utilities for discovering the SCIP parameters available in this install.

SCIP's parameter tree is version-dependent.  Rather than shipping a hard-coded
list that can become stale, this module asks PySCIPOpt for the parameter map of
a fresh model and classifies names by their first path component.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .scip_solver import ScipSolver

# The groups mirror the terminology used in the coursework. Unknown SCIP
# namespaces remain visible under their own name and are not discarded.
KNOWN_CATEGORIES = {
    "presolving": "Presolving",
    "branching": "Branching",
    "heuristics": "Heuristics",
    "separating": "Cut generation",
    "conflict": "Conflict analysis",
    "constraints": "Constraint handlers",
    "lp": "LP solving",
    "parallel": "Parallelization",
    "limits": "Limits",
    "misc": "Miscellaneous",
    "display": "Display",
    "reading": "Input and reading",
    "write": "Output and writing",
    "timing": "Timing",
    "memory": "Memory management",
}


def _python_type(value: Any) -> str:
    """Return a stable, readable type label (bool before int)."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str/enum"
    if value is None:
        return "unknown"
    return type(value).__name__


def classify_parameter(name: str) -> tuple[str, str]:
    """Return ``(category_key, display_label)`` for a SCIP parameter path."""
    normalized = str(name).strip()
    category = normalized.split("/", maxsplit=1)[0] if normalized else "unknown"
    label = KNOWN_CATEGORIES.get(category, f"Other: {category}")
    return category, label


def build_parameter_catalog(parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a PySCIPOpt ``Model.getParams()`` mapping into sorted rows."""
    if not isinstance(parameters, dict):
        raise TypeError("SCIP parameter catalogue must be a mapping")

    rows: list[dict[str, Any]] = []
    for name, value in parameters.items():
        category, category_label = classify_parameter(name)
        rows.append(
            {
                "name": str(name),
                "category": category,
                "category_label": category_label,
                "subcategory": "/".join(str(name).split("/")[1:-1]),
                "python_type": _python_type(value),
                "default_value": value,
            }
        )
    return sorted(rows, key=lambda row: (row["category"], row["name"]))


def get_scip_parameter_catalog(
    *, model_factory: Callable[[], Any] | None = None
) -> list[dict[str, Any]]:
    """Discover parameters from a fresh SCIP model.

    ``model_factory`` is injectable for tests. The model's initial parameter
    values are recorded as defaults; SCIP itself remains the source of truth.
    """
    factory = model_factory or ScipSolver._create_model
    model = factory()
    try:
        hide_output = getattr(model, "hideOutput", None)
        if hide_output is not None:
            hide_output()
        params = model.getParams()
        return build_parameter_catalog(params)
    finally:
        # PySCIPOpt models own native memory. Free it explicitly when possible.
        free = getattr(model, "freeProb", None)
        if free is not None:
            try:
                free()
            except Exception:
                pass


def _filter_rows(
    rows: list[dict[str, Any]], categories: Iterable[str] | None
) -> list[dict[str, Any]]:
    if categories is None:
        return rows
    selected = {str(category).strip().lower() for category in categories}
    return [row for row in rows if row["category"].lower() in selected]


def export_scip_parameter_catalog(
    *,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    categories: Iterable[str] | None = None,
    model_factory: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    """Discover SCIP parameters and optionally export CSV/JSON files."""
    rows = _filter_rows(get_scip_parameter_catalog(model_factory=model_factory), categories)
    if not rows:
        raise ValueError("No SCIP parameters matched the requested categories")

    if csv_path is not None:
        target = Path(csv_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        columns = ["name", "category", "category_label", "subcategory", "python_type", "default_value"]
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    if json_path is not None:
        target = Path(json_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    return rows
