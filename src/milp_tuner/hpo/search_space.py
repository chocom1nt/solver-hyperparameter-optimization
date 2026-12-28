"""Validation and normalization of categorical SCIP search spaces."""

from __future__ import annotations

from typing import Any


def build_search_space(
    parameters: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Convert YAML parameter choices to Optuna categorical definitions.

    The computational budget (``limits/time``) is configured separately as a
    fixed evaluation resource limit and must not be optimized.
    """
    search_space: dict[str, dict[str, Any]] = {}

    for key, value in parameters.items():
        if key == "limits/time":
            raise ValueError(
                "Do not optimize 'limits/time'; use a fixed evaluation.time_limit"
            )

        choices = value if isinstance(value, list) else [value]
        if not choices:
            raise ValueError(
                f"Search parameter {key!r} has no candidate values"
            )

        # * Preserve candidate order while removing duplicate values.
        unique_choices = []
        for choice in choices:
            if choice not in unique_choices:
                unique_choices.append(choice)

        search_space[str(key)] = {
            "type": "categorical",
            "choices": unique_choices,
        }

    return search_space
