"""Factory for configured solver adapters."""

from __future__ import annotations

from typing import Any


def create_solver(name: str, **kwargs: Any):
    normalized = name.strip().lower()
    if normalized == "scip":
        from .scip_solver import ScipSolver
        return ScipSolver(**kwargs)
    if normalized in {"highs", "highs-mip"}:
        from .highs_solver import HighsSolver
        return HighsSolver(**kwargs)
    raise ValueError(f"Unsupported solver: {name!r}. Available solvers: scip, highs")
