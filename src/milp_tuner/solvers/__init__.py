"""Solver adapters with lazy imports for optional native libraries."""

from .base_solver import BaseSolver

__all__ = ["BaseSolver", "ScipSolver", "HighsSolver"]


def __getattr__(name: str):
    if name == "ScipSolver":
        from .scip_solver import ScipSolver
        return ScipSolver
    if name == "HighsSolver":
        from .highs_solver import HighsSolver
        return HighsSolver
    raise AttributeError(name)
