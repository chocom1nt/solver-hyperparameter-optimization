"""Abstract interface for MILP solver adapters."""

from __future__ import annotations

import abc
from typing import Any


class BaseSolver(abc.ABC):
    """Common interface implemented by concrete solver adapters."""

    @abc.abstractmethod
    def solve(
        self,
        problem_path: str,
        params: dict[str, Any] | None = None,
        time_limit: float | None = None,
        *,
        seed: int | None = None,
        memory_limit_mb: float | None = None,
        threads: int = 1,
    ) -> dict[str, Any]:
        """Solve one instance and return normalized status and statistics."""
