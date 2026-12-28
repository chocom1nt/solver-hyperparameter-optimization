"""Strict SCIP wrapper using PySCIPOpt."""

from __future__ import annotations

import gzip
import logging
import math
import os
import shutil
import tempfile
import time
from typing import Any

try:
    from pyscipopt import Model
except ImportError as exc:  # Keep non-solver modules importable without SCIP.
    Model = None  # type: ignore[assignment,misc]
    _PYSCIPOPT_IMPORT_ERROR = exc
else:
    _PYSCIPOPT_IMPORT_ERROR = None

from milp_tuner.solvers.base_solver import BaseSolver

logger = logging.getLogger(__name__)

# * A proven terminal status is different from finding an incumbent.
_PROVEN_STATUSES = {"optimal", "infeasible", "unbounded", "inforunbd"}
_RESERVED_PARAMETERS = {
    "limits/time",
    "limits/memory",
    "parallel/maxnthreads",
    "parallel/minnthreads",
    "randomization/randomseedshift",
}


class ScipSolver(BaseSolver):
    """Solve MPS instances through PySCIPOpt and return normalized statistics."""

    def __init__(self) -> None:
        self._parameter_errors = 0

    @staticmethod
    def _create_model() -> Any:
        ScipSolver._require_pyscipopt()
        return Model()

    @staticmethod
    def _require_pyscipopt() -> None:
        if Model is None:
            raise ImportError(
                "PySCIPOpt is required to solve MILP instances. Install it with "
                "`python -m pip install pyscipopt` in the active environment."
            ) from _PYSCIPOPT_IMPORT_ERROR

    @staticmethod
    def _resolve_param_name(key: str) -> str:
        """Validate a parameter name without rewriting SCIP's syntax."""
        name = str(key).strip()
        if not name:
            raise ValueError("SCIP parameter name cannot be empty")
        return name

    @staticmethod
    def _unpack_gz(problem_path: str) -> tuple[str, bool]:
        """Stream a compressed MPS file into a temporary uncompressed file."""
        if not problem_path.lower().endswith(".gz"):
            return problem_path, False

        file_descriptor, temporary_path = tempfile.mkstemp(suffix=".mps")
        os.close(file_descriptor)
        try:
            with gzip.open(problem_path, "rb") as source:
                with open(temporary_path, "wb") as target:
                    shutil.copyfileobj(source, target)
        except Exception:
            os.unlink(temporary_path)
            raise
        return temporary_path, True

    def _set_params(
        self,
        model: Any,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply parameters, read them back and fail on any invalid setting."""
        applied: dict[str, Any] = {}
        errors: list[str] = []

        for key, value in params.items():
            normalized_key = self._resolve_param_name(key)
            if normalized_key.lower() in _RESERVED_PARAMETERS:
                errors.append(
                    f"{normalized_key} is controlled by the experiment protocol, "
                    "not by the hyperparameter search space"
                )
                self._parameter_errors += 1
                continue
            if value is None:
                continue
            try:
                name = self._resolve_param_name(key)
                model.setParam(name, value)
                applied[name] = model.getParam(name)
            except Exception as exc:  # SCIP exception classes vary by version.
                self._parameter_errors += 1
                errors.append(
                    f"{key}={value!r}: {type(exc).__name__}: {exc}"
                )

        # ! Never continue an experiment with silently ignored parameters.
        if errors:
            details = "; ".join(errors)
            raise ValueError(f"Failed to apply SCIP parameter(s): {details}")

        return applied

    @staticmethod
    def _get_status_string(model: Any) -> str:
        """Return the solver status in lowercase for stable comparisons."""
        status = model.getStatus()
        return str(getattr(status, "name", status)).strip().lower()

    @staticmethod
    def _stat(
        model: Any,
        method: str,
        *,
        integer: bool = False,
    ) -> float | int | None:
        """Read a numeric SCIP statistic and normalize infinity sentinels."""
        try:
            value = float(getattr(model, method)())
            if not math.isfinite(value):
                return None

            is_infinity = getattr(model, "isInfinity", None)
            if callable(is_infinity):
                if is_infinity(value) or is_infinity(-value):
                    return None

            return int(value) if integer else value
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None

    @staticmethod
    def _validate_positive_number(value: float, name: str) -> float:
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return number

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
        """Solve one instance and return a stable, JSON-serializable record."""
        parameters = dict(params or {})
        started_at = time.perf_counter()
        cpu_started = time.process_time()
        self._parameter_errors = 0
        model = None
        temporary_path: str | None = None
        effective_time_limit = time_limit
        applied_params: dict[str, Any] = {}

        try:
            self._require_pyscipopt()
            if not os.path.isfile(problem_path):
                raise FileNotFoundError(problem_path)

            # ! Time is a resource budget, not a hyperparameter to optimize.
            forbidden = sorted(
                key for key in parameters
                if str(key).strip().lower() in _RESERVED_PARAMETERS
            )
            if forbidden:
                raise ValueError(
                    "Protocol-controlled SCIP parameter(s) cannot be tuned: "
                    + ", ".join(forbidden)
                )

            if effective_time_limit is not None:
                effective_time_limit = self._validate_positive_number(
                    effective_time_limit,
                    "time_limit",
                )
            if memory_limit_mb is not None:
                memory_limit_mb = self._validate_positive_number(
                    memory_limit_mb,
                    "memory_limit_mb",
                )
            if isinstance(threads, bool):
                raise ValueError("threads must be a positive integer")
            if float(threads) != int(threads) or int(threads) < 1:
                raise ValueError("threads must be a positive integer")
            threads = int(threads)

            if seed is not None:
                if isinstance(seed, bool) or float(seed) != int(seed) or int(seed) < 0:
                    raise ValueError("seed must be a non-negative integer")
                seed = int(seed)

            model = self._create_model()
            if effective_time_limit is not None:
                model.setParam("limits/time", effective_time_limit)
                applied_params["limits/time"] = model.getParam("limits/time")
            if memory_limit_mb is not None:
                model.setParam("limits/memory", memory_limit_mb)
                applied_params["limits/memory"] = model.getParam("limits/memory")

            model.setParam("parallel/maxnthreads", int(threads))
            applied_params["parallel/maxnthreads"] = model.getParam(
                "parallel/maxnthreads"
            )

            if seed is not None:
                model.setParam("randomization/randomseedshift", int(seed))
                applied_params["randomization/randomseedshift"] = model.getParam(
                    "randomization/randomseedshift"
                )

            applied_params.update(self._set_params(model, parameters))
            temporary_path, _ = self._unpack_gz(problem_path)
            model.readProblem(temporary_path)
            model.optimize()

            status = self._get_status_string(model)
            is_optimal = status == "optimal"
            is_proven = status in _PROVEN_STATUSES
            solution_count = self._stat(model, "getNSols", integer=True)

            try:
                best_solution = model.getBestSol()
            except (AttributeError, RuntimeError):
                best_solution = None

            has_solution = best_solution is not None or bool(
                solution_count and solution_count > 0
            )
            objective = None
            if has_solution:
                try:
                    candidate = float(model.getObjVal())
                    if math.isfinite(candidate):
                        objective = candidate
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass

            return {
                "status": status,
                "is_optimal": is_optimal,
                "is_proven": is_proven,
                "has_solution": has_solution,
                "solved": is_optimal,
                "objective": objective,
                "primal_bound": self._stat(model, "getPrimalbound"),
                "dual_bound": self._stat(model, "getDualbound"),
                "gap": self._stat(model, "getGap"),
                "solve_time": self._stat(model, "getSolvingTime"),
                "wall_time": time.perf_counter() - started_at,
                "cpu_time": time.process_time() - cpu_started,
                "nodes": self._stat(model, "getNNodes", integer=True),
                "solutions_count": solution_count,
                "time_limit": effective_time_limit,
                "memory_limit_mb": memory_limit_mb,
                "threads": int(threads),
                "seed": seed,
                "applied_params": applied_params,
                "parameter_errors": self._parameter_errors,
                "error": None,
            }
        except Exception as exc:
            logger.exception("SCIP run failed for %s", problem_path)
            return {
                "status": "error",
                "is_optimal": False,
                "is_proven": False,
                "has_solution": False,
                "solved": False,
                "objective": None,
                "primal_bound": None,
                "dual_bound": None,
                "gap": None,
                "solve_time": None,
                "wall_time": time.perf_counter() - started_at,
                "cpu_time": time.process_time() - cpu_started,
                "nodes": None,
                "solutions_count": None,
                "time_limit": effective_time_limit,
                "memory_limit_mb": memory_limit_mb,
                "threads": threads,
                "seed": seed,
                "applied_params": applied_params,
                "parameter_errors": self._parameter_errors,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if temporary_path and temporary_path != problem_path:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    logger.warning(
                        "Could not remove temporary MPS file %s",
                        temporary_path,
                    )

            if model is not None:
                try:
                    model.freeProb()
                except Exception:  # Do not hide the original solver result.
                    logger.debug("Failed to free SCIP problem", exc_info=True)
