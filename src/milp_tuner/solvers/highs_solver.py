"""HiGHS adapter implemented through the official ``highspy`` Python API.

The adapter uses the same normalized result schema as SCIP. HiGHS option names
are passed through unchanged (for example ``mip_max_nodes`` and ``presolve``).
"""

from __future__ import annotations

import gzip
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

try:  # Keep the rest of the package importable without optional HiGHS wheels.
    import highspy
except ImportError:  # pragma: no cover - depends on the local environment
    highspy = None  # type: ignore[assignment]

from .base_solver import BaseSolver

logger = logging.getLogger(__name__)


class HighsParameterError(ValueError):
    """Raised when HiGHS rejects one or more requested options."""

    def __init__(self, errors: dict[str, str]):
        self.errors = dict(errors)
        details = "; ".join(f"{key}: {value}" for key, value in errors.items())
        super().__init__(f"Failed to apply {len(errors)} HiGHS option(s): {details}")


class HighsSolver(BaseSolver):
    """MILP solver wrapper backed by one fresh ``highspy.Highs`` per call.

    Args:
        strict_parameters: Abort a run when HiGHS rejects an option.
        quiet: Disable HiGHS terminal output.
        threads: Fixed number of HiGHS threads. It is an experiment condition,
            not an optimizable parameter.
    """

    def __init__(
        self,
        strict_parameters: bool = True,
        quiet: bool = True,
    ) -> None:
        self.strict_parameters = strict_parameters
        self.quiet = quiet

    @staticmethod
    def _create_model() -> Any:
        if highspy is None:
            raise ImportError(
                "highspy is not installed. Install the project dependencies "
                "with `pip install -r requirements.txt`."
            )
        return highspy.Highs()

    @staticmethod
    def _unpack_if_needed(problem_path: str | Path):
        path = Path(problem_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MPS instance does not exist: {path}")
        if path.name.lower().endswith(".mps.gz") or path.suffix.lower() == ".gz":
            temp_dir = tempfile.TemporaryDirectory(prefix="milp_highs_mps_")
            unpacked = Path(temp_dir.name) / path.name[:-3]
            try:
                with gzip.open(path, "rb") as source, unpacked.open("wb") as target:
                    shutil.copyfileobj(source, target)
            except Exception:
                temp_dir.cleanup()
                raise
            return temp_dir, str(unpacked)
        return None, str(path)

    @staticmethod
    def _return_status_name(status: Any) -> str:
        name = getattr(status, "name", None)
        return str(name if name is not None else status).upper()

    @classmethod
    def _is_error_status(cls, status: Any) -> bool:
        return "ERROR" in cls._return_status_name(status)

    def _set_options(
        self,
        model: Any,
        params: dict[str, Any],
    ) -> dict[str, str]:
        errors: dict[str, str] = {}
        for raw_name, value in params.items():
            if value is None:
                continue
            name = str(raw_name).strip()
            if not name:
                errors[str(raw_name)] = "Option name cannot be empty"
                continue
            try:
                if name.lower() in {"threads", "time_limit", "random_seed"}:
                    raise ValueError(
                        f"{name} is controlled by the experiment protocol, "
                        "not by the hyperparameter search space"
                    )
                status = model.setOptionValue(name, value)
                if self._is_error_status(status):
                    raise ValueError(f"HiGHS returned {self._return_status_name(status)}")
                logger.debug("Set HiGHS option %s=%r", name, value)
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                logger.warning("Could not set HiGHS option %s=%r: %s", name, value, exc)

        if errors and self.strict_parameters:
            raise HighsParameterError(errors)
        return errors

    @staticmethod
    def _status_string(model: Any) -> tuple[str, str]:
        raw_status = model.getModelStatus()
        stringify = getattr(model, "modelStatusToString", None)
        if stringify is not None:
            raw_text = str(stringify(raw_status))
        else:  # pragma: no cover - compatibility with older highspy builds
            raw_text = str(getattr(raw_status, "name", raw_status))
        text = raw_text.strip().upper().replace("_", " ").replace("-", " ")
        compact = " ".join(text.split())

        if "OPTIMAL" in compact:
            normalized = "OPTIMAL"
        elif "UNBOUNDED OR INFEASIBLE" in compact:
            normalized = "UNBOUNDED_OR_INFEASIBLE"
        elif "INFEASIBLE" in compact:
            normalized = "INFEASIBLE"
        elif "UNBOUNDED" in compact:
            normalized = "UNBOUNDED"
        elif "TIME LIMIT" in compact:
            normalized = "TIMELIMIT"
        elif "ITERATION LIMIT" in compact:
            normalized = "ITERATIONLIMIT"
        elif "SOLUTION LIMIT" in compact:
            normalized = "SOLUTIONLIMIT"
        elif "OBJECTIVE BOUND" in compact or "OBJECTIVE TARGET" in compact:
            normalized = "OBJECTIVELIMIT"
        elif "MEMORY LIMIT" in compact:
            normalized = "MEMLIMIT"
        elif "INTERRUPT" in compact:
            normalized = "INTERRUPTED"
        elif "MODEL EMPTY" in compact:
            normalized = "MODEL_EMPTY"
        elif "NOT SET" in compact:
            normalized = "NOTSET"
        else:
            normalized = compact.replace(" ", "_") or "UNKNOWN"
        return normalized, raw_text

    @staticmethod
    def _safe_number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        # HiGHS represents infinities with a large finite sentinel (kHighsInf),
        # so math.isfinite alone is not sufficient to validate a bound.
        return number if math.isfinite(number) and abs(number) < 1e25 else None

    @staticmethod
    def _optional_attribute(source: Any, name: str) -> Any:
        try:
            return getattr(source, name)
        except Exception:
            return None

    @classmethod
    def _has_solution(cls, model: Any, info: Any) -> bool:
        solution = None
        try:
            solution = model.getSolution()
        except Exception:
            pass
        if solution is not None:
            value_valid = cls._optional_attribute(solution, "value_valid")
            if value_valid is not None:
                return bool(value_valid)
        primal_status = cls._optional_attribute(info, "primal_solution_status")
        if primal_status is not None:
            status_name = str(getattr(primal_status, "name", primal_status)).upper()
            if "FEASIBLE" in status_name:
                return True
            if status_name.isdigit():
                # HiGHS documents kSolutionStatusFeasible as enum value 2.
                return int(status_name) == 2
            return False
        return False

    @staticmethod
    def _positive_time_limit(value: Any) -> float | None:
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid time limit: {value!r}") from exc
        if not math.isfinite(result) or result <= 0:
            raise ValueError("Time limit must be a finite positive number of seconds")
        return result

    def solve(
        self,
        problem_path: str | Path,
        params: dict[str, Any] | None = None,
        time_limit: float | None = None,
        *,
        seed: int | None = None,
        memory_limit_mb: float | None = None,
        threads: int = 1,
    ) -> dict[str, Any]:
        """Solve one instance and return the common solver result schema."""
        params = dict(params or {})
        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        temp_dir = None
        effective_limit: float | None = None
        option_errors: dict[str, str] = {}
        applied_params: dict[str, Any] = {}
        model = None

        try:
            if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
                raise ValueError("threads must be a positive integer")
            if memory_limit_mb is not None:
                raise NotImplementedError(
                    "This HiGHS adapter does not enforce a memory limit; "
                    "use the same externally enforced limit for every solver."
                )
            if seed is not None and (
                isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            ):
                raise ValueError("seed must be a non-negative integer")
            forbidden = sorted(
                key for key in params
                if str(key).strip().lower() in {"time_limit", "threads", "random_seed"}
            )
            if forbidden:
                raise ValueError(
                    "Protocol-controlled HiGHS options cannot be tuned: "
                    + ", ".join(forbidden)
                )

            temp_dir, readable_path = self._unpack_if_needed(problem_path)
            model = self._create_model()

            fixed_options = {
                "output_flag": not self.quiet,
                "threads": threads,
            }
            if seed is not None:
                fixed_options["random_seed"] = seed
            for option_name, option_value in fixed_options.items():
                status = model.setOptionValue(option_name, option_value)
                if self._is_error_status(status):
                    raise RuntimeError(
                        f"Cannot set fixed HiGHS option {option_name}: "
                        f"{self._return_status_name(status)}"
                    )
                applied_params[option_name] = option_value

            effective_limit = self._positive_time_limit(time_limit)
            if effective_limit is not None:
                status = model.setOptionValue("time_limit", effective_limit)
                if self._is_error_status(status):
                    raise RuntimeError("HiGHS rejected the requested time_limit")
                applied_params["time_limit"] = effective_limit

            option_errors = self._set_options(model, params)
            applied_params.update({k: v for k, v in params.items() if v is not None})
            read_status = model.readModel(readable_path)
            if self._is_error_status(read_status):
                raise RuntimeError(
                    "HiGHS could not read MPS model: "
                    f"{self._return_status_name(read_status)}"
                )
            run_status = model.run()
            if self._is_error_status(run_status):
                raise RuntimeError(f"HiGHS run failed: {self._return_status_name(run_status)}")

            normalized_status, raw_status = self._status_string(model)
            status_map = {
                "OPTIMAL": "optimal",
                "INFEASIBLE": "infeasible",
                "UNBOUNDED": "unbounded",
                "UNBOUNDED_OR_INFEASIBLE": "inforunbd",
                "TIMELIMIT": "timelimit",
                "ITERATIONLIMIT": "iterationlimit",
                "SOLUTIONLIMIT": "solutionlimit",
                "OBJECTIVELIMIT": "objectivelimit",
                "MEMLIMIT": "memlimit",
                "INTERRUPTED": "interrupted",
                "MODEL_EMPTY": "optimal",
            }
            status = status_map.get(normalized_status, normalized_status.lower())
            info = model.getInfo()
            has_solution = self._has_solution(model, info)
            is_optimal = status == "optimal"
            is_proven = status in {"optimal", "infeasible", "unbounded", "inforunbd"}

            objective = None
            if has_solution:
                objective = self._safe_number(
                    self._optional_attribute(info, "objective_function_value")
                )
                if objective is None:
                    getter = getattr(model, "getObjectiveValue", None)
                    objective = self._safe_number(getter()) if callable(getter) else None

            primal_bound = objective
            dual_bound = self._safe_number(
                self._optional_attribute(info, "mip_dual_bound")
            )
            gap_value = self._safe_number(self._optional_attribute(info, "mip_gap"))
            node_count = self._optional_attribute(info, "mip_node_count")
            try:
                node_count = int(node_count) if node_count is not None else None
            except (TypeError, ValueError):
                node_count = None
            solving_time = self._optional_attribute(model, "getRunTime")
            if callable(solving_time):
                solving_time = solving_time()

            return {
                "status": status,
                "raw_status": raw_status,
                "is_optimal": bool(is_optimal),
                "is_proven": bool(is_proven),
                "has_solution": bool(has_solution),
                "solved": bool(is_optimal),
                "objective": objective,
                "primal_bound": primal_bound,
                "dual_bound": dual_bound,
                "gap": gap_value,
                "solve_time": self._safe_number(solving_time),
                "wall_time": time.perf_counter() - wall_started,
                "cpu_time": time.process_time() - cpu_started,
                "nodes": node_count,
                "solutions_count": None,
                "time_limit": effective_limit,
                "memory_limit_mb": None,
                "threads": threads,
                "seed": seed,
                "applied_params": applied_params,
                "parameter_errors": len(option_errors),
                "parameter_error_details": option_errors,
                "error": None,
            }
        except Exception as exc:
            if isinstance(exc, HighsParameterError):
                option_errors = exc.errors
            logger.exception("HiGHS failed on %s", problem_path)
            return {
                "status": "error",
                "raw_status": None,
                "is_optimal": False,
                "is_proven": False,
                "has_solution": False,
                "solved": False,
                "objective": None,
                "primal_bound": None,
                "dual_bound": None,
                "gap": None,
                "solve_time": None,
                "wall_time": time.perf_counter() - wall_started,
                "cpu_time": time.process_time() - cpu_started,
                "nodes": None,
                "solutions_count": None,
                "time_limit": effective_limit,
                "memory_limit_mb": memory_limit_mb,
                "threads": threads,
                "seed": seed,
                "applied_params": applied_params,
                "parameter_errors": len(option_errors),
                "parameter_error_details": option_errors,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()
            model = None
