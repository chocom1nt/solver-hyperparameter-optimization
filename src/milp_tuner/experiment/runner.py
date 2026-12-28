"""Reproducible experiment runner for SCIP parameter configurations."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import platform
import random
import uuid
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

from milp_tuner.data.task_loader import select_tasks, task_name_from_path
from milp_tuner.experiment.result_writer import ResultWriter

logger = logging.getLogger(__name__)


def expand_param_grid(parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a mapping of candidate values into a Cartesian product."""
    if "limits/time" in parameters:
        raise ValueError(
            "limits/time must be a fixed evaluation budget, not a search parameter"
        )

    keys = list(parameters)
    choices = [
        value if isinstance(value, list) else [value]
        for value in parameters.values()
    ]
    if any(not values for values in choices):
        raise ValueError("Every parameter must have at least one candidate value")

    return [
        dict(zip(keys, values))
        for values in itertools.product(*choices)
    ] or [{}]


def _resolve_solver_class(class_name: str) -> type:
    package = import_module("milp_tuner.solvers")
    if not hasattr(package, class_name):
        raise ValueError(f"Solver class {class_name!r} not found in milp_tuner.solvers")
    return getattr(package, class_name)


def _task_seed(base_seed: int, task_name: str, repetition: int) -> int:
    """Derive stable seeds shared by all configurations for one task/repetition."""
    digest = hashlib.sha256(task_name.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big")
    return int((base_seed + offset + repetition) % (2**31 - 1))


def _package_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pyscipopt": _package_version("pyscipopt"),
        "optuna": _package_version("optuna"),
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
    }


class ExperimentRunner:
    """Run parameter configurations over a reproducible task selection."""

    def __init__(
        self,
        config: dict[str, Any],
        root_dir: str | None = None,
    ) -> None:
        self.config = config
        self.root_dir = Path(root_dir or Path.cwd()).resolve()
        tasks_config = config.get("tasks", {})
        if "source" not in tasks_config:
            raise ValueError("Config must contain tasks.source")

        self.tasks_source = self._resolve_path(tasks_config["source"])
        self.tasks_filter = tasks_config.get("filter")
        self.tasks_limit = tasks_config.get("limit")
        self.tasks_sample_seed = int(
            tasks_config.get("sample_seed", config.get("seed", 42))
        )
        self.tasks_selection = str(tasks_config.get("selection", "random"))
        split_file = tasks_config.get("split_file")
        self.tasks_split_file = self._resolve_path(split_file) if split_file else None

        solvers = config.get("solvers")
        if not isinstance(solvers, list) or not solvers:
            raise ValueError("Config must contain a non-empty 'solvers' list")
        self.solvers_config = solvers

        output_config = dict(config.get("output", {}))
        if not output_config.get("path"):
            raise ValueError("Config must contain output.path")
        output_config["path"] = str(self._resolve_path(output_config["path"]))
        parameter_keys = sorted(
            {
                key
                for solver_config in solvers
                for key in (solver_config.get("parameters") or {})
            }
        )
        self.writer = ResultWriter(output_config, parameter_keys)
        self.base_seed = int(config.get("seed", 42))
        self.experiment_id = str(
            config.get("experiment_id") or uuid.uuid4().hex[:12]
        )
        self.environment = _environment()

    def _resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.root_dir / candidate).resolve()

    def _select_tasks(self) -> list[str]:
        return select_tasks(
            str(self.tasks_source),
            self.tasks_filter,
            split_file=str(self.tasks_split_file) if self.tasks_split_file else None,
            limit=self.tasks_limit,
            sample_seed=self.tasks_sample_seed,
            selection=self.tasks_selection,
            strict_filters=bool(self.config.get("strict_filters", False)),
        )

    def run(
        self,
        *,
        method: str = "grid",
        max_configs: int | None = None,
    ) -> dict[str, Any]:
        """Execute the configured runs and persist each result immediately."""
        if method not in {"grid", "random"}:
            raise ValueError("method must be 'grid' or 'random'")
        if max_configs is not None and max_configs < 1:
            raise ValueError("max_configs must be positive")

        try:
            tasks = self._select_tasks()
            if not tasks:
                raise RuntimeError(
                    f"No tasks found after filtering in {self.tasks_source}"
                )
            logger.info(
                "Selected %d task(s) using '%s' selection from %s",
                len(tasks), self.tasks_selection, self.tasks_source,
            )
            logger.info("Task sample: %s", ", ".join(
                Path(task).name for task in tasks[:10]
            ))

            return self._run_tasks(
                tasks,
                method=method,
                max_configs=max_configs,
            )
        finally:
            self.writer.close()

    def _run_tasks(
        self,
        tasks: list[str],
        *,
        method: str,
        max_configs: int | None,
    ) -> dict[str, Any]:
        run_summaries: list[dict[str, Any]] = []
        evaluation_config = self.config.get("evaluation", {})

        for solver_config in self.solvers_config:
            solver_name = str(
                solver_config.get("name", solver_config.get("class", "solver"))
            )
            class_name = solver_config.get("class")
            if not class_name:
                raise ValueError(f"Solver {solver_name!r} has no class")

            parameter_grid = solver_config.get("parameters") or {}
            if not isinstance(parameter_grid, dict):
                raise ValueError("solver.parameters must be a mapping")
            combinations = expand_param_grid(parameter_grid)

            if max_configs is not None and len(combinations) > max_configs:
                if method == "random":
                    generator = random.Random(self.base_seed)
                    combinations = generator.sample(combinations, max_configs)
                else:
                    combinations = combinations[:max_configs]
            elif method == "random":
                random.Random(self.base_seed).shuffle(combinations)

            solver = _resolve_solver_class(class_name)()
            repetitions = max(1, int(solver_config.get("repetitions", 1)))
            time_limit = solver_config.get(
                "time_limit",
                evaluation_config.get("time_limit"),
            )
            planned_runs = len(tasks) * len(combinations) * repetitions
            if time_limit is not None:
                worst_case_seconds = planned_runs * float(time_limit)
                logger.info(
                    "Plan for %s: %d task(s) x %d configuration(s) x %d repeat(s) "
                    "= %d run(s); worst-case solver time %.1f h at %.1f s/run",
                    solver_name, len(tasks), len(combinations), repetitions,
                    planned_runs, worst_case_seconds / 3600.0, float(time_limit),
                )
            else:
                logger.info(
                    "Plan for %s: %d task(s) x %d configuration(s) x %d repeat(s) "
                    "= %d run(s); no per-instance time limit",
                    solver_name, len(tasks), len(combinations), repetitions,
                    planned_runs,
                )
            memory_limit = solver_config.get(
                "memory_limit_mb",
                evaluation_config.get("memory_limit_mb"),
            )
            threads = int(
                solver_config.get("threads", evaluation_config.get("threads", 1))
            )

            for task_path in tasks:
                task_name = task_name_from_path(task_path)
                for config_index, params in enumerate(combinations, start=1):
                    canonical = json.dumps(params, sort_keys=True, default=str)
                    config_hash = hashlib.sha256(
                        canonical.encode("utf-8")
                    ).hexdigest()

                    for repetition in range(repetitions):
                        seed = _task_seed(
                            self.base_seed,
                            task_name,
                            repetition,
                        )
                        run_id = uuid.uuid4().hex
                        result = self._solve_safely(
                            solver=solver,
                            task_path=task_path,
                            params=params,
                            time_limit=time_limit,
                            memory_limit_mb=memory_limit,
                            threads=threads,
                            seed=seed,
                        )
                        run_metadata = {
                            "experiment_id": self.experiment_id,
                            "run_id": run_id,
                            "config_hash": config_hash,
                            "seed": seed,
                            "repetition": repetition,
                            "time_limit": time_limit,
                            "memory_limit_mb": memory_limit,
                            "threads": threads,
                            "environment": self.environment,
                        }
                        self.writer.write_result(
                            task_name=task_name,
                            solver_name=solver_name,
                            params=params,
                            result=result,
                            run_metadata=run_metadata,
                        )
                        run_summaries.append(
                            {
                                "task_name": task_name,
                                "config_hash": config_hash,
                                "status": result.get("status"),
                                "solve_time": result.get("solve_time"),
                                "is_proven": result.get("is_proven"),
                                "error": result.get("error"),
                            }
                        )
                        logger.info(
                            "%s | %s | config %d/%d | repetition %d/%d | "
                            "status=%s | solve_time=%s",
                            task_name,
                            solver_name,
                            config_index,
                            len(combinations),
                            repetition + 1,
                            repetitions,
                            result.get("status"),
                            result.get("solve_time"),
                        )

        return {
            "experiment_id": self.experiment_id,
            "method": method,
            "tasks_count": len(tasks),
            "runs_count": len(run_summaries),
            "environment": self.environment,
            "results": run_summaries,
        }

    @staticmethod
    def _solve_safely(
        *,
        solver: BaseSolver,
        task_path: str,
        params: dict[str, Any],
        time_limit: float | None,
        memory_limit_mb: float | None,
        threads: int,
        seed: int,
    ) -> dict[str, Any]:
        try:
            return solver.solve(
                task_path,
                params,
                time_limit=time_limit,
                seed=seed,
                memory_limit_mb=memory_limit_mb,
                threads=threads,
            )
        except Exception as exc:
            logger.exception("Unexpected experiment error for %s", task_path)
            return {
                "status": "error",
                "is_optimal": False,
                "is_proven": False,
                "has_solution": False,
                "solved": False,
                "objective": None,
                "wall_time": None,
                "solve_time": None,
                "error": f"{type(exc).__name__}: {exc}",
                "seed": seed,
                "time_limit": time_limit,
                "memory_limit_mb": memory_limit_mb,
                "threads": threads,
                "applied_params": {},
                "parameter_errors": 0,
            }
