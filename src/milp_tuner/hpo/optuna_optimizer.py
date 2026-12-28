"""Optuna-based tuning of SCIP parameters using a fixed PAR-10 budget."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import Any

import optuna

from milp_tuner.solvers.base_solver import BaseSolver

_PROVEN_STATUSES = {"optimal", "infeasible", "unbounded", "inforunbd"}


def par10_score(
    outputs: list[dict[str, Any]],
    time_limit: float,
) -> float:
    """Return mean PAR-10 over all evaluated instances."""
    if not outputs:
        raise ValueError("PAR-10 requires at least one solver output")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")

    penalty = 10.0 * float(time_limit)
    scores: list[float] = []
    for output in outputs:
        status = str(output.get("status", "")).strip().lower()
        is_proven = output.get("is_proven", status in _PROVEN_STATUSES)
        raw_time = output.get("solve_time", output.get("wall_time"))

        try:
            elapsed = float(raw_time)
        except (TypeError, ValueError):
            elapsed = penalty

        if not math.isfinite(elapsed) or elapsed < 0:
            elapsed = penalty

        # ! Non-proven runs always receive the same fixed-budget penalty.
        score = min(elapsed, penalty) if bool(is_proven) else penalty
        scores.append(score)

    return sum(scores) / len(scores)


def run_optuna_for_scip(
    solver: BaseSolver,
    tasks: list[str],
    search_space: dict[str, dict[str, Any]],
    n_trials: int = 20,
    metric_fn: Callable[[list[dict[str, Any]]], float] | None = None,
    seed: int | None = 42,
    time_limit: float = 300.0,
    timeout: float | None = None,
    storage: str | None = None,
    study_name: str = "scip_parameter_tuning",
    load_if_exists: bool = True,
    memory_limit_mb: float | None = None,
    threads: int = 1,
) -> optuna.study.Study:
    """Tune parameters on a fixed task set and fixed resource budget."""
    if not tasks:
        raise ValueError("At least one task is required")
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")
    if "limits/time" in search_space:
        raise ValueError(
            "limits/time is a fixed budget and cannot be optimized"
        )

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            key: trial.suggest_categorical(key, list(spec["choices"]))
            for key, spec in search_space.items()
        }
        outputs = []
        for task in tasks:
            # * Use the same seed for an instance across trials. This reduces
            # * noise from randomized search decisions during HPO comparisons.
            digest = hashlib.sha256(task.encode("utf-8")).digest()
            task_seed = int(
                (int(seed or 0) + int.from_bytes(digest[:4], "big"))
                % (2**31 - 1)
            )
            outputs.append(
                solver.solve(
                    task,
                    params,
                    time_limit=time_limit,
                    seed=task_seed,
                    memory_limit_mb=memory_limit_mb,
                    threads=threads,
                )
            )

        trial.set_user_attr(
            "run_summaries",
            [
                {
                    "task": task,
                    "status": output.get("status"),
                    "solve_time": output.get("solve_time"),
                    "wall_time": output.get("wall_time"),
                    "objective": output.get("objective"),
                    "gap": output.get("gap"),
                    "is_proven": output.get("is_proven"),
                    "has_solution": output.get("has_solution"),
                    "error": output.get("error"),
                }
                for task, output in zip(tasks, outputs, strict=True)
            ],
        )

        value = metric_fn(outputs) if metric_fn else par10_score(
            outputs,
            time_limit,
        )
        value = float(value)
        return value if math.isfinite(value) else 10.0 * time_limit

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=bool(storage) and load_if_exists,
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study
