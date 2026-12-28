"""Run an Optuna study on a reproducible subset of MILP instances."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _resolve_sqlite_url(url: str | None) -> str | None:
    if not url or not url.startswith("sqlite:///"):
        return url
    raw = url[len("sqlite:///"):]
    if raw == ":memory:" or Path(raw).is_absolute():
        return url
    path = (ROOT / raw).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + path.as_posix()


def main() -> None:
    from milp_tuner.data.task_loader import select_tasks, task_name_from_path
    from milp_tuner.experiment.config_loader import load_config
    from milp_tuner.hpo.optuna_optimizer import run_optuna_for_scip
    from milp_tuner.hpo.search_space import build_search_space

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument(
        "--tasks", type=int, default=None,
        help="Override tasks.limit from YAML with this many instances",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=None,
        help="Seed used to select the task subset",
    )
    parser.add_argument(
        "--task-selection", choices=["random", "smallest"], default=None,
        help="Select a reproducible random subset or prioritize the smallest models",
    )
    parser.add_argument(
        "--time-limit", type=float, default=None,
        help="Override evaluation.time_limit (seconds)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Total study wall time in seconds",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks must be at least 1")
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.time_limit is not None and (
        not math.isfinite(args.time_limit) or args.time_limit <= 0
    ):
        parser.error("--time-limit must be a finite positive number")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = (Path.cwd() / config_path).resolve()
        config_path = (
            candidate if candidate.exists() else (ROOT / config_path).resolve()
        )
    config = load_config(str(config_path))
    solver_cfg = config["solvers"][0]
    search_space = build_search_space(solver_cfg.get("parameters", {}))
    if not search_space:
        raise SystemExit("Search space is empty")

    tasks_cfg = config.get("tasks", {})
    source = Path(tasks_cfg["source"])
    if not source.is_absolute():
        source = (ROOT / source).resolve()
    configured_limit = tasks_cfg.get("limit")
    task_limit = args.tasks if args.tasks is not None else configured_limit
    sample_seed = (
        args.sample_seed
        if args.sample_seed is not None
        else tasks_cfg.get("sample_seed", args.seed)
    )
    split_file = tasks_cfg.get("split_file")
    if split_file:
        split_file = Path(split_file)
        if not split_file.is_absolute():
            split_file = (ROOT / split_file).resolve()
    tasks = select_tasks(
        str(source),
        tasks_cfg.get("filter"),
        split_file=str(split_file) if split_file else None,
        limit=task_limit,
        sample_seed=int(sample_seed),
        selection=(
            args.task_selection
            or str(tasks_cfg.get("selection", "random"))
        ),
        strict_filters=bool(config.get("strict_filters", False)),
    )
    if not tasks:
        raise SystemExit(f"No tasks found in {source}")
    selected = tasks
    selection_name = args.task_selection or tasks_cfg.get("selection", "random")
    print(
        f"Selected {len(selected)} task(s) using '{selection_name}' selection: "
        + ", ".join(task_name_from_path(task) for task in selected[:10])
    )

    evaluation = config.get("evaluation", {})
    time_limit = float(
        args.time_limit
        if args.time_limit is not None
        else evaluation.get("time_limit", 300)
    )
    optuna_cfg = config.get("optuna", {})
    storage = _resolve_sqlite_url(
        optuna_cfg.get("storage", "sqlite:///data/results/optuna.db")
    )
    study_name = str(optuna_cfg.get("study_name", "scip_parameter_tuning"))
    worst_case_seconds = len(selected) * args.trials * time_limit
    print(
        f"Study budget: {args.trials} trial(s) x {len(selected)} task(s) "
        f"x {time_limit:g} s = up to {worst_case_seconds / 3600:.2f} h "
        "of solver time (excluding model loading and Python overhead)."
    )

    # Delay native SCIP import so --help and config validation do not require it.
    from milp_tuner.solvers.scip_solver import ScipSolver

    study = run_optuna_for_scip(
        solver=ScipSolver(), tasks=selected, search_space=search_space,
        n_trials=args.trials, seed=args.seed, time_limit=time_limit,
        timeout=args.timeout, storage=storage, study_name=study_name,
        load_if_exists=bool(optuna_cfg.get("load_if_exists", True)),
        memory_limit_mb=evaluation.get("memory_limit_mb"),
        threads=int(evaluation.get("threads", 1)),
    )
    out_path = Path(
        config.get("output", {}).get(
            "path",
            "data/results/optuna_trials.csv",
        )
    )
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trials_frame = study.trials_dataframe(
        attrs=("number", "value", "params", "state", "user_attrs"),
        multi_index=False,
    )
    trials_frame.to_csv(out_path, index=False)

    print(f"Study: {study.study_name}")
    print(f"Trials: {len(study.trials)}")
    if any(t.value is not None for t in study.trials):
        print(f"Best PAR-10: {study.best_value:.3f} s")
        print(json.dumps(study.best_params, indent=2))
        best_path = ROOT / "data/results/best_optuna_config.yaml"
        best_path.parent.mkdir(parents=True, exist_ok=True)
        best_config = {
            "study_name": study.study_name,
            "time_limit": time_limit,
            "best_value_par10": study.best_value,
            "parameters": study.best_params,
            "trial_number": study.best_trial.number,
            "evaluation_tasks": [task_name_from_path(p) for p in selected],
        }
        best_path.write_text(
            yaml.safe_dump(best_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    print(f"Trial history: {out_path}")


if __name__ == "__main__":
    main()
