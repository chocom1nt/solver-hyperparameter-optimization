"""Run grid or random-search experiments from a YAML configuration."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from milp_tuner.experiment.config_loader import load_config
    from milp_tuner.experiment.runner import ExperimentRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=["grid", "random"], default="grid")
    parser.add_argument(
        "--max-configs", type=int, default=None,
        help="Maximum number of parameter configurations per solver",
    )
    parser.add_argument(
        "--tasks", type=int, default=None,
        help="Override tasks.limit from YAML with this many instances",
    )
    parser.add_argument(
        "--sample-seed", type=int, default=None,
        help="Seed used to select the task subset (overrides tasks.sample_seed)",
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
        "--repetitions", type=int, default=None,
        help="Override repetitions for every solver in this run",
    )
    args = parser.parse_args()
    if args.tasks is not None and args.tasks < 1:
        parser.error("--tasks must be at least 1")
    if args.max_configs is not None and args.max_configs < 1:
        parser.error("--max-configs must be at least 1")
    if args.repetitions is not None and args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if args.time_limit is not None and (
        not math.isfinite(args.time_limit) or args.time_limit <= 0
    ):
        parser.error("--time-limit must be a finite positive number")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        current_directory_path = (Path.cwd() / config_path).resolve()
        project_path = (ROOT / config_path).resolve()
        config_path = (
            current_directory_path
            if current_directory_path.exists()
            else project_path
        )
    config = load_config(str(config_path))
    if args.tasks is not None:
        config.setdefault("tasks", {})["limit"] = args.tasks
    if args.sample_seed is not None:
        config.setdefault("tasks", {})["sample_seed"] = args.sample_seed
    if args.task_selection is not None:
        config.setdefault("tasks", {})["selection"] = args.task_selection
    if args.time_limit is not None:
        config.setdefault("evaluation", {})["time_limit"] = args.time_limit
    if args.repetitions is not None:
        for solver_config in config.get("solvers", []):
            solver_config["repetitions"] = args.repetitions
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    result = ExperimentRunner(config, root_dir=str(ROOT)).run(
        method=args.method,
        max_configs=args.max_configs,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
