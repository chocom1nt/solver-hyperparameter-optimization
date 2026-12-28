from __future__ import annotations

import pytest

from milp_tuner.experiment.runner import expand_param_grid


def test_expand_grid():
    combos = expand_param_grid({"a": [1, 2], "b": [False, True]})
    assert len(combos) == 4
    assert {item["a"] for item in combos} == {1, 2}


def test_empty_parameter_space_has_one_default_configuration():
    assert expand_param_grid({}) == [{}]


def test_time_limit_cannot_be_a_search_parameter():
    with pytest.raises(ValueError, match="limits/time"):
        expand_param_grid({"limits/time": [10, 20]})


def test_experiment_runner_records_seeds_and_run_ids(tmp_path, monkeypatch):
    import csv

    from milp_tuner import solvers
    from milp_tuner.experiment.runner import ExperimentRunner

    class DummySolver:
        def solve(
            self,
            problem_path,
            params,
            time_limit=None,
            *,
            seed=None,
            memory_limit_mb=None,
            threads=1,
        ):
            return {
                "status": "optimal", "is_optimal": True, "is_proven": True,
                "has_solution": True, "solved": True, "objective": 1.0,
                "solve_time": 0.1, "wall_time": 0.2, "nodes": 1,
                "solutions_count": 1, "time_limit": time_limit,
                "memory_limit_mb": memory_limit_mb, "threads": threads,
                "seed": seed, "applied_params": params, "error": None,
            }

    monkeypatch.setattr(solvers, "DummySolver", DummySolver, raising=False)
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/a.mps").write_text("dummy", encoding="utf-8")
    config = {
        "experiment_id": "runner-test",
        "seed": 42,
        "tasks": {"source": "data/raw", "filter": {}},
        "evaluation": {"time_limit": 5, "memory_limit_mb": 128, "threads": 1},
        "solvers": [
            {
                "name": "fake",
                "class": "DummySolver",
                "repetitions": 2,
                "parameters": {"p": [1]},
            }
        ],
        "output": {"format": "csv", "path": "data/results/runs.csv"},
    }
    result = ExperimentRunner(config, root_dir=str(tmp_path)).run()
    assert result["runs_count"] == 2
    result_path = tmp_path / "data/results/runs.csv"
    with result_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["experiment_id"] == "runner-test"
    assert rows[0]["run_id"] != rows[1]["run_id"]
    assert rows[0]["seed"] != rows[1]["seed"]
