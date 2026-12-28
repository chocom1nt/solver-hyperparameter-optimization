from __future__ import annotations

import pytest

from milp_tuner.hpo.optuna_optimizer import par10_score, run_optuna_for_scip


def test_par10_uses_all_instances_and_proven_statuses():
    outputs = [
        {"status": "optimal", "is_proven": True, "solve_time": 2.0},
        {"status": "timelimit", "is_proven": False, "solve_time": 10.0},
        {"status": "infeasible", "is_proven": True, "solve_time": 3.0},
    ]
    assert par10_score(outputs, 10) == pytest.approx(35.0)


def test_par10_infers_proven_from_lowercase_status():
    assert par10_score([{"status": "optimal", "solve_time": 1.5}], 10) == 1.5


def test_limits_time_cannot_be_optimized():
    class DummySolver:
        def solve(self, *args, **kwargs):
            raise AssertionError("should not execute")

    with pytest.raises(ValueError, match="cannot be optimized"):
        run_optuna_for_scip(
            DummySolver(), ["a.mps"],
            {"limits/time": {"type": "categorical", "choices": [10, 30]}},
        )


def test_optuna_sqlite_study_can_be_resumed(tmp_path):
    class DummySolver:
        def solve(self, problem_path, params, time_limit=None, **kwargs):
            value = float(params["choice"])
            return {
                "status": "optimal",
                "is_proven": True,
                "solve_time": value,
                "wall_time": value,
            }

    storage = f"sqlite:///{(tmp_path / 'study.sqlite').as_posix()}"
    search = {"choice": {"type": "categorical", "choices": [1, 2]}}
    study1 = run_optuna_for_scip(
        DummySolver(),
        ["a.mps"],
        search,
        n_trials=2,
        seed=1,
        time_limit=5,
        storage=storage,
        study_name="resume",
    )
    first_count = len(study1.trials)
    study2 = run_optuna_for_scip(
        DummySolver(),
        ["a.mps"],
        search,
        n_trials=1,
        seed=1,
        time_limit=5,
        storage=storage,
        study_name="resume",
    )
    assert first_count == 2
    assert len(study2.trials) == 3
    best_values = [
        trial.value for trial in study2.trials if trial.value is not None
    ]
    assert study2.best_value == min(best_values)
