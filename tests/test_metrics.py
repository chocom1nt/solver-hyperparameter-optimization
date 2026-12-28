"""Tests for status normalization and objective-sense-aware metrics."""

import pandas as pd
import pytest

from milp_tuner.analysis.metrics import gap, success_rate
from milp_tuner.analysis.performance_profiles import performance_profile


def test_success_rate_handles_lowercase_status_and_migrated_rows():
    frame = pd.DataFrame({
        "status": ["optimal", "timelimit", "optimal"],
        "is_optimal": [1, None, None],
    })
    assert success_rate(frame) == pytest.approx(200.0 / 3.0)


def test_gap_respects_objective_sense():
    assert gap(12, 10, "min") == pytest.approx(0.2)
    assert gap(8, 10, "max") == pytest.approx(0.2)
    assert gap(8, 10, "min") == pytest.approx(0.0)


def test_performance_profile_aggregates_repeated_runs_and_lowercase_statuses():
    frame = pd.DataFrame([
        {"task_name": "a", "solver_name": "SCIP", "method": "A", "status": "optimal", "wall_time": 2.1, "solve_time": 2.0, "is_proven": 1},
        {"task_name": "a", "solver_name": "SCIP", "method": "A", "status": "optimal", "wall_time": 4.1, "solve_time": 4.0, "is_proven": 1},
        {"task_name": "a", "solver_name": "SCIP", "method": "B", "status": "timelimit", "wall_time": 10.1, "solve_time": 10.0, "is_proven": 0},
    ])
    profile = performance_profile(frame)
    assert not profile.empty
    first = profile[(profile["method"] == "A") & (profile["tau"] == 1.0)]
    assert first["fraction"].iloc[0] == pytest.approx(1.0)
