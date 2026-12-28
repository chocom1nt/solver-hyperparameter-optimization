from __future__ import annotations

import pandas as pd
import pytest

from milp_tuner.analysis.metrics import (
    gap,
    par10_from_frame,
    resolved_rate,
    success_rate,
)
from milp_tuner.analysis.performance_profiles import performance_profile


def test_success_and_resolved_rates_normalize_status_case():
    frame = pd.DataFrame({"status": ["optimal", "timelimit", "infeasible"]})
    assert success_rate(frame) == pytest.approx(100 / 3)
    assert resolved_rate(frame) == pytest.approx(200 / 3)


def test_gap_accounts_for_min_and_max_sense():
    assert gap(12, 10, "min") == pytest.approx(0.2)
    assert gap(8, 10, "max") == pytest.approx(0.2)


def test_par10_penalizes_every_non_proven_run():
    frame = pd.DataFrame(
        {
            "status": ["optimal", "timelimit"],
            "is_proven": [1, 0],
            "solve_time": [2, 15],
        }
    )
    assert par10_from_frame(frame, 10) == pytest.approx(51)


def test_performance_profile_aggregates_repeated_runs():
    frame = pd.DataFrame(
        [
            {
                "task_name": "a",
                "method": "A",
                "status": "optimal",
                "is_proven": 1,
                "solve_time": 2.0,
            },
            {
                "task_name": "a",
                "method": "A",
                "status": "optimal",
                "is_proven": 1,
                "solve_time": 4.0,
            },
            {
                "task_name": "a",
                "method": "B",
                "status": "timelimit",
                "is_proven": 0,
                "solve_time": 10.0,
            },
            {
                "task_name": "b",
                "method": "A",
                "status": "optimal",
                "is_proven": 1,
                "solve_time": 3.0,
            },
            {
                "task_name": "b",
                "method": "B",
                "status": "optimal",
                "is_proven": 1,
                "solve_time": 1.5,
            },
        ]
    )
    profile = performance_profile(frame)
    assert not profile.empty
    assert set(profile["method"]) == {"A", "B"}
    tau_one = profile[profile["tau"] == 1.0].set_index("method")["fraction"]
    assert tau_one["A"] == pytest.approx(0.5)
    assert tau_one["B"] == pytest.approx(0.5)
