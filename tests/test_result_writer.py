from __future__ import annotations

import csv
import sqlite3

from milp_tuner.experiment.result_writer import ResultWriter

RESULT = {
    "status": "optimal", "is_optimal": True, "is_proven": True,
    "has_solution": True, "solved": True, "objective": 2.0,
    "primal_bound": 2.0, "dual_bound": 2.0, "gap": 0.0,
    "solve_time": 0.2, "wall_time": 0.3, "nodes": 4,
    "solutions_count": 1, "time_limit": 30, "memory_limit_mb": 4096,
    "threads": 1, "seed": 123, "applied_params": {"presolving/maxrounds": 5},
    "parameter_errors": 0, "error": None,
}
META = {
    "experiment_id": "exp1", "run_id": "run1", "config_hash": "hash",
    "seed": 123, "repetition": 0, "time_limit": 30, "threads": 1,
    "environment": {"python": "3.x"},
}


def test_csv_persists_reproducibility_fields_and_metrics(tmp_path):
    path = tmp_path / "runs.csv"
    writer = ResultWriter(
        {"format": "csv", "path": str(path)},
        ["presolving/maxrounds"],
    )
    writer.write_result(
        task_name="toy",
        solver_name="SCIP",
        params={"presolving/maxrounds": 5},
        result=RESULT,
        run_metadata=META,
    )
    writer.close()
    with path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["experiment_id"] == "exp1"
    assert row["status"] == "optimal"
    assert float(row["solve_time"]) == 0.2
    assert row["param_presolving_maxrounds"] == "5"


def test_sqlite_writer_migrates_old_schema(tmp_path):
    path = tmp_path / "runs.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE results ("
        "task_name TEXT NOT NULL, solver_name TEXT NOT NULL, status TEXT, "
        "objective REAL, wall_time REAL, solved INTEGER, timestamp TEXT)"
    )
    connection.commit()
    connection.close()
    writer = ResultWriter(
        {"format": "sqlite", "path": str(path)},
        ["presolving/maxrounds"],
    )
    writer.write_result(
        task_name="toy",
        solver_name="SCIP",
        params={"presolving/maxrounds": 5},
        result=RESULT,
        run_metadata=META,
    )
    writer.close()
    connection = sqlite3.connect(path)
    query = (
        "SELECT experiment_id, status, solve_time, is_optimal "
        "FROM results"
    )
    row = connection.execute(query).fetchone()
    connection.close()
    assert row == ("exp1", "optimal", 0.2, 1)
