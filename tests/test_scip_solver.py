"""Optional integration test against the native SCIP library."""

from __future__ import annotations

import pytest

pytest.importorskip("pyscipopt")

from milp_tuner.solvers.scip_solver import ScipSolver

TOY_MPS = """\
NAME          TOY
ROWS
 N  OBJ
 G  C1
COLUMNS
    X         OBJ       1       C1        1
    Y         OBJ       1       C1        1
RHS
    RHS1      C1        1
BOUNDS
 BV BND       X
 BV BND       Y
ENDATA
"""


def test_pyscipopt_solves_toy_instance(tmp_path):
    mps = tmp_path / "toy.mps"
    mps.write_text(TOY_MPS, encoding="utf-8")
    result = ScipSolver().solve(
        str(mps),
        {"presolving/maxrounds": 5},
        time_limit=5,
        seed=11,
    )
    assert result["status"] == "optimal"
    assert result["is_optimal"] is True
    assert result["has_solution"] is True
    assert result["objective"] == pytest.approx(1.0)
    assert result["applied_params"]["presolving/maxrounds"] == 5
