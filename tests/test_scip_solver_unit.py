from __future__ import annotations

import milp_tuner.solvers.scip_solver as scip_module
from milp_tuner.solvers.scip_solver import ScipSolver


class FakeModel:
    def __init__(self):
        self.params = {}

    def setParam(self, key, value):
        if key == "unknown/parameter":
            raise KeyError(key)
        self.params[key] = value

    def getParam(self, key):
        return self.params[key]

    def getStatus(self):
        return "optimal"


def test_parameter_names_are_passed_unchanged():
    parameter_name = "presolving/maxrounds"
    assert ScipSolver._resolve_param_name(parameter_name) == parameter_name


def test_parameter_assignment_is_verified():
    model = FakeModel()
    applied = ScipSolver()._set_params(model, {"presolving/maxrounds": 7})
    assert applied == {"presolving/maxrounds": 7}


def test_invalid_parameter_is_not_silently_ignored():
    try:
        ScipSolver()._set_params(FakeModel(), {"unknown/parameter": 1})
    except ValueError as exc:
        assert "Failed to apply" in str(exc)
    else:
        raise AssertionError("Invalid parameter should raise")


def test_status_is_normalized():
    assert ScipSolver._get_status_string(FakeModel()) == "optimal"


def test_missing_pyscipopt_returns_structured_error(tmp_path, monkeypatch):
    monkeypatch.setattr(scip_module, "Model", None)
    monkeypatch.setattr(
        scip_module,
        "_PYSCIPOPT_IMPORT_ERROR",
        ImportError("PySCIPOpt is not installed"),
    )
    problem = tmp_path / "instance.mps"
    problem.write_text("NAME TEST\nENDATA\n", encoding="utf-8")

    result = ScipSolver().solve(str(problem), time_limit=5)

    assert result["status"] == "error"
    assert result["is_proven"] is False
    assert "PySCIPOpt is required" in result["error"]
