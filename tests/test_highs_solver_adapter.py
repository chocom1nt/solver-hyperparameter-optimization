from __future__ import annotations

import gzip
from pathlib import Path
from types import SimpleNamespace

import milp_tuner.solvers.highs_solver as highs_module
from milp_tuner.solvers.highs_solver import HighsSolver


class FakeHighs:
    instances = []
    status_text = "Optimal"
    has_solution = True
    invalid_options = set()

    def __init__(self):
        self.options = {}
        self.read_path = None
        self.run_called = False
        self.status_text = type(self).status_text
        self.has_solution = type(self).has_solution
        self.__class__.instances.append(self)

    def setOptionValue(self, name, value):
        if name in self.invalid_options:
            return "kError"
        self.options[name] = value
        return "kOk"

    def readModel(self, path):
        self.read_path = str(path)
        return "kOk"

    def run(self):
        self.run_called = True
        return "kOk"

    def getModelStatus(self):
        return self.status_text

    def modelStatusToString(self, status):
        return str(status)

    def getInfo(self):
        return SimpleNamespace(
            primal_solution_status="kSolutionStatusFeasible" if self.has_solution else "kSolutionStatusNone",
            objective_function_value=22.0,
            mip_dual_bound=22.0 if self.status_text == "Optimal" else 10.0,
            mip_gap=0.0 if self.status_text == "Optimal" else 0.25,
            mip_node_count=4,
        )

    def getSolution(self):
        return SimpleNamespace(value_valid=self.has_solution)

    def getRunTime(self):
        return 1.25

    def getObjectiveValue(self):
        return 22.0


def install_fake(monkeypatch, *, status="Optimal", has_solution=True, invalid_options=()):
    FakeHighs.instances.clear()
    FakeHighs.status_text = status
    FakeHighs.has_solution = has_solution
    FakeHighs.invalid_options = set(invalid_options)
    monkeypatch.setattr(highs_module, "highspy", SimpleNamespace(Highs=FakeHighs))


def make_mps(tmp_path: Path) -> Path:
    problem = tmp_path / "sample.mps"
    problem.write_text("NAME SAMPLE\nENDATA\n", encoding="utf-8")
    return problem


def test_optimal_result_is_normalized_and_protocol_options_are_fixed(tmp_path, monkeypatch):
    install_fake(monkeypatch)
    result = HighsSolver().solve(
        make_mps(tmp_path),
        {"presolve": "on"},
        time_limit=17,
        seed=123,
        threads=1,
    )

    assert result["status"] == "optimal"
    assert result["is_optimal"] is True
    assert result["is_proven"] is True
    assert result["has_solution"] is True
    assert result["objective"] == 22.0
    assert result["nodes"] == 4
    model = FakeHighs.instances[-1]
    assert model.options["threads"] == 1
    assert model.options["random_seed"] == 123
    assert model.options["time_limit"] == 17.0
    assert model.options["presolve"] == "on"


def test_infeasible_is_a_proven_status_without_an_incumbent(tmp_path, monkeypatch):
    install_fake(monkeypatch, status="Infeasible", has_solution=False)
    result = HighsSolver().solve(make_mps(tmp_path), time_limit=10)

    assert result["status"] == "infeasible"
    assert result["is_proven"] is True
    assert result["is_optimal"] is False
    assert result["has_solution"] is False
    assert result["objective"] is None


def test_time_limit_is_not_reported_as_proven(tmp_path, monkeypatch):
    install_fake(monkeypatch, status="Time limit reached", has_solution=True)
    result = HighsSolver().solve(make_mps(tmp_path), time_limit=1)

    assert result["status"] == "timelimit"
    assert result["is_proven"] is False
    assert result["has_solution"] is True


def test_invalid_option_is_reported_as_parameter_error(tmp_path, monkeypatch):
    install_fake(monkeypatch, invalid_options={"unknown_option"})
    result = HighsSolver().solve(
        make_mps(tmp_path), {"unknown_option": 1}, time_limit=10
    )

    assert result["status"] == "error"
    assert result["parameter_errors"] == 1
    assert "unknown_option" in result["parameter_error_details"]


def test_gzip_mps_is_unpacked_for_solver_and_cleaned_after_run(tmp_path, monkeypatch):
    install_fake(monkeypatch)
    compressed = tmp_path / "sample.mps.gz"
    with gzip.open(compressed, "wb") as stream:
        stream.write(b"NAME SAMPLE\nENDATA\n")

    result = HighsSolver().solve(compressed, time_limit=10)
    unpacked_path = Path(FakeHighs.instances[-1].read_path)

    assert result["status"] == "optimal"
    assert unpacked_path.suffix == ".mps"
    assert not unpacked_path.exists()


def test_protocol_controlled_options_cannot_be_tuned(tmp_path, monkeypatch):
    install_fake(monkeypatch)
    result = HighsSolver().solve(
        make_mps(tmp_path), {"threads": 4}, time_limit=10
    )
    assert result["status"] == "error"
    assert "Protocol-controlled" in result["error"]
