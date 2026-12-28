from __future__ import annotations

import json

from milp_tuner.solvers.scip_parameter_catalog import (
    build_parameter_catalog,
    classify_parameter,
    export_scip_parameter_catalog,
    get_scip_parameter_catalog,
)


class FakeModel:
    def __init__(self):
        self.freed = False

    def hideOutput(self):
        pass

    def getParams(self):
        return {
            "presolving/maxrounds": 5,
            "branching/preferbinary": True,
            "heuristics/coefdiving/freq": -1,
            "separating/maxrounds": 5,
            "limits/time": 3600.0,
            "future_group/custom": "default",
        }

    def freeProb(self):
        self.freed = True


def test_classifies_known_and_unknown_parameter_groups():
    assert classify_parameter("presolving/maxrounds")[0] == "presolving"
    assert classify_parameter("future_group/custom")[1] == "Other: future_group"


def test_catalog_retains_native_names_types_and_defaults():
    rows = build_parameter_catalog(FakeModel().getParams())
    lookup = {row["name"]: row for row in rows}
    assert lookup["presolving/maxrounds"]["python_type"] == "int"
    assert lookup["branching/preferbinary"]["python_type"] == "bool"
    assert lookup["limits/time"]["default_value"] == 3600.0
    assert lookup["future_group/custom"]["category"] == "future_group"


def test_catalog_reads_from_fresh_model_and_frees_it():
    model = FakeModel()
    rows = get_scip_parameter_catalog(model_factory=lambda: model)
    assert len(rows) == 6
    assert model.freed is True


def test_export_filters_and_writes_csv_json(tmp_path):
    csv_path = tmp_path / "parameters.csv"
    json_path = tmp_path / "parameters.json"
    rows = export_scip_parameter_catalog(
        csv_path=csv_path,
        json_path=json_path,
        categories=["presolving", "branching"],
        model_factory=FakeModel,
    )
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(rows) == 2
    assert {row["category"] for row in data} == {"presolving", "branching"}
    assert "presolving/maxrounds" in csv_path.read_text(encoding="utf-8")
