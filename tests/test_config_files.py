from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_all_yaml_configs_parse():
    for path in ROOT.rglob("*.yaml"):
        if ".git" in path.parts:
            continue
        yaml.safe_load(path.read_text(encoding="utf-8"))


def test_solver_search_configs_keep_fixed_time_budget_outside_search_space():
    # All experiment configurations live in one canonical directory.
    config_paths = [
        "experiments/configs/default.yaml",
        "experiments/configs/optuna.yaml",
    ]
    for relative in config_paths:
        config = yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))
        for solver in config.get("solvers", []):
            params = solver.get("parameters", {})
            assert "limits/time" not in params
            assert "presolving/dual/freq" not in params
            assert "branching/vanillafac" not in params
        assert config["evaluation"]["time_limit"] > 0


def test_miplib_manifest_has_exactly_240_names():
    manifest_path = ROOT / "data/metadata/miplib2017_benchmark_v2.test"
    lines = [
        line
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(lines) == 240
    assert len(lines) == len(set(lines))
