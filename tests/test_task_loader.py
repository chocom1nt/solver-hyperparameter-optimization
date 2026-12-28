from pathlib import Path

import pandas as pd
import pytest

from milp_tuner.data.task_loader import load_tasks, select_tasks


def test_task_loader_prefers_processed_features_over_legacy_metadata(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    (data_dir / "small.mps").write_text("NAME small\n", encoding="utf-8")
    (data_dir / "large.mps").write_text("NAME large\n", encoding="utf-8")

    pd.DataFrame(
        [
            {"name": "small", "num_vars": 5},
            {"name": "large", "num_vars": 50},
        ]
    ).to_csv(processed_dir / "features.csv", index=False)

    # An obsolete metadata table must not shadow the current feature table.
    pd.DataFrame([{"name": "small", "num_vars": 1000}]).to_csv(
        tmp_path / "data" / "metadata.csv", index=False
    )

    selected = load_tasks(
        str(data_dir),
        filters={"min_vars": 10},
        strict_filters=True,
    )

    assert selected == [str((data_dir / "large.mps").resolve())]


def test_select_tasks_applies_split_and_reproducible_limit(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    for name in ("a", "b", "c", "d", "e"):
        (data_dir / f"{name}.mps").write_text(f"NAME {name}\n", encoding="utf-8")
    split_path = tmp_path / "train.csv"
    pd.DataFrame({"name": ["a", "b", "c", "d"]}).to_csv(
        split_path, index=False
    )

    first = select_tasks(
        str(data_dir), split_file=str(split_path), limit=2, sample_seed=19
    )
    second = select_tasks(
        str(data_dir), split_file=str(split_path), limit=2, sample_seed=19
    )

    assert first == second
    assert len(first) == 2
    assert all(Path(path).stem in {"a", "b", "c", "d"} for path in first)


def test_select_tasks_can_prioritize_small_instances(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "raw"
    feature_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)
    feature_dir.mkdir(parents=True)
    for name in ("small", "medium", "large"):
        (data_dir / f"{name}.mps").write_text(f"NAME {name}\n", encoding="utf-8")
    pd.DataFrame(
        [
            {"name": "small", "num_vars": 10, "num_constraints": 5, "num_nonzeros": 20},
            {"name": "medium", "num_vars": 100, "num_constraints": 50, "num_nonzeros": 200},
            {"name": "large", "num_vars": 1000, "num_constraints": 500, "num_nonzeros": 2000},
        ]
    ).to_csv(feature_dir / "features.csv", index=False)

    selected = select_tasks(
        str(data_dir), limit=2, selection="smallest"
    )

    assert [Path(path).stem for path in selected] == ["small", "medium"]


def test_select_tasks_rejects_non_positive_limit(tmp_path: Path) -> None:
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    (data_dir / "one.mps").write_text("NAME one\n", encoding="utf-8")

    with pytest.raises(ValueError, match="positive integer"):
        select_tasks(str(data_dir), limit=0)
