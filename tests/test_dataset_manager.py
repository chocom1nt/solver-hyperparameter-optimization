from __future__ import annotations

import gzip
import json

import pandas as pd
import pytest

from milp_tuner.data.dataset_manager import (
    read_instance_manifest,
    split_by_group,
    validate_dataset,
)

MPS = """\
NAME T
ROWS
 N OBJ
 L C1
COLUMNS
 X OBJ 1 C1 1
RHS
 RHS1 C1 1
BOUNDS
 BV B X
ENDATA
"""


def test_manifest_has_240_unique_instances():
    names = read_instance_manifest("data/metadata/miplib2017_benchmark_v2.test")
    assert len(names) == 240
    assert len(set(names)) == 240


def test_validate_dataset_reports_missing_and_duplicates(tmp_path):
    (tmp_path / "a.mps").write_text(MPS, encoding="utf-8")
    with gzip.open(tmp_path / "b.mps.gz", "wt", encoding="utf-8") as stream:
        stream.write(MPS)
    manifest = tmp_path / "manifest.test"
    manifest.write_text("a.mps.gz\nmissing.mps.gz\n", encoding="utf-8")
    inventory, report = validate_dataset(tmp_path, manifest)
    assert report["missing_instances"] == ["missing"]
    assert len(report["duplicate_contents"]) == 1
    assert len(inventory) == 2


def test_group_split_has_no_group_leakage_and_is_reproducible():
    frame = pd.DataFrame({
        "name": [f"i{i}" for i in range(12)],
        "family": [f"f{i // 2}" for i in range(12)],
        "num_vars": range(12),
    })
    one, meta_one = split_by_group(frame, seed=7)
    two, meta_two = split_by_group(frame, seed=7)
    assert one["split"].tolist() == two["split"].tolist()
    assert meta_one["group_strategy"] == "grouped_by_family"
    assert meta_one["counts_actual"] == meta_two["counts_actual"]
    assert one.groupby("family")["split"].nunique().max() == 1


def test_split_requires_valid_fractions():
    frame = pd.DataFrame({"name": ["a", "b"]})
    with pytest.raises(ValueError):
        split_by_group(frame, train=0.5, validation=0.5, test=0.5)


def test_task_loader_discovers_nested_files_and_strict_filters(tmp_path):
    from milp_tuner.data.task_loader import load_tasks
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/a.mps").write_text(MPS, encoding="utf-8")
    assert len(load_tasks(str(tmp_path))) == 1
    with pytest.raises(FileNotFoundError):
        load_tasks(str(tmp_path), {"min_vars": 1}, strict_filters=True)


def test_prepare_dataset_writes_features_and_splits(tmp_path):
    from milp_tuner.data.dataset_manager import prepare_dataset
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "toy.mps").write_text(MPS, encoding="utf-8")
    manifest = tmp_path / "manifest.test"
    manifest.write_text("toy.mps.gz\n", encoding="utf-8")
    report = prepare_dataset(
        raw,
        manifest_path=manifest,
        features_path=tmp_path / "processed/features.csv",
        inventory_path=tmp_path / "processed/inventory.csv",
        split_dir=tmp_path / "splits",
        seed=10,
    )
    assert report["features_rows"] == 1
    assert report["valid_feature_rows"] == 1
    assert (tmp_path / "splits/train.csv").exists()
    assert (tmp_path / "splits/dataset_report.json").exists()
    split_report = json.loads(
        (tmp_path / "splits/split_report.json").read_text(encoding="utf-8")
    )
    assert sum(split_report["counts_actual"].values()) == 1
    assert split_report["outputs"]["all"].endswith("all_splits.csv")


def test_safe_zip_extraction_uses_manifest_allowlist(tmp_path):
    import zipfile

    from scripts.download_miplib import safe_extract_benchmark
    archive = tmp_path / "benchmark.zip"
    manifest = tmp_path / "manifest.test"
    manifest.write_text("toy.mps.gz\n", encoding="utf-8")
    with zipfile.ZipFile(archive, "w") as zipf:
        zipf.writestr("subdir/toy.mps.gz", b"allowed")
        zipf.writestr("other.txt", b"not extracted")
    output = tmp_path / "raw"
    result = safe_extract_benchmark(archive, manifest, output)
    assert result["extracted_count"] == 1
    assert (output / "toy.mps.gz").read_bytes() == b"allowed"
    assert not (output / "other.txt").exists()


def test_extract_feature_table_overrides_family_in_existing_cache(tmp_path):
    from milp_tuner.data.dataset_manager import _content_sha256, extract_feature_table

    raw = tmp_path / "raw"
    raw.mkdir()
    instance = raw / "toy.mps"
    instance.write_text(MPS, encoding="utf-8")
    digest = _content_sha256(instance)

    cache_path = tmp_path / "features.csv"
    pd.DataFrame([
        {
            "name": "toy",
            "sha256_uncompressed": digest,
            "feature_extractor_version": "mps-linear-features-v1",
            "family": "stale_cached_family",
            "num_vars": 1,
        }
    ]).to_csv(cache_path, index=False)

    family_path = tmp_path / "groups.csv"
    pd.DataFrame([{"name": "toy.mps.gz", "family": "official_family"}]).to_csv(
        family_path, index=False
    )

    result = extract_feature_table(
        raw,
        existing_features=cache_path,
        family_csv=family_path,
    )

    assert result.loc[0, "family"] == "official_family"
    assert "family_x" not in result.columns
    assert "family_y" not in result.columns


def test_extract_feature_table_accepts_group_column_alias(tmp_path):
    from milp_tuner.data.dataset_manager import extract_feature_table

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "toy.mps").write_text(MPS, encoding="utf-8")
    family_path = tmp_path / "groups.csv"
    pd.DataFrame([{"Instance": "toy", "Group": "group_a"}]).to_csv(
        family_path, index=False
    )

    result = extract_feature_table(raw, family_csv=family_path)
    assert result.loc[0, "family"] == "group_a"


def test_extract_feature_table_rejects_duplicate_family_names(tmp_path):
    from milp_tuner.data.dataset_manager import extract_feature_table

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "toy.mps").write_text(MPS, encoding="utf-8")
    family_path = tmp_path / "groups.csv"
    pd.DataFrame([
        {"name": "toy", "family": "group_a"},
        {"name": "toy.mps", "family": "group_b"},
    ]).to_csv(family_path, index=False)

    with pytest.raises(ValueError, match="duplicate instance identifiers"):
        extract_feature_table(raw, family_csv=family_path)


def test_prepare_dataset_reuses_cache_with_family_csv_without_merge_suffixes(
    tmp_path,
):
    from milp_tuner.data.dataset_manager import (
        _content_sha256,
        prepare_dataset,
    )

    raw = tmp_path / "raw"
    raw.mkdir()
    instance = raw / "toy.mps"
    instance.write_text(MPS, encoding="utf-8")
    digest = _content_sha256(instance)

    # ! This reproduces the failure: the previous features cache already had
    # ! `family`; merging the official CSV created `family_x` and `family_y`.
    features_path = tmp_path / "processed" / "features.csv"
    features_path.parent.mkdir(parents=True)
    pd.DataFrame([
        {
            "name": "toy",
            "path": str(instance),
            "sha256_uncompressed": digest,
            "feature_extractor_version": "mps-linear-features-v1",
            "family": "old_cached_label",
            "num_vars": 1,
        }
    ]).to_csv(features_path, index=False)

    family_path = tmp_path / "groups.csv"
    pd.DataFrame([{"name": "toy.mps.gz", "family": "official_label"}]).to_csv(
        family_path,
        index=False,
    )

    report = prepare_dataset(
        raw,
        features_path=features_path,
        inventory_path=tmp_path / "processed" / "inventory.csv",
        split_dir=tmp_path / "splits",
        family_csv=family_path,
    )

    prepared = pd.read_csv(features_path)
    assert report["valid_feature_rows"] == 1
    assert prepared.loc[0, "family"] == "official_label"
    assert "family_x" not in prepared.columns
    assert "family_y" not in prepared.columns
    assert (tmp_path / "splits" / "dataset_report.json").is_file()
