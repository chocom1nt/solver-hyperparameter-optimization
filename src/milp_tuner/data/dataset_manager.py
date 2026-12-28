"""Dataset preparation utilities for reproducible MIPLIB experiments."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from milp_tuner.data.metadata_extractor import extract_metadata
from milp_tuner.data.task_loader import discover_tasks, task_name_from_path

logger = logging.getLogger(__name__)
FEATURE_EXTRACTOR_VERSION = "mps-linear-features-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _portable_data_path(path: Path, data_root: Path) -> str:
    """Return a path relative to the dataset root for portable CSV files."""
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _portable_project_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    candidate = Path(path).resolve()
    try:
        return candidate.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return candidate.name


def read_instance_manifest(path: str | Path) -> list[str]:
    """Read a MIPLIB .test manifest (one instance filename per line)."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    names = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if value and not value.startswith("#"):
            names.append(Path(value).name)
    if len(names) != len(set(names)):
        raise ValueError(f"Manifest contains duplicate instance names: {manifest_path}")
    return names


def _file_sha256(path: Path) -> str:
    """Hash the stored file bytes; fast cache key for compressed MPS files."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_sha256(path: Path) -> str:
    """Hash decompressed contents, so .mps and .mps.gz copies compare equal."""
    # * Compression is a transport detail; identity is based on MPS bytes.
    import gzip

    digest = hashlib.sha256()
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(
    data_dir: str | Path,
    manifest_path: str | Path | None = None,
    *,
    recursive: bool = True,
    existing_inventory: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build an inventory and report missing/unexpected/duplicate instances."""
    root = Path(data_dir)
    files = discover_tasks(root, recursive=recursive)
    expected = read_instance_manifest(manifest_path) if manifest_path else []
    by_name: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        by_name[task_name_from_path(path)].append(path)

    cached_inventory: dict[tuple[str, int, str], str] = {}
    if existing_inventory and Path(existing_inventory).exists():
        previous = pd.read_csv(existing_inventory)
        required = {"name", "size_bytes", "sha256_compressed", "sha256_uncompressed"}
        if required.issubset(previous.columns):
            cached_inventory = {
                (str(row.name), int(row.size_bytes), str(row.sha256_compressed)):
                    str(row.sha256_uncompressed)
                for row in previous.itertuples(index=False)
                if pd.notna(row.sha256_compressed) and pd.notna(row.sha256_uncompressed)
            }

    records: list[dict[str, Any]] = []
    digest_owner: dict[str, str] = {}
    duplicates: list[dict[str, str]] = []
    for name, paths in sorted(by_name.items()):
        for path in paths:
            try:
                compressed_digest = _file_sha256(path)
                cache_key = (name, int(path.stat().st_size), compressed_digest)
                digest = cached_inventory.get(cache_key)
                if digest is None:
                    digest = _content_sha256(path)
                duplicate_of = digest_owner.get(digest)
                if duplicate_of:
                    duplicates.append(
                        {
                            "name": name,
                            "duplicate_of": duplicate_of,
                            "path": _portable_data_path(path, root),
                        }
                    )
                else:
                    digest_owner[digest] = name
                error = None
            except Exception as exc:
                digest = None
                compressed_digest = None
                duplicate_of = None
                error = f"{type(exc).__name__}: {exc}"
            expected_stems = {
                Path(item).name.removesuffix(".gz").removesuffix(".mps")
                for item in expected
            }
            records.append(
                {
                    "name": name,
                    "path": _portable_data_path(path, root),
                    "size_bytes": path.stat().st_size,
                    "sha256_uncompressed": digest,
                    "sha256_compressed": compressed_digest if error is None else None,
                    "duplicate_of": duplicate_of,
                    "in_manifest": (
                        name in expected_stems if expected else None
                    ),
                    "error": error,
                }
            )

    present_names = set(by_name)
    expected_stems = {
        Path(item).name.removesuffix(".gz").removesuffix(".mps")
        for item in expected
    }
    missing = sorted(expected_stems - present_names)
    unexpected = sorted(present_names - expected_stems) if expected else []
    summary = {
        "data_dir": _portable_project_path(root),
        "manifest_path": _portable_project_path(manifest_path),
        "expected_instances": len(expected) if expected else None,
        "present_files": len(files),
        "present_unique_names": len(present_names),
        "missing_instances": missing,
        "unexpected_instances": unexpected,
        "duplicate_contents": duplicates,
        "file_errors": [r for r in records if r["error"]],
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return pd.DataFrame(records), summary


def extract_feature_table(
    data_dir: str | Path,
    *,
    existing_features: str | Path | None = None,
    manifest_path: str | Path | None = None,
    family_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Extract pre-solve features for all discovered instances.

    Existing feature rows are reused when file name and uncompressed SHA-256
    match, making repeated preparation incremental and safe against changed
    input files.
    """
    files = discover_tasks(data_dir, recursive=True)
    old: dict[tuple[str, str], dict[str, Any]] = {}
    if existing_features and Path(existing_features).exists():
        old_df = pd.read_csv(existing_features)
        required_columns = {
            "name", "sha256_compressed", "feature_extractor_version"
        }
        if required_columns.issubset(old_df.columns):
            old = {
                (str(row["name"]), str(row["sha256_compressed"])): row.to_dict()
                for _, row in old_df.iterrows()
                if str(row["feature_extractor_version"]) == FEATURE_EXTRACTOR_VERSION
                and pd.notna(row["sha256_compressed"])
            }

    manifest_stems: set[str] = set()
    if manifest_path:
        manifest_stems = {
            Path(item).name.removesuffix(".gz").removesuffix(".mps")
            for item in read_instance_manifest(manifest_path)
        }

    rows = []
    for index, path in enumerate(files, start=1):
        name = task_name_from_path(path)
        compressed_digest = _file_sha256(path)
        cached = old.get((name, compressed_digest))
        if cached:
            row = dict(cached)
            row["path"] = _portable_data_path(path, Path(data_dir))
            row["sha256_compressed"] = compressed_digest
            row["size_bytes"] = path.stat().st_size
            rows.append(row)
            continue
        digest = _content_sha256(path)
        logger.info("Extracting features %d/%d: %s", index, len(files), name)
        try:
            metadata = extract_metadata(str(path))
            metadata.update(
                {
                    "path": _portable_data_path(path, Path(data_dir)),
                    "size_bytes": path.stat().st_size,
                    "sha256_uncompressed": digest,
                    "sha256_compressed": compressed_digest,
                    "feature_extractor_version": FEATURE_EXTRACTOR_VERSION,
                    "in_manifest": (
                        name in manifest_stems if manifest_path else None
                    ),
                    "feature_error": None,
                }
            )
        except Exception as exc:
            logger.exception("Could not extract features from %s", path)
            metadata = {
                "name": name,
                "path": _portable_data_path(path, Path(data_dir)),
                "size_bytes": path.stat().st_size,
                "sha256_uncompressed": digest,
                "sha256_compressed": compressed_digest,
                "feature_extractor_version": FEATURE_EXTRACTOR_VERSION,
                "in_manifest": (
                    name in manifest_stems if manifest_path else None
                ),
                "feature_error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(metadata)

    frame = pd.DataFrame(rows)

    # NOTE: Older feature caches may already contain a `family` column.
    # NOTE: The explicitly supplied official labels must take precedence.
    if family_csv:
        family_frame = _load_family_labels(family_csv)
        family_columns = [
            column
            for column in frame.columns
            if column.lower() in {"family", "group", "family_x", "family_y"}
        ]
        if family_columns:
            frame = frame.drop(columns=family_columns)

        frame["name"] = frame["name"].map(_normalize_instance_name)
        frame = frame.merge(
            family_frame,
            on="name",
            how="left",
            validate="many_to_one",
        )
        frame["family"] = frame["family"].fillna(frame["name"])
    else:
        # * Migrate legacy cache columns left by earlier versions that merged
        # * official labels into a frame that already had its own `family`.
        if "family" not in frame.columns:
            for legacy_column in ("family_y", "family_x", "group"):
                if legacy_column in frame.columns:
                    frame["family"] = frame[legacy_column]
                    break
        if "family" not in frame.columns:
            frame["family"] = pd.NA

    return frame


def _normalize_instance_name(value: object) -> str:
    """Normalize MIPLIB instance identifiers for reliable CSV joins."""
    if pd.isna(value):
        return ""
    name = str(value).strip().replace("\\", "/").rsplit("/", 1)[-1]
    lowered = name.lower()
    for suffix in (".mps.gz", ".mps"):
        if lowered.endswith(suffix):
            name = name[: -len(suffix)]
            break
        lowered = name.lower()
    return name


def _load_family_labels(path: str | Path) -> pd.DataFrame:
    """Load and validate family labels from the official MIPLIB table.

    The canonical schema is ``name,family``. For compatibility with older
    generated files, ``instance``/``Instance`` is accepted as the name field
    and ``group``/``Group`` as the family field.
    """
    labels = pd.read_csv(path)
    normalized = {
        str(column).strip().lower(): column
        for column in labels.columns
    }
    name_column = next(
        (normalized[key] for key in ("name", "instance") if key in normalized),
        None,
    )
    family_column = next(
        (normalized[key] for key in ("family", "group") if key in normalized),
        None,
    )
    if name_column is None or family_column is None:
        raise ValueError(
            "Family CSV must contain an instance column (name/instance) and "
            "a family column (family/group). "
            f"Found columns: {list(labels.columns)}"
        )

    result = labels[[name_column, family_column]].copy()
    result.columns = ["name", "family"]
    result["name"] = result["name"].map(_normalize_instance_name)
    result["family"] = result["family"].astype("string").str.strip()
    result = result[result["name"].ne("")].copy()
    result["family"] = result["family"].replace(
        {"": pd.NA, "nan": pd.NA, "-": pd.NA, "–": pd.NA, "—": pd.NA}
    )
    result["family"] = result["family"].fillna(result["name"])

    duplicates = result["name"].duplicated(keep=False)
    if duplicates.any():
        names = sorted(result.loc[duplicates, "name"].unique())
        raise ValueError(
            "Family CSV contains duplicate instance identifiers: "
            + ", ".join(names[:10])
        )
    return result


def split_by_group(
    features: pd.DataFrame,
    *,
    train: float = 0.6,
    validation: float = 0.2,
    test: float = 0.2,
    seed: int = 42,
    group_col: str = "family",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Split instances without splitting groups across partitions.

    When the requested group column has no usable values, each instance is
    treated as its own group and the returned metadata explicitly records an
    instance-level split. For publication-quality family holdout, supply the
    official MIPLIB family/group labels in a CSV with columns name,family.
    """
    fractions = {
        "train": float(train),
        "validation": float(validation),
        "test": float(test),
    }
    fractions_are_valid = all(value > 0 for value in fractions.values())
    fractions_sum_to_one = math.isclose(
        sum(fractions.values()),
        1.0,
        abs_tol=1e-8,
    )
    if not fractions_are_valid or not fractions_sum_to_one:
        raise ValueError(
            "train, validation and test fractions must be positive and sum to 1"
        )
    if "name" not in features.columns:
        raise ValueError("Feature table must contain a 'name' column")

    frame = features.copy().reset_index(drop=True)
    has_groups = (
        group_col in frame.columns
        and frame[group_col].notna().all()
        and frame[group_col].astype(str).str.strip().ne("").all()
    )
    if has_groups:
        # ! A group is assigned atomically to avoid family leakage across splits.
        groups = frame[group_col].astype(str)
        group_strategy = f"grouped_by_{group_col}"
    else:
        groups = frame["name"].astype(str)
        group_strategy = "instance_level_no_family_labels"

    sizes = groups.value_counts().to_dict()
    group_names = list(sizes)
    rng = random.Random(seed)
    rng.shuffle(group_names)
    # * Preserve seeded tie order while prioritizing larger groups first.
    group_names.sort(key=lambda group: sizes[group], reverse=True)

    target = {key: fraction * len(frame) for key, fraction in fractions.items()}
    assigned = {key: [] for key in fractions}
    counts = {key: 0 for key in fractions}
    # Greedy weighted allocation: put each whole group into the split with
    # the largest normalized remaining deficit.
    for group in group_names:
        candidates = sorted(
            fractions,
            key=lambda split: (
                (target[split] - counts[split]) / max(target[split], 1e-9)
            ),
            reverse=True,
        )
        selected = candidates[0]
        assigned[selected].append(group)
        counts[selected] += sizes[group]

    split_by_group_value = {
        group: split for split, values in assigned.items() for group in values
    }
    frame["split"] = [split_by_group_value[group] for group in groups]
    split_info = {
        "seed": seed,
        "fractions_requested": fractions,
        "counts_actual": (
            frame["split"]
            .value_counts()
            .reindex(fractions, fill_value=0)
            .to_dict()
        ),
        "groups_actual": {key: len(value) for key, value in assigned.items()},
        "group_column": group_col if has_groups else "name",
        "group_strategy": group_strategy,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return frame, split_info


def prepare_dataset(
    data_dir: str | Path,
    *,
    manifest_path: str | Path | None = None,
    features_path: str | Path,
    inventory_path: str | Path,
    split_dir: str | Path,
    family_csv: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run validation, feature extraction and deterministic splitting."""
    inventory, validation = validate_dataset(
        data_dir,
        manifest_path,
        existing_inventory=inventory_path if Path(inventory_path).exists() else None,
    )
    feature_path = Path(features_path)
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_out = Path(inventory_path)
    inventory_out.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(inventory_out, index=False)

    features = extract_feature_table(
        data_dir,
        existing_features=feature_path if feature_path.exists() else None,
        manifest_path=manifest_path,
        family_csv=family_csv,
    )
    features.to_csv(feature_path, index=False)

    valid_features = features.copy()
    if "feature_error" in valid_features.columns:
        valid_features = valid_features[valid_features["feature_error"].isna()].copy()
    if valid_features.empty:
        raise RuntimeError(
            "No instances passed MPS feature extraction; cannot create "
            "train/validation/test splits"
        )
    splits, split_info = split_by_group(valid_features, seed=seed)
    split_root = Path(split_dir)
    split_root.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        splits[splits["split"] == split_name].drop(columns=["split"]).to_csv(
            split_root / f"{split_name}.csv", index=False
        )
    splits.to_csv(split_root / "all_splits.csv", index=False)

    report = {
        "validation": validation,
        "features_rows": len(features),
        "valid_feature_rows": len(valid_features),
        "feature_errors": int(
            features.get("feature_error", pd.Series(dtype=object)).notna().sum()
        ),
        "feature_columns": list(features.columns),
        "split": split_info,
        "outputs": {
            "inventory": _portable_project_path(inventory_out),
            "features": _portable_project_path(feature_path),
            "splits_dir": _portable_project_path(split_root),
        },
    }
    report_path = split_root / "dataset_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    split_report = {
        **split_info,
        "outputs": {
            "train": _portable_project_path(split_root / "train.csv"),
            "validation": _portable_project_path(split_root / "validation.csv"),
            "test": _portable_project_path(split_root / "test.csv"),
            "all": _portable_project_path(split_root / "all_splits.csv"),
        },
    }
    (split_root / "split_report.json").write_text(
        json.dumps(split_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
