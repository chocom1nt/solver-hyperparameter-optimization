"""Deterministic discovery and filtering of MPS benchmark instances."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)
SUPPORTED_SUFFIXES = (".mps", ".mps.gz")
FILTER_COLUMNS = {
    "min_vars": ("num_vars", "min"),
    "max_vars": ("num_vars", "max"),
    "min_constraints": ("num_constraints", "min"),
    "max_constraints": ("num_constraints", "max"),
    "min_binary": ("num_binary", "min"),
    "max_binary": ("num_binary", "max"),
    "min_integer": ("num_integer", "min"),
    "max_integer": ("num_integer", "max"),
    "min_continuous": ("num_continuous", "min"),
    "max_continuous": ("num_continuous", "max"),
}


def task_name_from_path(path: str | Path) -> str:
    name = Path(path).name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    if name.lower().endswith(".mps"):
        name = name[:-4]
    return name


def discover_tasks(data_dir: str | Path, recursive: bool = True) -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Tasks directory does not exist: {root}")
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path.resolve()
        for path in iterator
        if path.is_file()
        and path.name.lower().endswith(SUPPORTED_SUFFIXES)
    )


def _guess_metadata_csv(data_dir: Path) -> Path | None:
    candidates = [
        data_dir.parent / "processed" / "features.csv",
        data_dir.parent / "features.csv",
        data_dir.parent / "metadata.csv",
        data_dir / "metadata.csv",
    ]
    return next((p for p in candidates if p.exists()), None)


def load_tasks(
    data_dir: str,
    filters: dict[str, Any] | None = None,
    *,
    recursive: bool = True,
    metadata_path: str | None = None,
    strict_filters: bool = False,
) -> list[str]:
    """Discover MPS files, optionally filtering through a feature CSV.

    If filters are supplied but the metadata file or a requested column is
    absent, strict mode raises instead of silently returning an unfiltered set.
    """
    paths = discover_tasks(data_dir, recursive=recursive)
    if not filters:
        return [str(path) for path in paths]

    # ! Missing metadata must never silently turn a filtered request into a
    # ! full benchmark run when strict_filters=True.

    metadata = (
        Path(metadata_path)
        if metadata_path
        else _guess_metadata_csv(Path(data_dir))
    )
    if metadata is None or not metadata.exists():
        message = f"Filters requested but no metadata CSV exists for {data_dir}"
        if strict_filters:
            raise FileNotFoundError(message)
        logger.warning("%s; returning unfiltered tasks", message)
        return [str(p) for p in paths]

    frame = pd.read_csv(metadata)
    if "name" not in frame.columns:
        raise ValueError(f"Metadata file {metadata} must contain a 'name' column")
    task_map = {task_name_from_path(path): str(path) for path in paths}
    frame = frame[frame["name"].astype(str).isin(task_map)]

    for filter_name, value in filters.items():
        if value is None:
            continue
        if filter_name not in FILTER_COLUMNS:
            raise ValueError(f"Unsupported task filter: {filter_name}")
        column, operation = FILTER_COLUMNS[filter_name]
        if column not in frame.columns:
            message = (
                f"Metadata file {metadata} does not contain required "
                f"column {column!r}"
            )
            if strict_filters:
                raise ValueError(message)
            logger.warning("%s; skipping filter %s", message, filter_name)
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if operation == "min":
            frame = frame[numeric >= value]
        else:
            frame = frame[numeric <= value]

    selected = set(frame["name"].astype(str))
    return [task_map[name] for name in sorted(selected)]


def select_tasks(
    data_dir: str,
    filters: dict[str, Any] | None = None,
    *,
    split_file: str | None = None,
    limit: int | None = None,
    sample_seed: int = 42,
    selection: str = "random",
    recursive: bool = True,
    metadata_path: str | None = None,
    strict_filters: bool = False,
) -> list[str]:
    """Load a split and select a deterministic subset of benchmark instances.

    ``limit`` is the requested number of instances, not a second-stage cap.
    Selection is performed after filtering and split selection. ``random``
    gives a reproducible sample; ``smallest`` prioritizes instances with the
    smallest normalized sum of variables, constraints and nonzero coefficients.
    """
    tasks = load_tasks(
        data_dir,
        filters,
        recursive=recursive,
        metadata_path=metadata_path,
        strict_filters=strict_filters,
    )

    if split_file is not None:
        split_path = Path(split_file)
        if not split_path.exists():
            raise FileNotFoundError(f"Requested split file does not exist: {split_path}")
        split_frame = pd.read_csv(split_path)
        if "name" not in split_frame.columns:
            raise ValueError("Split file must contain a 'name' column")
        split_names = set(split_frame["name"].astype(str))
        tasks = [task for task in tasks if task_name_from_path(task) in split_names]

    if selection not in {"random", "smallest"}:
        raise ValueError("tasks.selection must be either 'random' or 'smallest'")

    if limit is not None:
        try:
            parsed_limit = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "tasks.limit must be a positive integer when specified"
            ) from exc
        if isinstance(limit, bool) or parsed_limit != limit or parsed_limit < 1:
            raise ValueError("tasks.limit must be a positive integer when specified")
        limit = parsed_limit

        if len(tasks) > limit:
            if selection == "random":
                tasks = sorted(random.Random(int(sample_seed)).sample(tasks, limit))
            else:
                metadata = (
                    Path(metadata_path)
                    if metadata_path
                    else _guess_metadata_csv(Path(data_dir))
                )
                if metadata is None or not metadata.exists():
                    raise FileNotFoundError(
                        "tasks.selection='smallest' requires a feature CSV; "
                        "expected data/processed/features.csv or metadata_path"
                    )
                frame = pd.read_csv(metadata)
                required = {"name", "num_vars", "num_constraints"}
                missing = required.difference(frame.columns)
                if missing:
                    raise ValueError(
                        f"Feature CSV {metadata} is missing columns: "
                        + ", ".join(sorted(missing))
                    )
                task_names = {task_name_from_path(task) for task in tasks}
                frame = frame[frame["name"].astype(str).isin(task_names)].copy()
                score_columns = ["num_vars", "num_constraints"]
                if "num_nonzeros" in frame.columns:
                    score_columns.append("num_nonzeros")
                for column in score_columns:
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
                    maximum = frame[column].max()
                    frame[column] = (
                        frame[column] / maximum
                        if maximum and maximum > 0
                        else 0.0
                    )
                frame["_size_score"] = frame[score_columns].fillna(
                    float("inf")
                ).sum(axis=1)
                ordered_names = frame.sort_values(
                    ["_size_score", "name"], kind="stable"
                )["name"].astype(str).tolist()
                task_map = {task_name_from_path(task): task for task in tasks}
                tasks = [
                    task_map[name]
                    for name in ordered_names
                    if name in task_map
                ][:limit]

    return sorted(tasks) if selection == "random" else tasks
