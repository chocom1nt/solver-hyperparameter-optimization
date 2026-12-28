"""Append normalized solver runs to CSV or SQLite storage."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_col_name(key: str) -> str:
    value = "".join(char if char.isalnum() else "_" for char in key)
    while "__" in value:
        value = value.replace("__", "_")
    return f"param_{value.strip('_')}"


@dataclass(frozen=True)
class ResultWriterConfig:
    """Immutable writer configuration."""

    format: str
    path: str
    param_keys: list[str]


class ResultWriter:
    """Persist run records while retaining compatibility with older schemas."""

    RESULT_TYPES = {
        "experiment_id": "TEXT",
        "run_id": "TEXT",
        "config_hash": "TEXT",
        "seed": "INTEGER",
        "repetition": "INTEGER",
        "time_limit": "REAL",
        "memory_limit_mb": "REAL",
        "threads": "INTEGER",
        "status": "TEXT",
        "is_optimal": "INTEGER",
        "is_proven": "INTEGER",
        "has_solution": "INTEGER",
        "solved": "INTEGER",
        "objective": "REAL",
        "primal_bound": "REAL",
        "dual_bound": "REAL",
        "gap": "REAL",
        "solve_time": "REAL",
        "wall_time": "REAL",
        "cpu_time": "REAL",
        "nodes": "INTEGER",
        "solutions_count": "INTEGER",
        "parameter_errors": "INTEGER",
        "applied_params_json": "TEXT",
        "environment_json": "TEXT",
        "error": "TEXT",
        "timestamp": "TEXT",
    }

    def __init__(
        self,
        output_config: dict[str, Any],
        param_keys: list[str],
    ) -> None:
        output_format = str(output_config.get("format", "csv")).lower()
        if output_format not in {"csv", "sqlite"}:
            raise ValueError(f"Unsupported output format: {output_format}")

        output_path = str(output_config["path"])
        self.cfg = ResultWriterConfig(
            output_format,
            output_path,
            list(param_keys),
        )
        self.param_cols = [_sanitize_col_name(key) for key in self.cfg.param_keys]
        if len(self.param_cols) != len(set(self.param_cols)):
            raise ValueError(
                "Parameter names collide after CSV/SQLite column normalization"
            )

        self.columns = [
            "task_name",
            "solver_name",
            *self.param_cols,
            *self.RESULT_TYPES,
        ]
        output_directory = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_directory, exist_ok=True)

        self.connection: sqlite3.Connection | None = None
        if output_format == "sqlite":
            self.connection = sqlite3.connect(output_path)
            self._ensure_sqlite_schema()
        else:
            self._migrate_csv_schema()

    def _ensure_sqlite_schema(self) -> None:
        assert self.connection is not None
        definitions = [
            '"task_name" TEXT NOT NULL',
            '"solver_name" TEXT NOT NULL',
        ]
        definitions.extend(f'"{col}" TEXT' for col in self.param_cols)
        definitions.extend(
            f'"{col}" {sql_type}'
            for col, sql_type in self.RESULT_TYPES.items()
        )

        self.connection.execute(
            f"CREATE TABLE IF NOT EXISTS results ({', '.join(definitions)})"
        )
        existing = {
            row[1]
            for row in self.connection.execute("PRAGMA table_info(results)")
        }

        # * Schema migration is additive: old experiment rows remain intact.
        for column in self.param_cols:
            if column not in existing:
                self.connection.execute(
                    f'ALTER TABLE results ADD COLUMN "{column}" TEXT'
                )
        for column, sql_type in self.RESULT_TYPES.items():
            if column not in existing:
                self.connection.execute(
                    f'ALTER TABLE results ADD COLUMN "{column}" {sql_type}'
                )
        self.connection.commit()

    def _migrate_csv_schema(self) -> None:
        path = self.cfg.path
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return

        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            old_fields = list(reader.fieldnames or [])
            rows = list(reader)

        if old_fields == self.columns:
            return

        merged_fields = list(dict.fromkeys(old_fields + self.columns))
        temporary_path = path + ".tmp"
        with open(temporary_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=merged_fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
        self.columns = merged_fields

    def write_result(
        self,
        *,
        task_name: str,
        solver_name: str,
        params: dict[str, Any],
        result: dict[str, Any],
        run_metadata: dict[str, Any] | None = None,
    ) -> None:
        metadata = dict(run_metadata or {})
        is_optimal = bool(result.get("is_optimal", result.get("solved", False)))
        has_solution = bool(
            result.get("has_solution", result.get("solved", False))
        )
        row: dict[str, Any] = {
            "task_name": task_name,
            "solver_name": solver_name,
            "experiment_id": metadata.get("experiment_id"),
            "run_id": metadata.get("run_id"),
            "config_hash": metadata.get("config_hash"),
            "seed": result.get("seed", metadata.get("seed")),
            "repetition": metadata.get("repetition"),
            "time_limit": result.get("time_limit", metadata.get("time_limit")),
            "memory_limit_mb": result.get(
                "memory_limit_mb",
                metadata.get("memory_limit_mb"),
            ),
            "threads": result.get("threads", metadata.get("threads", 1)),
            "status": result.get("status"),
            "is_optimal": int(is_optimal),
            "is_proven": int(bool(result.get("is_proven", False))),
            "has_solution": int(has_solution),
            "solved": int(is_optimal),
            "objective": result.get("objective"),
            "primal_bound": result.get("primal_bound"),
            "dual_bound": result.get("dual_bound"),
            "gap": result.get("gap"),
            "solve_time": result.get("solve_time"),
            "wall_time": result.get("wall_time"),
            "cpu_time": result.get("cpu_time"),
            "nodes": result.get("nodes"),
            "solutions_count": result.get("solutions_count"),
            "parameter_errors": result.get("parameter_errors", 0),
            "applied_params_json": json.dumps(
                result.get("applied_params", {}),
                default=str,
                sort_keys=True,
            ),
            "environment_json": json.dumps(
                metadata.get("environment", {}),
                default=str,
                sort_keys=True,
            ),
            "error": result.get("error"),
            "timestamp": _utc_timestamp(),
        }

        for key, column in zip(self.cfg.param_keys, self.param_cols, strict=True):
            row[column] = params.get(key)

        if self.cfg.format == "csv":
            is_new_file = (
                not os.path.exists(self.cfg.path)
                or os.path.getsize(self.cfg.path) == 0
            )
            with open(
                self.cfg.path,
                "a",
                newline="",
                encoding="utf-8",
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=self.columns,
                    extrasaction="ignore",
                )
                if is_new_file:
                    writer.writeheader()
                writer.writerow({key: row.get(key) for key in self.columns})
            return

        if self.connection is None:
            raise RuntimeError("ResultWriter is closed")

        quoted_columns = ", ".join(
            f'"{column}"' for column in self.columns
        )
        placeholders = ", ".join("?" for _ in self.columns)
        values = [row.get(column) for column in self.columns]
        self.connection.execute(
            f"INSERT INTO results ({quoted_columns}) VALUES ({placeholders})",
            values,
        )
        self.connection.commit()

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
