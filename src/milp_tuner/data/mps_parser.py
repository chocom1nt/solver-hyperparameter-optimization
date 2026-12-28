"""Lightweight parser for linear MPS files used for pre-solve feature extraction.

The parser supports the standard ROWS, COLUMNS, RHS, RANGES, BOUNDS and
OBJSENSE sections, including integer marker records and .mps.gz inputs. It is
intended for descriptive features, not as a replacement for a production MPS
reader. SCIP remains the source of truth for solving and validation.
"""

from __future__ import annotations

import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import TextIO


_SECTION_NAMES = {
    "NAME",
    "ROWS",
    "COLUMNS",
    "RHS",
    "RANGES",
    "BOUNDS",
    "OBJSENSE",
    "OBJNAME",
    "ENDATA",
    "SOS",
    "QMATRIX",
    "QUADOBJ",
    "QSECTION",
    "INDICATORS",
    "LAZYCONS",
    "USERCUTS",
}


def _open_text(path: str | Path) -> TextIO:
    path = str(path)
    if path.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _finite_abs_stats(
    values: list[float],
    prefix: str,
) -> dict[str, float | int | None]:
    clean = [
        abs(float(value))
        for value in values
        if math.isfinite(float(value)) and abs(float(value)) > 0
    ]
    if not clean:
        return {
            f"{prefix}_abs_min": None,
            f"{prefix}_abs_mean": None,
            f"{prefix}_abs_max": None,
        }
    return {
        f"{prefix}_abs_min": min(clean),
        f"{prefix}_abs_mean": sum(clean) / len(clean),
        f"{prefix}_abs_max": max(clean),
    }


def parse_mps_metadata(path: str | Path) -> dict:
    """Parse structural features from an MPS or compressed MPS file."""
    rows: dict[str, str] = {}
    row_rhs: dict[str, float] = {}
    row_counts: Counter[str] = Counter()
    col_counts: Counter[str] = Counter()
    matrix_coeffs: list[float] = []
    objective_coeffs: list[float] = []
    variables: set[str] = set()
    integer_variables: set[str] = set()
    bounds: dict[str, list[float]] = defaultdict(lambda: [0.0, math.inf])
    binary_variables: set[str] = set()
    section = ""
    objective_row: str | None = None
    obj_sense = "min"
    integer_mode = False
    model_name = Path(str(path)).name
    if model_name.lower().endswith(".gz"):
        model_name = model_name[:-3]
    if model_name.lower().endswith(".mps"):
        model_name = model_name[:-4]

    with _open_text(path) as stream:
        for raw_line in stream:
            line = raw_line.rstrip("\r\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("*"):
                continue
            tokens = stripped.split()
            if not tokens:
                continue

            first_upper = tokens[0].upper()
            # OBJSENSE may be written as "OBJSENSE MAX" or as a section.
            if first_upper in _SECTION_NAMES:
                if first_upper == "OBJSENSE" and len(tokens) > 1:
                    obj_sense = "max" if tokens[1].upper().startswith("MAX") else "min"
                    section = "OBJSENSE"
                    continue
                section = first_upper
                if section == "ENDATA":
                    break
                if section == "OBJNAME" and len(tokens) > 1:
                    objective_row = tokens[1]
                continue

            if section == "OBJSENSE":
                if first_upper.startswith("MAX"):
                    obj_sense = "max"
                elif first_upper.startswith("MIN"):
                    obj_sense = "min"
                continue

            if section == "ROWS":
                if len(tokens) >= 2:
                    row_type, row_name = tokens[0].upper(), tokens[1]
                    rows[row_name] = row_type
                    if row_type == "N" and objective_row is None:
                        objective_row = row_name
                continue

            if section == "COLUMNS":
                if "MARKER" in stripped.upper():
                    upper = stripped.upper()
                    if "INTORG" in upper:
                        integer_mode = True
                    elif "INTEND" in upper:
                        integer_mode = False
                    continue
                if len(tokens) < 3:
                    continue
                var_name = tokens[0]
                variables.add(var_name)
                _ = bounds[var_name]  # MPS default bounds: lower 0, upper +infinity.
                if integer_mode:
                    integer_variables.add(var_name)
                pairs = tokens[1:]
                for i in range(0, len(pairs) - 1, 2):
                    row_name = pairs[i]
                    try:
                        value = float(pairs[i + 1].replace("D", "E").replace("d", "e"))
                    except ValueError:
                        continue
                    if not math.isfinite(value) or value == 0.0:
                        continue
                    if row_name == objective_row or rows.get(row_name) == "N":
                        objective_coeffs.append(value)
                    elif row_name in rows:
                        matrix_coeffs.append(value)
                        row_counts[row_name] += 1
                        col_counts[var_name] += 1
                continue

            if section == "RHS":
                if len(tokens) >= 3:
                    pairs = tokens[1:]
                    for i in range(0, len(pairs) - 1, 2):
                        try:
                            rhs_value = pairs[i + 1].replace("D", "E")
                            row_rhs[pairs[i]] = float(rhs_value.replace("d", "e"))
                        except ValueError:
                            pass
                continue

            if section == "BOUNDS":
                if len(tokens) < 3:
                    continue
                bound_type = tokens[0].upper()
                var_name = tokens[2]
                variables.add(var_name)
                if len(tokens) > 3:
                    try:
                        raw_value = tokens[3].replace("D", "E")
                        bound_value = float(raw_value.replace("d", "e"))
                    except ValueError:
                        bound_value = None
                else:
                    bound_value = None

                if bound_type == "BV":
                    bounds[var_name] = [0.0, 1.0]
                    integer_variables.add(var_name)
                    binary_variables.add(var_name)
                elif bound_type in {"LI", "UI", "SI"}:
                    integer_variables.add(var_name)
                    if bound_value is not None:
                        if bound_type in {"LI", "SI"}:
                            bounds[var_name][0] = bound_value
                        if bound_type == "UI":
                            bounds[var_name][1] = bound_value
                elif bound_type == "LO" and bound_value is not None:
                    bounds[var_name][0] = bound_value
                elif bound_type == "UP" and bound_value is not None:
                    bounds[var_name][1] = bound_value
                elif bound_type == "FX" and bound_value is not None:
                    bounds[var_name] = [bound_value, bound_value]
                elif bound_type == "FR":
                    bounds[var_name] = [-math.inf, math.inf]
                elif bound_type == "MI":
                    bounds[var_name][0] = -math.inf
                elif bound_type == "PL":
                    bounds[var_name][1] = math.inf
                elif bound_type == "SC" and bound_value is not None:
                    bounds[var_name][0] = bound_value
                continue

    constraint_rows = {
        name: kind
        for name, kind in rows.items()
        if kind in {"L", "G", "E"}
    }
    row_nnz = [row_counts[name] for name in constraint_rows]
    col_nnz = [col_counts[name] for name in variables]
    num_vars = len(variables)
    num_constraints = len(constraint_rows)
    num_nonzeros = len(matrix_coeffs)
    integer_variables |= binary_variables
    num_binary = len(binary_variables)
    num_integer = len(integer_variables - binary_variables)
    num_continuous = max(0, num_vars - num_binary - num_integer)
    rhs_values = [row_rhs[r] for r in constraint_rows if r in row_rhs]

    # Percentile is implemented without requiring NumPy.
    sorted_rows = sorted(row_nnz)
    p95_index = math.ceil(0.95 * len(sorted_rows)) - 1
    p95_row = sorted_rows[min(len(sorted_rows) - 1, p95_index)] if sorted_rows else 0

    result = {
        "name": model_name,
        "num_vars": num_vars,
        "num_binary": num_binary,
        "num_integer": num_integer,
        "num_continuous": num_continuous,
        "num_constraints": num_constraints,
        "num_eq_constraints": sum(v == "E" for v in constraint_rows.values()),
        "num_le_constraints": sum(v == "L" for v in constraint_rows.values()),
        "num_ge_constraints": sum(v == "G" for v in constraint_rows.values()),
        "num_nonzeros": num_nonzeros,
        "matrix_density": (
            num_nonzeros / (num_vars * num_constraints)
            if num_vars and num_constraints
            else 0.0
        ),
        "row_nnz_mean": (sum(row_nnz) / len(row_nnz)) if row_nnz else 0.0,
        "row_nnz_max": max(row_nnz, default=0),
        "row_nnz_p95": p95_row,
        "col_nnz_mean": (sum(col_nnz) / len(col_nnz)) if col_nnz else 0.0,
        "col_nnz_max": max(col_nnz, default=0),
        "obj_sense": obj_sense,
        "num_rhs_values": len(rhs_values),
        "num_finite_lower_bounds": sum(math.isfinite(v[0]) for v in bounds.values()),
        "num_finite_upper_bounds": sum(math.isfinite(v[1]) for v in bounds.values()),
    }
    result.update(_finite_abs_stats(matrix_coeffs, "matrix_coeff"))
    result.update(_finite_abs_stats(objective_coeffs, "objective_coeff"))
    result.update(_finite_abs_stats(rhs_values, "rhs"))
    return result
