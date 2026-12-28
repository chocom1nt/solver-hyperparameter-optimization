"""Metrics for comparing MILP solver configurations."""

from __future__ import annotations

import math

import pandas as pd

_PROVEN_STATUSES = {"optimal", "infeasible", "unbounded", "inforunbd"}


def gap(
    obtained: float | None,
    best_known: float | None,
    objective_sense: str = "min",
) -> float | None:
    """Return relative deviation from a reference objective for min/max."""
    if obtained is None or best_known is None:
        return None

    sense = objective_sense.strip().lower()
    if sense not in {"min", "max"}:
        raise ValueError("objective_sense must be 'min' or 'max'")

    obtained_value = float(obtained)
    best_value = float(best_known)
    if not math.isfinite(obtained_value) or not math.isfinite(best_value):
        return None

    if sense == "min":
        difference = obtained_value - best_value
    else:
        difference = best_value - obtained_value

    denominator = max(abs(best_value), 1e-12)
    return max(0.0, difference) / denominator


def _proven_mask(data: pd.DataFrame) -> pd.Series:
    """Return a boolean mask for rows with a proven terminal status."""
    if "status" in data:
        statuses = data["status"].astype(str).str.strip().str.lower()
        status_mask = statuses.isin(_PROVEN_STATUSES)
    else:
        status_mask = pd.Series(False, index=data.index)

    if "is_proven" in data:
        values = pd.to_numeric(data["is_proven"], errors="coerce")
        return values.fillna(status_mask.astype(int)).eq(1)

    if "is_optimal" in data:
        values = pd.to_numeric(data["is_optimal"], errors="coerce")
        optimal_mask = (
            data["status"].astype(str).str.strip().str.lower().eq("optimal")
            if "status" in data
            else pd.Series(False, index=data.index)
        )
        return values.fillna(optimal_mask.astype(int)).eq(1)

    if "solved" in data:
        values = pd.to_numeric(data["solved"], errors="coerce")
        return values.fillna(status_mask.astype(int)).eq(1)

    return status_mask


def _optimal_mask(data: pd.DataFrame) -> pd.Series:
    """Return a boolean mask for rows proving optimality."""
    status_mask = (
        data["status"].astype(str).str.strip().str.lower().eq("optimal")
        if "status" in data
        else pd.Series(False, index=data.index)
    )
    if "is_optimal" not in data:
        if "solved" in data:
            return pd.to_numeric(data["solved"], errors="coerce").fillna(0).eq(1)
        return status_mask

    values = pd.to_numeric(data["is_optimal"], errors="coerce")
    return values.fillna(status_mask.astype(int)).eq(1)


def success_rate(data: pd.DataFrame) -> float:
    """Return the percentage of instances whose optimality was proven."""
    if data.empty:
        return 0.0
    return 100.0 * float(_optimal_mask(data).sum()) / float(len(data))


def resolved_rate(data: pd.DataFrame) -> float:
    """Return the percentage of instances with a proven terminal status."""
    if data.empty:
        return 0.0
    return 100.0 * float(_proven_mask(data).sum()) / float(len(data))


def par10_from_frame(data: pd.DataFrame, time_limit: float) -> float:
    """Compute PAR-10 over rows, penalizing every non-proven run."""
    if data.empty:
        return float("nan")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be finite and positive")

    metric_column = "solve_time" if "solve_time" in data else "wall_time"
    times = pd.to_numeric(data[metric_column], errors="coerce")
    penalty = 10.0 * float(time_limit)
    times = times.fillna(penalty)
    values = times.where(_proven_mask(data), penalty)
    values = values.clip(lower=0, upper=penalty)
    return float(values.mean())
