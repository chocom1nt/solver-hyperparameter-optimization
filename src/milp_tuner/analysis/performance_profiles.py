"""Dolan–Moré performance profiles with support for repeated runs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from milp_tuner.analysis.metrics import _proven_mask


def _default_method_column(data: pd.DataFrame) -> pd.Series:
    if "solver_name" not in data.columns:
        raise ValueError("Expected solver_name or method column")

    parameter_columns = [
        column for column in data.columns if column.startswith("param_")
    ]
    if not parameter_columns:
        return data["solver_name"].astype(str)

    parameter_values = data[parameter_columns].astype(str).agg(",".join, axis=1)
    return data["solver_name"].astype(str) + "|" + parameter_values


def performance_profile(
    data: pd.DataFrame,
    metric: str = "solve_time",
) -> pd.DataFrame:
    """Compute profiles, aggregating repeated runs by median runtime.

    Tasks on which no method proved a terminal status are excluded from the
    standard Dolan–Moré denominator and should be reported separately.
    """
    empty = pd.DataFrame(columns=["tau", "method", "fraction"])
    if data.empty:
        return empty
    if not {"task_name", metric}.issubset(data.columns):
        raise ValueError(f"DataFrame must contain task_name and {metric}")

    frame = data.copy()
    if "method" not in frame:
        frame["method"] = _default_method_column(frame)

    proven = _proven_mask(frame)
    frame["_time"] = pd.to_numeric(frame[metric], errors="coerce")
    invalid_runtime = frame["_time"].isna() | (frame["_time"] <= 0)
    frame.loc[~proven | invalid_runtime, "_time"] = np.inf

    # * Treat all repetitions of a task/configuration as one observation.
    frame = frame.groupby(
        ["task_name", "method"],
        as_index=False,
    )["_time"].median()
    best = frame.groupby("task_name")["_time"].min()
    best = best[np.isfinite(best)]
    if best.empty:
        return empty

    frame = frame[frame["task_name"].isin(best.index)]
    ratios = []
    for _, row in frame.iterrows():
        best_time = float(best.loc[row["task_name"]])
        runtime = float(row["_time"])
        if np.isfinite(runtime) and best_time > 0:
            ratios.append(runtime / best_time)

    tau_max = max(1.0, max(ratios, default=1.0))
    taus = np.unique(np.round(np.linspace(1.0, tau_max, 50), 6))
    methods = sorted(frame["method"].unique())
    rows = []
    task_count = len(best)

    for method in methods:
        subset = frame[frame["method"] == method].set_index("task_name")["_time"]
        runtimes = subset.reindex(best.index).fillna(np.inf)
        ratios_by_task = runtimes / best
        for tau in taus:
            fraction = float((ratios_by_task <= tau).sum() / task_count)
            rows.append(
                {
                    "tau": float(tau),
                    "method": str(method),
                    "fraction": fraction,
                }
            )

    return pd.DataFrame(rows)


def plot_performance_profile(
    profile_data: pd.DataFrame,
    ax: Any = None,
):
    """Plot an already calculated performance profile."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    if profile_data.empty:
        ax.set_title("No proven solves available for performance profile")
        return ax

    for method, group in profile_data.groupby("method"):
        ax.plot(group["tau"], group["fraction"], label=str(method), linewidth=2)

    ax.set_xlabel(r"Performance ratio $\\tau$")
    ax.set_ylabel("Fraction of solved instances")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax
