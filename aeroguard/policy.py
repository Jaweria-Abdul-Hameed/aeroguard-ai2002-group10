"""Run-to-failure maintenance policy simulation for AeroGuard.

Simulates an operational maintenance policy along full run-to-failure engine trajectories
as specified in ``docs/SPEC.md`` §11 and §13.

For each engine with last cycle T (where failure occurs after cycle T):
- Walk cycles t = 1..T in ascending order.
- Pull at the first cycle t whose action is ``PULL NOW`` (decision RUL <= PULL_THRESHOLD).
- If pulled: wasted = T - t (uncapped flight cycles), failures = 0.
- If never pulled: failure = 1, wasted = 0.
- Total cost: cost_wasted * sum(wasted) + cost_failure * failures.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from aeroguard.config import (
    ACTIONS,
    POLICY_COST_FAILURE,
    POLICY_COST_WASTED_CYCLE,
    PULL_THRESHOLD,
)

logger = logging.getLogger(__name__)

__all__ = [
    "evaluate_policy_cost",
    "simulate_policy",
]


def _validate_cost_scalar(value: float, name: str) -> float:
    """Validate that a cost parameter is a finite, non-negative real scalar."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric scalar, not bool.")
    try:
        val_f = float(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}.") from err
    if not math.isfinite(val_f) or val_f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}.")
    return val_f


def evaluate_policy_cost(
    total_wasted_cycles: float,
    failures: int,
    cost_wasted: float = POLICY_COST_WASTED_CYCLE,
    cost_failure: float = POLICY_COST_FAILURE,
) -> float:
    """Compute total policy cost from wasted cycles and in-service failures.

    Args:
        total_wasted_cycles: Sum of discarded remaining life cycles across engines.
        failures: Count of unprevented in-service failures.
        cost_wasted: Cost per wasted cycle of engine life (defaults to
            ``POLICY_COST_WASTED_CYCLE``).
        cost_failure: Cost penalty per in-service failure (defaults to
            ``POLICY_COST_FAILURE``).

    Returns:
        Total policy cost as a ``float``.
    """
    c_w = _validate_cost_scalar(cost_wasted, "cost_wasted")
    c_f = _validate_cost_scalar(cost_failure, "cost_failure")
    if failures < 0:
        raise ValueError(f"failures must be non-negative, got {failures}.")
    if total_wasted_cycles < 0.0:
        raise ValueError(f"total_wasted_cycles must be non-negative, got {total_wasted_cycles}.")
    return float(c_w * total_wasted_cycles + c_f * failures)


def simulate_policy(
    trajectories: pd.DataFrame,
    rul_col: str,
    cost_wasted: float = POLICY_COST_WASTED_CYCLE,
    cost_failure: float = POLICY_COST_FAILURE,
    pull_threshold: float = float(PULL_THRESHOLD),
) -> dict[str, Any]:
    """Simulate run-to-failure maintenance policy along full engine trajectories.

    For each engine with last cycle ``T``, iterates through cycles ``t = 1..T``
    and pulls at the first cycle where the maintenance action is ``PULL NOW``
    (either when ``trajectories[rul_col] <= pull_threshold`` or when the column
    contains action strings matching ``ACTIONS[0]``).

    If pulled at cycle ``t``:
        wasted = T - t, failures = 0.
    If never pulled by cycle ``T``:
        wasted = 0, failures = 1.

    Args:
        trajectories: DataFrame containing at least ``"engine_id"``, ``"cycle"``,
            and ``rul_col`` columns (plus optional ``"last_cycle"``).
        rul_col: Name of column containing per-cycle decision RUL predictions,
            point RUL estimates, true RUL, or action strings.
        cost_wasted: Cost units per wasted cycle of life (defaults to
            ``POLICY_COST_WASTED_CYCLE``).
        cost_failure: Cost penalty per in-service failure (defaults to
            ``POLICY_COST_FAILURE``).
        pull_threshold: Decision RUL threshold for triggering ``PULL NOW``
            (defaults to ``float(PULL_THRESHOLD)``).

    Returns:
        Dictionary with keys:
            - ``"n_engines"``: Total number of evaluated engines (``int``).
            - ``"failures"``: Count of in-service failures (``int``).
            - ``"failure_rate"``: Fraction of engines that failed (``float``).
            - ``"mean_wasted_cycles"``: Average wasted cycles per engine (``float``).
            - ``"total_wasted_cycles"``: Sum of wasted cycles across engines (``float``).
            - ``"total_cost"``: Total policy cost (``float``).
            - ``"cost_per_engine"``: Average cost per engine (``float``).
            - ``"pull_cycles"``: Dictionary mapping ``engine_id`` to pull cycle
              (``int``) or ``None`` if failed.

    Raises:
        TypeError: If ``trajectories`` is not a DataFrame or cost parameters are invalid.
        KeyError: If ``engine_id``, ``cycle``, or ``rul_col`` is missing from ``trajectories``.
    """
    if not isinstance(trajectories, pd.DataFrame):
        raise TypeError(f"trajectories must be a pd.DataFrame, got {type(trajectories).__name__}.")

    c_w = _validate_cost_scalar(cost_wasted, "cost_wasted")
    c_f = _validate_cost_scalar(cost_failure, "cost_failure")
    threshold = _validate_cost_scalar(pull_threshold, "pull_threshold")

    required_cols = {"engine_id", "cycle", rul_col}
    missing_cols = required_cols - set(trajectories.columns)
    if missing_cols:
        raise KeyError(
            f"trajectories DataFrame missing required column(s): {sorted(missing_cols)}."
        )

    if trajectories.empty:
        return {
            "n_engines": 0,
            "failures": 0,
            "failure_rate": 0.0,
            "mean_wasted_cycles": 0.0,
            "total_wasted_cycles": 0.0,
            "total_cost": 0.0,
            "cost_per_engine": 0.0,
            "pull_cycles": {},
        }

    pull_action_str = ACTIONS[0]  # "PULL NOW"
    has_last_cycle_col = "last_cycle" in trajectories.columns

    failures = 0
    total_wasted_cycles = 0.0
    pull_cycles: dict[Any, int | None] = {}

    grouped = trajectories.groupby("engine_id", sort=True)
    n_engines = len(grouped)

    for engine_id, grp in grouped:
        if not grp["cycle"].is_monotonic_increasing:
            grp = grp.sort_values("cycle", kind="mergesort")

        if has_last_cycle_col:
            raw_last = grp["last_cycle"].iloc[0]
            if pd.isna(raw_last):
                last_cycle = int(grp["cycle"].max())
            else:
                last_cycle = int(raw_last)
        else:
            last_cycle = int(grp["cycle"].max())

        # Evaluate cycles up to the failure horizon last_cycle
        valid_rows = grp[grp["cycle"] <= last_cycle]
        if valid_rows.empty:
            valid_rows = grp

        cycles = valid_rows["cycle"].to_numpy(dtype=np.int64)
        rul_vals = valid_rows[rul_col].to_numpy()

        # Check if values are action strings or numeric RUL predictions
        is_str_col = isinstance(rul_vals[0], str) or isinstance(
            valid_rows[rul_col].dtype, pd.CategoricalDtype
        )
        if is_str_col:
            is_pull = rul_vals == pull_action_str
        else:
            is_pull = np.asarray(rul_vals, dtype=np.float64) <= threshold

        pull_indices = np.flatnonzero(is_pull)

        if pull_indices.size > 0:
            first_pull_idx = int(pull_indices[0])
            pulled_cycle = int(cycles[first_pull_idx])
            wasted = float(max(0, last_cycle - pulled_cycle))
            pull_cycles[engine_id] = pulled_cycle
            total_wasted_cycles += wasted
        else:
            pull_cycles[engine_id] = None
            failures += 1

    failure_rate = float(failures / n_engines) if n_engines > 0 else 0.0
    mean_wasted = float(total_wasted_cycles / n_engines) if n_engines > 0 else 0.0
    total_cost = float(c_w * total_wasted_cycles + c_f * failures)
    cost_per_engine = float(total_cost / n_engines) if n_engines > 0 else 0.0

    return {
        "n_engines": int(n_engines),
        "failures": int(failures),
        "failure_rate": failure_rate,
        "mean_wasted_cycles": mean_wasted,
        "total_wasted_cycles": float(total_wasted_cycles),
        "total_cost": total_cost,
        "cost_per_engine": cost_per_engine,
        "pull_cycles": pull_cycles,
    }
