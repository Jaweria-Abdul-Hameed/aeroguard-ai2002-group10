"""Cost-aware maintenance decision rule for AeroGuard.

Converts calibrated lower-quantile RUL curves into a risk-adjusted decision RUL
and an operational maintenance action (``PULL NOW``, ``PLAN SOON``, or
``SAFE TO FLY``) as specified in ``docs/SPEC.md`` §10 and §13. Used by offline
decision evaluation, policy simulation, inference, and the Streamlit app.

Newsvendor justification: under asymmetric linear cost ``E[R*(yhat-y)+ + (y-yhat)+]``,
over-estimating RUL costs ``R`` times as much per cycle as under-estimating it, so the
cost-minimising point decision is the ``tau*(R) = 1 / (1 + R)`` predictive quantile.
Because this asymmetric cost matches pinball loss, quantile training aligns directly with decisions.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from aeroguard.config import (
    ACTIONS,
    MEDIAN_INDEX,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    QUANTILES,
    R_MIN,
)

logger = logging.getLogger(__name__)

_LOWER_TAUS: tuple[float, ...] = tuple(float(q) for q in QUANTILES[: MEDIAN_INDEX + 1])
_TAU_MIN: float = _LOWER_TAUS[0]
_TAU_MAX: float = _LOWER_TAUS[-1]
_QUANTILE_TOL: float = 1e-6
_PULL_ACTION, _PLAN_ACTION, _SAFE_ACTION = ACTIONS

__all__ = [
    "action_from_rul",
    "decision_quantile",
    "decision_rul",
    "explain_tau",
    "true_action",
]


def _validate_cost_ratio(R: float) -> float:  # noqa: N803
    """Validate that cost ratio ``R`` is a finite real scalar with ``R >= R_MIN``."""
    if isinstance(R, (bool, np.bool_)):
        raise TypeError("R must be a real scalar, not bool.")
    r_val = float(R)
    if not math.isfinite(r_val) or r_val < R_MIN:
        raise ValueError(f"Cost ratio R must be finite and >= {R_MIN}, got {R!r}.")
    return r_val


def _lookup_curve_array(
    lower_curve: Mapping[float, ArrayLike],
    tau: float,
) -> np.ndarray:
    """Extract and validate a 1D finite ``float64`` array for quantile ``tau``."""
    matches: list[ArrayLike] = []
    for key, val in lower_curve.items():
        if isinstance(key, (bool, np.bool_)):
            continue
        try:
            key_f = float(key)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(key_f) and math.isclose(
            key_f, tau, rel_tol=0.0, abs_tol=_QUANTILE_TOL
        ):
            matches.append(val)

    if len(matches) == 1:
        raw = matches[0]
    elif len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate keys in lower_curve matching tau={tau}.")
    else:
        raise KeyError(f"Missing quantile {tau} in lower_curve.")

    if isinstance(raw, (bool, np.bool_)) or np.asarray(raw).dtype == bool:
        raise TypeError(f"lower_curve[{tau}] must contain numeric values, not bool.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"lower_curve[{tau}] must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"lower_curve[{tau}] must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"lower_curve[{tau}] must contain only finite values.")
    return arr


def decision_quantile(R: float) -> float:  # noqa: N803
    """Compute the Bayes-optimal decision quantile ``tau*(R) = 1 / (1 + R)``.

    The result is clamped to the calibrated lower-quantile range
    ``[QUANTILES[0], QUANTILES[MEDIAN_INDEX]]`` per ``docs/SPEC.md`` §10.

    Args:
        R: Ratio of over-estimation cost per cycle to under-estimation cost per
            cycle (must be finite with ``R >= R_MIN``).

    Returns:
        Clamped decision quantile level ``tau*`` in ``[QUANTILES[0], QUANTILES[MEDIAN_INDEX]]``.

    Raises:
        TypeError: If ``R`` is a boolean or cannot be converted to a float.
        ValueError: If ``R`` is non-finite or strictly less than ``R_MIN``.
    """
    r_val = _validate_cost_ratio(R)
    tau = 1.0 / (1.0 + r_val)
    clamped = max(_TAU_MIN, min(_TAU_MAX, tau))
    logger.debug("Computed decision quantile tau*=%.6f for R=%.4f", clamped, r_val)
    return clamped


def decision_rul(
    lower_curve: Mapping[float, ArrayLike],
    R: float,  # noqa: N803
) -> np.ndarray:
    """Interpolate each row's calibrated lower-quantile curve at ``tau*(R)``.

    Performs vectorised piecewise-linear interpolation identical to row-wise
    ``np.interp(tau*, taus, row)`` with ascending quantile levels
    ``QUANTILES[:MEDIAN_INDEX + 1]`` per ``docs/SPEC.md`` §10.

    Args:
        lower_curve: Mapping from lower quantile levels (including median, e.g.
            from :func:`aeroguard.calibration.apply_lower_quantile_shifts`) to
            1D finite numeric arrays of identical shape ``(N,)``.
        R: Cost ratio (finite, ``R >= R_MIN``).

    Returns:
        1D ``float64`` NumPy array of shape ``(N,)`` with decision RUL in cycles.

    Raises:
        TypeError: If ``lower_curve`` is not a mapping, ``R`` is invalid, or any
            curve entry has boolean values.
        KeyError: If any required quantile level in ``QUANTILES[:MEDIAN_INDEX + 1]``
            is absent from ``lower_curve``.
        ValueError: If ``R < R_MIN``, any curve array is empty, non-1D,
            non-finite, or curve arrays have mismatched lengths.
    """
    if not isinstance(lower_curve, Mapping):
        raise TypeError(f"lower_curve must be a mapping, got {type(lower_curve).__name__}.")

    tau_star = decision_quantile(R)
    columns = [_lookup_curve_array(lower_curve, tau) for tau in _LOWER_TAUS]
    n_rows = columns[0].shape[0]
    for tau, col in zip(_LOWER_TAUS[1:], columns[1:], strict=True):
        if col.shape[0] != n_rows:
            raise ValueError(
                f"Length mismatch in lower_curve: tau={_LOWER_TAUS[0]} has {n_rows} rows, "
                f"but tau={tau} has {col.shape[0]} rows."
            )

    curve_matrix = np.column_stack(columns)
    taus = np.asarray(_LOWER_TAUS, dtype=np.float64)

    # Locate the unique ascending bracket [taus[idx], taus[idx + 1]] containing tau_star
    # and apply NumPy's exact slope formula across all N rows at once (ascending xp).
    idx = int(np.searchsorted(taus, tau_star, side="right")) - 1
    idx = min(max(idx, 0), taus.size - 2)
    if tau_star == taus[idx]:
        return curve_matrix[:, idx].copy()
    if tau_star == taus[idx + 1]:
        return curve_matrix[:, idx + 1].copy()

    slopes = (curve_matrix[:, idx + 1] - curve_matrix[:, idx]) / (taus[idx + 1] - taus[idx])
    return curve_matrix[:, idx] + slopes * (tau_star - taus[idx])


def action_from_rul(rul: ArrayLike | float) -> np.ndarray | str:
    """Map scalar or array RUL values (in cycles) to operational maintenance actions.

    Applies the thresholds from ``aeroguard.config`` (``docs/SPEC.md`` §10):
    ``rul <= PULL_THRESHOLD`` -> ``PULL NOW``;
    ``PULL_THRESHOLD < rul <= PLAN_THRESHOLD`` -> ``PLAN SOON``;
    ``rul > PLAN_THRESHOLD`` -> ``SAFE TO FLY``.

    Args:
        rul: Scalar RUL value or array-like of finite RUL values in cycles.

    Returns:
        Python ``str`` when ``rul`` is a 0-D scalar, or a ``np.ndarray`` of
        Unicode strings with the same shape as ``rul``.

    Raises:
        TypeError: If ``rul`` is boolean or contains boolean values.
        ValueError: If ``rul`` contains non-finite (``NaN`` or ``Inf``) values.
    """
    if isinstance(rul, (bool, np.bool_)):
        raise TypeError("rul must be a real number or numeric array, not bool.")
    raw_arr = np.asarray(rul)
    if raw_arr.dtype == bool:
        raise TypeError("rul must contain numeric values, not bool.")

    arr = np.asarray(raw_arr, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("rul must contain only finite values.")

    actions = np.where(
        arr <= PULL_THRESHOLD,
        _PULL_ACTION,
        np.where(arr <= PLAN_THRESHOLD, _PLAN_ACTION, _SAFE_ACTION),
    )
    if arr.ndim == 0:
        return str(actions.item())
    return actions


def true_action(y_capped: ArrayLike | float) -> np.ndarray | str:
    """Map true capped RUL values to ground-truth maintenance actions.

    Uses the exact same thresholds as :func:`action_from_rul` per
    ``docs/SPEC.md`` §10.

    Args:
        y_capped: Scalar or array-like of true capped RUL values in cycles.

    Returns:
        Python ``str`` when ``y_capped`` is a 0-D scalar, or a ``np.ndarray`` of
        Unicode strings with the same shape as ``y_capped``.

    Raises:
        TypeError: If ``y_capped`` is boolean or contains boolean values.
        ValueError: If ``y_capped`` contains non-finite values.
    """
    return action_from_rul(y_capped)


def explain_tau(R: float) -> str:  # noqa: N803
    """Return one plain-language sentence explaining the cost quantile for ``R``.

    Args:
        R: Cost ratio (finite, ``R >= R_MIN``).

    Returns:
        Human-readable summary sentence matching ``docs/SPEC.md`` §10 and §14.

    Raises:
        TypeError: If ``R`` is a boolean or cannot be converted to a float.
        ValueError: If ``R`` is non-finite or strictly less than ``R_MIN``.
    """
    r_val = _validate_cost_ratio(R)
    tau = decision_quantile(r_val)
    return (
        f"Late removal is {r_val:g}× as costly as early removal → "
        f"AeroGuard plans with a pessimistic estimate (τ* = {tau:.2f}) "
        f"that the true RUL exceeds with probability ≈ {1.0 - tau:.1%}."
    )
