"""Conformalized Quantile Regression (CQR) calibration for prediction intervals and curves.

This module implements two-sided split CQR interval calibration and one-sided
conformal lower-quantile shifts as specified in ``docs/SPEC.md`` §9 and §13,
following Romano, Patterson, and Candes (2019), "Conformalized quantile
regression" (NeurIPS 2019). Used by ``aeroguard.calibrate`` and
``aeroguard.inference`` to guarantee finite-sample empirical coverage on
exchangeable data and construct calibrated cost-aware lower decision curves.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from aeroguard.config import CQR_ALPHA, MEDIAN_INDEX, QUANTILES

logger = logging.getLogger(__name__)

_QUANTILE_TOL: float = 1e-6
_MEDIAN_TAU: float = float(QUANTILES[MEDIAN_INDEX])

__all__ = [
    "apply_cqr_interval",
    "apply_lower_quantile_shifts",
    "fit_cqr_interval",
    "fit_lower_quantile_shifts",
]


def _to_1d_finite_array(values: ArrayLike, name: str) -> np.ndarray:
    """Convert an array-like input to a non-empty 1D finite float64 NumPy array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _to_finite_scalar(value: float, name: str) -> float:
    """Validate and convert a scalar numeric parameter to a finite Python float."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar, not bool.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return scalar


def _normalize_quantile_level(tau: float) -> float:
    """Snap floating-point quantile levels within tolerance to configured ``QUANTILES``."""
    tau_f = _to_finite_scalar(tau, "quantile")
    for ref in QUANTILES:
        ref_f = float(ref)
        if math.isclose(tau_f, ref_f, rel_tol=0.0, abs_tol=_QUANTILE_TOL):
            return ref_f
    return tau_f


def _validate_quantiles(quantiles: Sequence[float]) -> list[float]:
    """Validate quantile levels lie strictly in ``(0, 1)`` without duplicates."""
    taus = [_normalize_quantile_level(q) for q in quantiles]
    if not taus:
        raise ValueError("quantiles must not be empty.")
    for tau in taus:
        if tau <= 0.0 or tau >= 1.0:
            raise ValueError(f"Each quantile level must lie strictly in (0, 1), got {tau}.")
    sorted_taus = sorted(taus)
    for prev, curr in zip(sorted_taus, sorted_taus[1:], strict=False):
        if math.isclose(prev, curr, rel_tol=0.0, abs_tol=_QUANTILE_TOL):
            raise ValueError(f"quantiles must not contain duplicate levels: {taus}.")
    return taus


def _validate_quantile_matrix(
    Q: ArrayLike,  # noqa: N803
    taus: Sequence[float],
    expected_rows: int | None = None,
) -> np.ndarray:
    """Validate a 2D finite quantile prediction matrix ``(N, K)``."""
    q_mat = np.asarray(Q, dtype=np.float64)
    if q_mat.ndim != 2:
        raise ValueError(f"Q must be a 2D array of shape (N, K), got shape {q_mat.shape}.")
    if q_mat.shape[0] == 0 or q_mat.shape[1] == 0:
        raise ValueError(f"Q must not be empty, got shape {q_mat.shape}.")
    if not np.all(np.isfinite(q_mat)):
        raise ValueError("Q must contain only finite values.")
    if q_mat.shape[1] != len(taus):
        raise ValueError(
            f"Shape mismatch: Q has {q_mat.shape[1]} columns, expected {len(taus)} for quantiles."
        )
    if expected_rows is not None and q_mat.shape[0] != expected_rows:
        raise ValueError(
            f"Sample count mismatch: y has {expected_rows} rows, Q has {q_mat.shape[0]} rows."
        )
    return q_mat


def _conformal_quantile_level(n: int, tail_prob: float) -> float:
    """Compute finite-sample conformal quantile level ``min(1, ceil((n+1)*(1-tail))/n)``.

    Implements the split-conformal finite-sample adjustment from Romano et al. (2019)
    and ``docs/SPEC.md`` §9 so that ``P(score <= q_hat) >= 1 - tail_prob`` under
    exchangeability.
    """
    return min(1.0, math.ceil((n + 1) * (1.0 - tail_prob)) / n)


def _lookup_shift(shifts: Mapping[float, float], tau: float) -> float:
    """Look up the conformal shift for quantile ``tau`` (supporting float or JSON str keys)."""
    if tau in shifts:
        return _to_finite_scalar(shifts[tau], f"shifts[{tau!r}]")
    matches: list[float] = []
    for key, val in shifts.items():
        try:
            key_f = float(key)
        except (TypeError, ValueError):
            continue
        if math.isfinite(key_f) and math.isclose(key_f, tau, rel_tol=0.0, abs_tol=_QUANTILE_TOL):
            matches.append(_to_finite_scalar(val, f"shifts[{key!r}]"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate keys in shifts matching quantile {tau}.")
    raise KeyError(f"Missing conformal shift for quantile level {tau}.")


def fit_cqr_interval(
    y: ArrayLike,
    q_low: ArrayLike,
    q_high: ArrayLike,
    alpha: float = CQR_ALPHA,
) -> float:
    """Fit a two-sided split CQR calibration shift ``s`` on calibration-split predictions.

    Computes signed nonconformity scores ``E_i = max(q_low_i - y_i, y_i - q_high_i)``
    and takes the finite-sample ``(1 - alpha)`` conformal quantile using
    ``np.quantile(..., method="higher")`` per ``docs/SPEC.md`` §9 and Romano et al. (2019).
    Positive ``s`` widens under-covering intervals; negative ``s`` tightens over-covering
    intervals.

    Args:
        y: Ground-truth calibration targets of shape ``(N,)``.
        q_low: Raw lower-quantile predictions of shape ``(N,)``.
        q_high: Raw upper-quantile predictions of shape ``(N,)``.
        alpha: Target miscoverage rate in ``(0, 1)``. Defaults to ``CQR_ALPHA``.

    Returns:
        Scalar conformal shift ``s`` in target units (cycles).

    Raises:
        ValueError: If inputs are empty, non-1D, non-finite, have mismatched shapes,
            or ``alpha`` lies outside ``(0, 1)``.
    """
    alpha_f = _to_finite_scalar(alpha, "alpha")
    if alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha_f}.")

    y_arr = _to_1d_finite_array(y, "y")
    q_low_arr = _to_1d_finite_array(q_low, "q_low")
    q_high_arr = _to_1d_finite_array(q_high, "q_high")
    if q_low_arr.shape != y_arr.shape or q_high_arr.shape != y_arr.shape:
        raise ValueError(
            "Shape mismatch: y, q_low, and q_high must share shape, got "
            f"{y_arr.shape}, {q_low_arr.shape}, {q_high_arr.shape}."
        )

    # Signed nonconformity score E_i = max(q_low_i - y_i, y_i - q_high_i) (SPEC §9;
    # Romano et al., 2019, Eq. 7): positive when y_i falls outside [q_low_i, q_high_i].
    scores = np.maximum(q_low_arr - y_arr, y_arr - q_high_arr)
    n = int(y_arr.shape[0])
    # Finite-sample conformal quantile level min(1, ceil((n+1)(1-alpha))/n) with
    # method="higher" gives exact order-statistic coverage >= 1 - alpha (Romano et al., 2019).
    level = _conformal_quantile_level(n, alpha_f)
    s = float(np.quantile(scores, level, method="higher"))

    logger.debug(
        "Fitted two-sided CQR shift s=%.6f on n=%d samples (alpha=%.4f, level=%.6f)",
        s,
        n,
        alpha_f,
        level,
    )
    return s


def apply_cqr_interval(
    q_low: ArrayLike,
    q_med: ArrayLike,
    q_high: ArrayLike,
    s: float,
    clip_zero: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a fitted two-sided CQR shift ``s`` to raw interval predictions.

    Forms ``lo = q_low - s`` and ``hi = q_high + s``, enforces envelope ordering
    around the median (``lo <= q_med <= hi``), and when ``clip_zero=True`` clips
    bounds at ``0`` for non-negative RUL targets per ``docs/SPEC.md`` §9.

    Args:
        q_low: Raw lower-quantile predictions of shape ``(N,)``.
        q_med: Raw median predictions of shape ``(N,)``.
        q_high: Raw upper-quantile predictions of shape ``(N,)``.
        s: Conformal interval shift from :func:`fit_cqr_interval`.
        clip_zero: Whether to clip calibrated bounds at ``0.0`` (default ``True``
            for non-negative RUL per ``docs/SPEC.md`` §9; pass ``False`` for
            unconstrained real-valued targets).

    Returns:
        Tuple ``(lo, hi)`` of ``float64`` NumPy arrays of shape ``(N,)``.

    Raises:
        ValueError: If arrays are empty, non-1D, non-finite, shape-mismatched,
            or ``s`` is not finite.
    """
    s_val = _to_finite_scalar(s, "s")
    q_low_arr = _to_1d_finite_array(q_low, "q_low")
    q_med_arr = _to_1d_finite_array(q_med, "q_med")
    q_high_arr = _to_1d_finite_array(q_high, "q_high")
    if q_low_arr.shape != q_med_arr.shape or q_high_arr.shape != q_med_arr.shape:
        raise ValueError(
            "Shape mismatch: q_low, q_med, and q_high must share shape, got "
            f"{q_low_arr.shape}, {q_med_arr.shape}, {q_high_arr.shape}."
        )

    # CQR calibrated interval [q_low - s, q_high + s] (SPEC §9; Romano et al., 2019),
    # then clamped around q_med so lo <= q_med <= hi even for negative s.
    lo = np.minimum(q_low_arr - s_val, q_med_arr)
    hi = np.maximum(q_high_arr + s_val, q_med_arr)
    if clip_zero:
        lo = np.clip(lo, 0.0, None)
        hi = np.clip(hi, 0.0, None)
    return lo, hi


def fit_lower_quantile_shifts(
    y: ArrayLike,
    Q: ArrayLike,  # noqa: N803
    quantiles: Sequence[float] = QUANTILES,
) -> dict[float, float]:
    """Fit one-sided conformal shifts for lower quantile levels below the median.

    For each quantile level ``tau < QUANTILES[MEDIAN_INDEX]``, computes one-sided
    nonconformity scores ``D_i = q_tau,i - y_i`` and takes the finite-sample
    ``(1 - tau)`` conformal quantile using ``np.quantile(..., method="higher")``
    per ``docs/SPEC.md`` §9 and Romano et al. (2019). Subtracting ``s_tau`` from
    ``q_tau`` yields ``P(y < q_tau - s_tau) <= tau`` under exchangeability.

    Args:
        y: Ground-truth calibration targets of shape ``(N,)``.
        Q: Predicted quantile matrix of shape ``(N, K)`` whose columns correspond
            to ``quantiles``.
        quantiles: Sequence of ``K`` quantile levels in ``(0, 1)``. Defaults to
            ``QUANTILES``.

    Returns:
        Dictionary mapping each lower quantile level ``tau`` (sorted ascending,
        e.g. ``0.05, 0.10, 0.25``) to its scalar conformal shift ``s_tau``.

    Raises:
        ValueError: If inputs fail shape/finiteness validation, ``quantiles`` is
            invalid, or no quantile level strictly below the median exists.
    """
    y_arr = _to_1d_finite_array(y, "y")
    taus = _validate_quantiles(quantiles)
    q_mat = _validate_quantile_matrix(Q, taus, expected_rows=y_arr.shape[0])

    lower_pairs = sorted(
        ((idx, tau) for idx, tau in enumerate(taus) if tau < _MEDIAN_TAU - _QUANTILE_TOL),
        key=lambda item: item[1],
    )
    if not lower_pairs:
        raise ValueError(
            f"quantiles must contain at least one level below median {_MEDIAN_TAU}, got {taus}."
        )

    n = int(y_arr.shape[0])
    shifts: dict[float, float] = {}
    for col_idx, tau in lower_pairs:
        # One-sided signed score D_i = q_tau_i - y_i (SPEC §9; Romano et al., 2019):
        # y_new >= q_tau - s_tau iff D_new <= s_tau, targeting P(y < q~_tau) <= tau.
        scores = q_mat[:, col_idx] - y_arr
        level = _conformal_quantile_level(n, tau)
        shift_val = float(np.quantile(scores, level, method="higher"))
        shifts[tau] = shift_val
        logger.debug(
            "Fitted lower shift for tau=%.2f: s=%.6f (n=%d, level=%.6f)",
            tau,
            shift_val,
            n,
            level,
        )
    return shifts


def apply_lower_quantile_shifts(
    Q: ArrayLike,  # noqa: N803
    shifts: Mapping[float, float],
    quantiles: Sequence[float] = QUANTILES,
    clip_zero: bool = True,
) -> dict[float, np.ndarray]:
    """Apply fitted one-sided conformal shifts to produce a monotone lower curve.

    Computes ``q~_tau = q_tau - s_tau`` for each lower quantile level below the
    median, enforces non-decreasing monotonicity downward from the median
    (``q~_0.25 <= q_med``, ``q~_0.10 <= q~_0.25``, ``q~_0.05 <= q~_0.10``), and
    when ``clip_zero=True`` clips all curves at ``0.0`` per ``docs/SPEC.md`` §9.

    Args:
        Q: Predicted quantile matrix of shape ``(N, K)`` whose columns match
            ``quantiles``.
        shifts: Mapping from lower quantile levels (or their string forms from
            JSON) to conformal shifts from :func:`fit_lower_quantile_shifts`.
        quantiles: Sequence of ``K`` quantile levels matching columns of ``Q``.
            Defaults to ``QUANTILES``.
        clip_zero: Whether to clip all returned curves at ``0.0`` (default
            ``True`` for non-negative RUL per ``docs/SPEC.md`` §9; pass ``False``
            for unconstrained real-valued targets).

    Returns:
        Dictionary ordered ascending by quantile level containing the calibrated
        lower quantile arrays plus the median (keys ``0.05, 0.10, 0.25, 0.50``
        when using ``QUANTILES``), each a ``float64`` array of shape ``(N,)``.

    Raises:
        TypeError: If ``shifts`` is not a mapping.
        KeyError: If any required lower quantile level is missing from ``shifts``.
        ValueError: If ``Q`` or ``quantiles`` is invalid, the median quantile is
            missing from ``quantiles``, or any shift value is non-finite.
    """
    if not isinstance(shifts, Mapping):
        raise TypeError(f"shifts must be a mapping, got {type(shifts).__name__}.")

    taus = _validate_quantiles(quantiles)
    q_mat = _validate_quantile_matrix(Q, taus)

    median_cols = [
        idx for idx, tau in enumerate(taus) if math.isclose(tau, _MEDIAN_TAU, abs_tol=_QUANTILE_TOL)
    ]
    if not median_cols:
        raise ValueError(f"quantiles must include median level {_MEDIAN_TAU}, got {taus}.")
    median_col = median_cols[0]

    lower_pairs = sorted(
        ((idx, tau) for idx, tau in enumerate(taus) if tau < _MEDIAN_TAU - _QUANTILE_TOL),
        key=lambda item: item[1],
    )
    if not lower_pairs:
        raise ValueError(
            f"quantiles must contain at least one level below median {_MEDIAN_TAU}, got {taus}."
        )

    shifted: dict[float, np.ndarray] = {}
    for col_idx, tau in lower_pairs:
        s_tau = _lookup_shift(shifts, tau)
        # Shifted one-sided conformal bound q~_tau = q_tau - s_tau (SPEC §9; Romano et al., 2019).
        shifted[tau] = q_mat[:, col_idx] - s_tau

    # Enforce monotonicity downward from the median before optional 0-clipping (SPEC §9).
    med = np.array(q_mat[:, median_col], dtype=np.float64, copy=True)
    upper = med
    monotone_lower: dict[float, np.ndarray] = {}
    for _, tau in reversed(lower_pairs):
        monotone_arr = np.minimum(shifted[tau], upper)
        monotone_lower[tau] = monotone_arr
        upper = monotone_arr

    curve: dict[float, np.ndarray] = {}
    for _, tau in lower_pairs:
        arr = monotone_lower[tau]
        curve[tau] = np.clip(arr, 0.0, None) if clip_zero else arr
    curve[_MEDIAN_TAU] = np.clip(med, 0.0, None) if clip_zero else med
    return curve
