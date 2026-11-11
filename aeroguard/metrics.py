"""Point and interval evaluation metrics for AeroGuard RUL predictions.

This module implements the exact point-prediction, asymmetric NASA PHM08 score,
interval coverage/width, and quantile pinball loss formulas specified in
``docs/SPEC.md`` §11 and §13. Used by ``aeroguard.evaluation``, model training/
calibration pipelines, and unit tests.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from aeroguard.config import QUANTILES

logger = logging.getLogger(__name__)

__all__ = [
    "coverage",
    "interval_metrics",
    "late_rate",
    "mae",
    "mean_width",
    "nasa_score_mean",
    "nasa_score_sum",
    "pinball",
    "point_metrics",
    "rmse",
]


def _to_1d_array(values: ArrayLike, name: str) -> np.ndarray:
    """Convert an array-like input to a non-empty 1D float64 NumPy array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def _to_1d_pair(
    first: ArrayLike,
    second: ArrayLike,
    names: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert two matching non-empty 1D float64 arrays."""
    first_arr = _to_1d_array(first, names[0])
    second_arr = _to_1d_array(second, names[1])
    if first_arr.shape != second_arr.shape:
        raise ValueError(
            f"Shape mismatch: {names[0]} has shape {first_arr.shape}, "
            f"{names[1]} has shape {second_arr.shape}."
        )
    return first_arr, second_arr


def _nasa_scores(y: ArrayLike, yhat: ArrayLike) -> np.ndarray:
    """Compute per-sample asymmetric NASA PHM08 scores for ``d = yhat - y``."""
    y_arr, yhat_arr = _to_1d_pair(y, yhat, ("y", "yhat"))
    diff = yhat_arr - y_arr
    scores = np.empty_like(diff, dtype=float)
    early_mask = diff < 0.0
    # Evaluate each branch only on its active entries to prevent unused-branch overflow.
    scores[early_mask] = np.expm1(-diff[early_mask] / 13.0)
    scores[~early_mask] = np.expm1(diff[~early_mask] / 10.0)
    return scores


def rmse(y: ArrayLike, yhat: ArrayLike) -> float:
    """Compute root mean squared error (RMSE) in cycles.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.

    Returns:
        Root mean squared error as a Python float.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    y_arr, yhat_arr = _to_1d_pair(y, yhat, ("y", "yhat"))
    return float(np.sqrt(np.mean((yhat_arr - y_arr) ** 2)))


def mae(y: ArrayLike, yhat: ArrayLike) -> float:
    """Compute mean absolute error (MAE) in cycles.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.

    Returns:
        Mean absolute error as a Python float.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    y_arr, yhat_arr = _to_1d_pair(y, yhat, ("y", "yhat"))
    return float(np.mean(np.abs(yhat_arr - y_arr)))


def nasa_score_sum(y: ArrayLike, yhat: ArrayLike) -> float:
    """Compute the sum of per-sample asymmetric NASA PHM08 scores.

    For ``d = yhat - y``, each sample score is ``exp(-d / 13) - 1`` when
    ``d < 0`` (early prediction) and ``exp(d / 10) - 1`` when ``d >= 0``
    (exact or late prediction), matching ``docs/SPEC.md`` §11.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.

    Returns:
        Sum of sample scores across all ``N`` examples.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    return float(np.sum(_nasa_scores(y, yhat)))


def nasa_score_mean(y: ArrayLike, yhat: ArrayLike) -> float:
    """Compute the mean per-sample asymmetric NASA PHM08 score.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.

    Returns:
        Mean sample score across all ``N`` examples.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    return float(np.mean(_nasa_scores(y, yhat)))


def late_rate(y: ArrayLike, yhat: ArrayLike) -> float:
    """Compute the fraction of strictly late predictions (``yhat > y``).

    Exact predictions (``yhat == y``, i.e. ``d == 0``) are not counted as late.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.

    Returns:
        Fraction in ``[0.0, 1.0]`` of samples with ``yhat - y > 0``.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    y_arr, yhat_arr = _to_1d_pair(y, yhat, ("y", "yhat"))
    return float(np.mean((yhat_arr - y_arr) > 0.0))


def coverage(y: ArrayLike, lo: ArrayLike, hi: ArrayLike) -> float:
    """Compute empirical interval coverage (PICP) with inclusive boundaries.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        lo: Lower interval bounds of shape ``(N,)``.
        hi: Upper interval bounds of shape ``(N,)``.

    Returns:
        Fraction in ``[0.0, 1.0]`` of samples satisfying ``lo <= y <= hi``.

    Raises:
        ValueError: If any input is empty, non-1D, or shapes do not match.
    """
    y_arr, lo_arr = _to_1d_pair(y, lo, ("y", "lo"))
    _, hi_arr = _to_1d_pair(y_arr, hi, ("y", "hi"))
    return float(np.mean((y_arr >= lo_arr) & (y_arr <= hi_arr)))


def mean_width(lo: ArrayLike, hi: ArrayLike) -> float:
    """Compute mean prediction interval width (MPIW) ``mean(hi - lo)``.

    Args:
        lo: Lower interval bounds of shape ``(N,)``.
        hi: Upper interval bounds of shape ``(N,)``.

    Returns:
        Mean interval width in cycles.

    Raises:
        ValueError: If inputs are empty, non-1D, or have mismatched shapes.
    """
    lo_arr, hi_arr = _to_1d_pair(lo, hi, ("lo", "hi"))
    return float(np.mean(hi_arr - lo_arr))


def pinball(
    y: ArrayLike,
    Q: ArrayLike,  # noqa: N803
    quantiles: Sequence[float] = QUANTILES,
) -> float:
    """Compute mean pinball (quantile) loss over all samples and quantile levels.

    Uses ``L_tau(y, q) = max(tau * (y - q), (tau - 1) * (y - q))`` as defined
    in ``docs/SPEC.md`` §8 and §11.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        Q: Predicted quantile matrix of shape ``(N, K)``.
        quantiles: Sequence of ``K`` quantile levels in ``[0, 1]`` matching the
            columns of ``Q``. Defaults to ``QUANTILES``.

    Returns:
        Mean pinball loss over all ``N * K`` entries.

    Raises:
        ValueError: If inputs are empty, have invalid dimensions or mismatched
            shapes, or contain quantile levels outside ``[0, 1]``.
    """
    y_arr = _to_1d_array(y, "y")
    q_arr = np.asarray(Q, dtype=float)
    if q_arr.ndim != 2:
        raise ValueError(f"Q must be a 2D array of shape (N, K), got shape {q_arr.shape}.")
    if q_arr.size == 0:
        raise ValueError("Q must not be empty.")

    taus = np.asarray(quantiles, dtype=float)
    if taus.ndim != 1 or taus.size == 0:
        raise ValueError(f"quantiles must be a non-empty 1D sequence, got shape {taus.shape}.")
    if not np.all(np.isfinite(taus)) or np.any((taus < 0.0) | (taus > 1.0)):
        raise ValueError("quantiles must contain finite values in [0, 1].")

    expected_shape = (y_arr.shape[0], taus.shape[0])
    if q_arr.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch: expected Q with shape {expected_shape}, got {q_arr.shape}."
        )

    diff = y_arr[:, np.newaxis] - q_arr
    losses = np.maximum(
        taus[np.newaxis, :] * diff,
        (taus[np.newaxis, :] - 1.0) * diff,
    )
    return float(np.mean(losses))


def point_metrics(
    y: ArrayLike,
    yhat: ArrayLike,
    y_uncapped: ArrayLike | None = None,
) -> dict[str, int | float]:
    """Compute the full dictionary of point-prediction metrics.

    Args:
        y: Primary ground-truth target values (capped RUL) of shape ``(N,)``.
        yhat: Predicted values of shape ``(N,)``.
        y_uncapped: Optional uncapped ground-truth RUL values of shape ``(N,)``
            for computing ``rmse_uncapped``.

    Returns:
        Dictionary containing ``n``, ``rmse``, ``mae``, ``nasa_score_sum``,
        ``nasa_score_mean``, and ``late_rate``, plus ``rmse_uncapped`` when
        ``y_uncapped`` is provided.

    Raises:
        ValueError: If any supplied array is empty, non-1D, or has a shape
            mismatch.
    """
    y_arr, yhat_arr = _to_1d_pair(y, yhat, ("y", "yhat"))
    result: dict[str, int | float] = {
        "n": int(y_arr.size),
        "rmse": rmse(y_arr, yhat_arr),
        "mae": mae(y_arr, yhat_arr),
        "nasa_score_sum": nasa_score_sum(y_arr, yhat_arr),
        "nasa_score_mean": nasa_score_mean(y_arr, yhat_arr),
        "late_rate": late_rate(y_arr, yhat_arr),
    }
    if y_uncapped is not None:
        result["rmse_uncapped"] = rmse(y_uncapped, yhat_arr)
    logger.debug("Computed point metrics for n=%d samples.", result["n"])
    return result


def interval_metrics(
    y: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
) -> dict[str, float]:
    """Compute empirical interval coverage and mean width.

    Args:
        y: Ground-truth target values of shape ``(N,)``.
        lo: Lower interval bounds of shape ``(N,)``.
        hi: Upper interval bounds of shape ``(N,)``.

    Returns:
        Dictionary with ``coverage`` and ``mean_width``.

    Raises:
        ValueError: If any input is empty, non-1D, or has a shape mismatch.
    """
    result = {
        "coverage": coverage(y, lo, hi),
        "mean_width": mean_width(lo, hi),
    }
    logger.debug(
        "Computed interval metrics: coverage=%.4f, mean_width=%.4f.",
        result["coverage"],
        result["mean_width"],
    )
    return result
