"""Tabular summary feature extraction from sliding sensor windows.

This module implements SPEC §7 (item 6) and §13 by converting 3D sequence windows
of shape ``(N, W, F)`` into feature-major 2D ``DataFrame`` tables of shape
``(N, 4 * F)`` for Ridge and LightGBM models.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_WINDOW_STATS: tuple[str, ...] = ("mean", "std", "slope", "last")

__all__ = [
    "feature_columns",
    "window_features",
]


def feature_columns(feature_names: Sequence[str]) -> list[str]:
    """Return the feature-major column order for tabular window features.

    Args:
        feature_names: Ordered sequence of base sensor/feature names.

    Returns:
        List of column names ordered feature-major as
        ``<feature>_mean, <feature>_std, <feature>_slope, <feature>_last``
        for each entry in ``feature_names``.
    """
    return [f"{name}_{stat}" for name in feature_names for stat in _WINDOW_STATS]


def window_features(
    X: np.ndarray,  # noqa: N803
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Compute vectorised per-window summary statistics for tabular baselines.

    For each sample and feature channel across window positions ``x = 0 .. W - 1``,
    extracts ``mean``, ``std`` (``ddof=0``), closed-form ordinary least-squares
    ``slope``, and ``last`` value, ordered feature-major.

    Args:
        X: Input windows array of shape ``(N, W, F)``.
        feature_names: Ordered sequence of ``F`` feature names matching the last
            axis of ``X``.

    Returns:
        ``pd.DataFrame`` of shape ``(N, 4 * F)`` with columns matching
        :func:`feature_columns`.

    Raises:
        ValueError: If ``X`` is not 3D, ``W < 1``, ``feature_names`` is empty,
            contains duplicates, or does not match ``X.shape[2]``.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D array of shape (N, W, F), got shape {arr.shape}.")

    n_samples, width, n_features = arr.shape
    if width < 1:
        raise ValueError(f"Window length W must be at least 1, got {width}.")

    names = list(feature_names)
    if not names:
        raise ValueError("feature_names must contain at least one feature name.")
    if len(names) != n_features:
        raise ValueError(
            f"X has {n_features} feature channels, but got {len(names)} feature_names."
        )
    if len(set(names)) != len(names):
        raise ValueError("feature_names must not contain duplicate names.")

    cols = feature_columns(names)
    if n_samples == 0:
        return pd.DataFrame(np.empty((0, len(cols)), dtype=np.float64), columns=cols)

    mean = arr.mean(axis=1)
    # Center once and reuse for both std and slope to avoid cancellation on constant offsets.
    y_centered = arr - mean[:, np.newaxis, :]
    std = np.sqrt(np.mean(y_centered * y_centered, axis=1))
    last = arr[:, -1, :]

    if width == 1:
        slope = np.zeros((n_samples, n_features), dtype=np.float64)
    else:
        x = np.arange(width, dtype=np.float64)
        x_centered = x - x.mean()
        denom = float(np.dot(x_centered, x_centered))
        slope = np.tensordot(y_centered, x_centered, axes=([1], [0])) / denom

    stacked = np.stack((mean, std, slope, last), axis=2).reshape(n_samples, len(cols))
    logger.debug(
        "Computed %d tabular window features for %d windows (W=%d, F=%d)",
        len(cols),
        n_samples,
        width,
        n_features,
    )
    return pd.DataFrame(stacked, columns=cols)
