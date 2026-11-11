"""Feature scaling and sliding-window sequence construction for NASA C-MAPSS data.

This module implements train-only ``StandardScaler`` fitting and transformation
plus per-engine replicate-left-padded sliding-window generation as specified in
``docs/SPEC.md`` §7 (items 3 and 5) and §13.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from aeroguard.config import WINDOW

logger = logging.getLogger(__name__)

__all__ = [
    "apply_scaler",
    "fit_scaler",
    "make_windows",
]


def _validate_feature_columns(df: pd.DataFrame, features: Sequence[str]) -> list[str]:
    """Validate that ``features`` is non-empty and all columns exist in ``df``."""
    feature_cols = list(features)
    if not feature_cols:
        raise ValueError("features must contain at least one column name.")
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing required feature column(s): {missing}")
    return feature_cols


def _window_engine(values: np.ndarray, window: int, last_only: bool) -> np.ndarray:
    """Build replicate-left-padded windows for one cycle-sorted engine array."""
    n_rows = values.shape[0]
    if last_only:
        if n_rows >= window:
            last_win = values[-window:]
        else:
            pad = np.repeat(values[:1], window - n_rows, axis=0)
            last_win = np.concatenate([pad, values], axis=0)
        return np.ascontiguousarray(last_win[np.newaxis, :, :], dtype=np.float32)

    if window > 1:
        pad = np.repeat(values[:1], window - 1, axis=0)
        padded = np.concatenate([pad, values], axis=0)
    else:
        padded = values

    # sliding_window_view places the window dimension last -> transpose to (N, W, F).
    views = sliding_window_view(padded, window_shape=window, axis=0)
    return views.transpose(0, 2, 1)


def fit_scaler(df: pd.DataFrame, features: Sequence[str]) -> StandardScaler:
    """Fit a ``StandardScaler`` on the specified feature columns of ``df``.

    Args:
        df: Training-split DataFrame containing ``features`` columns.
        features: Sequence of feature column names to standardize.

    Returns:
        Fitted ``sklearn.preprocessing.StandardScaler`` instance.

    Raises:
        ValueError: If ``features`` is empty or ``df`` has zero rows.
        KeyError: If any column in ``features`` is absent from ``df``.
    """
    feature_cols = _validate_feature_columns(df, features)
    if df.empty:
        raise ValueError("Cannot fit StandardScaler on an empty DataFrame.")

    scaler = StandardScaler()
    scaler.fit(df[feature_cols])
    logger.debug(
        "Fitted StandardScaler on %d rows across %d features",
        len(df),
        len(feature_cols),
    )
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    scaler: StandardScaler,
    features: Sequence[str],
) -> pd.DataFrame:
    """Return a copy of ``df`` with scaled ``float32`` feature columns.

    Non-feature columns (such as ``engine_id``, ``cycle``, settings, and RUL
    targets) are left untouched in both values and dtypes.

    Args:
        df: Input DataFrame containing ``features`` columns.
        scaler: Fitted ``StandardScaler`` (from :func:`fit_scaler`).
        features: Sequence of feature column names to transform.

    Returns:
        Copy of ``df`` with ``features`` replaced by scaled ``float32`` values.

    Raises:
        ValueError: If ``features`` is empty or ``scaler`` fails validation.
        KeyError: If any column in ``features`` is absent from ``df``.
    """
    feature_cols = _validate_feature_columns(df, features)
    check_is_fitted(scaler)

    out = df.copy()
    if out.empty:
        for col in feature_cols:
            out[col] = out[col].astype(np.float32)
        return out

    scaled = scaler.transform(out[feature_cols]).astype(np.float32, copy=False)
    out[feature_cols] = scaled
    return out


def make_windows(
    df: pd.DataFrame,
    features: Sequence[str],
    window: int = WINDOW,
    label_col: str | None = "rul",
    last_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build per-engine replicate-left-padded sliding windows for sequence models.

    Engines are grouped by ``engine_id`` and sorted ascending by ``cycle`` before
    windowing so windows never span across engine boundaries. When an engine has
    fewer than ``window`` preceding cycles at position ``t``, its earliest row is
    replicated to left-pad the window to length ``window``.

    Args:
        df: Trajectory DataFrame containing ``engine_id``, ``cycle``, and
            ``features`` columns (plus optional ``label_col``).
        features: Ordered sequence of feature column names (length ``F``).
        window: Number of cycles per window (defaults to ``WINDOW``).
        label_col: Target column name to extract at the last row of each window.
            If ``None`` or missing from ``df``, ``y`` is filled with ``NaN``.
        last_only: If ``True``, emit only the final window (ending at the last
            cycle) per engine instead of one window per cycle.

    Returns:
        Tuple ``(X, y, meta)`` where:
            - ``X``: ``np.ndarray`` of shape ``(N, window, F)`` and dtype ``float32``.
            - ``y``: ``np.ndarray`` of shape ``(N,)`` and dtype ``float32``.
            - ``meta``: ``pd.DataFrame`` with integer columns ``["engine_id", "cycle"]``
              and a 0-based ``RangeIndex`` aligned with ``X`` and ``y``.

    Raises:
        ValueError: If ``window < 1`` or ``features`` is empty.
        KeyError: If ``engine_id``, ``cycle``, or any feature column is missing.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}.")

    feature_cols = _validate_feature_columns(df, features)
    required_id_cols = [col for col in ("engine_id", "cycle") if col not in df.columns]
    if required_id_cols:
        raise KeyError(f"DataFrame is missing required column(s): {required_id_cols}")

    if df.empty:
        empty_windows = np.empty((0, window, len(feature_cols)), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.float32)
        empty_meta = pd.DataFrame(
            {
                "engine_id": pd.Series(dtype=np.int64),
                "cycle": pd.Series(dtype=np.int64),
            }
        )
        return empty_windows, empty_y, empty_meta

    has_labels = label_col is not None and label_col in df.columns
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    engine_parts: list[np.ndarray] = []
    cycle_parts: list[np.ndarray] = []

    for _, grp in df.groupby("engine_id", sort=True):
        if not grp["cycle"].is_monotonic_increasing:
            grp = grp.sort_values("cycle", kind="mergesort")

        values = grp[feature_cols].to_numpy(dtype=np.float32, copy=False)
        x_parts.append(_window_engine(values, window=window, last_only=last_only))

        engine_arr = grp["engine_id"].to_numpy(dtype=np.int64)
        cycle_arr = grp["cycle"].to_numpy(dtype=np.int64)
        if last_only:
            engine_parts.append(engine_arr[-1:])
            cycle_parts.append(cycle_arr[-1:])
            if has_labels:
                y_parts.append(grp[label_col].to_numpy(dtype=np.float32)[-1:])
        else:
            engine_parts.append(engine_arr)
            cycle_parts.append(cycle_arr)
            if has_labels:
                y_parts.append(grp[label_col].to_numpy(dtype=np.float32))

    windows = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)
    meta = pd.DataFrame(
        {
            "engine_id": np.concatenate(engine_parts, axis=0),
            "cycle": np.concatenate(cycle_parts, axis=0),
        }
    )
    if has_labels:
        targets = np.concatenate(y_parts, axis=0).astype(np.float32, copy=False)
    else:
        targets = np.full(len(meta), np.nan, dtype=np.float32)

    logger.debug(
        "Built %d windows with shape %s (last_only=%s, has_labels=%s)",
        len(meta),
        windows.shape,
        last_only,
        has_labels,
    )
    return windows, targets, meta
