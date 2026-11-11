"""Explainability and feature attribution for AeroGuard models.

Provides model-agnostic and model-specific attribution methods matching
``docs/SPEC.md`` §11 and §13:
- SHAP TreeExplainer attributions for tabular LightGBM models.
- Per-sensor feature aggregation across summary statistics.
- Top-k feature attribution extraction with directional descriptions for the UI.
- Global channel permutation importance for the Quantile 1D-CNN.
- Local channel occlusion sensitivity for single sequence windows.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

from aeroguard.config import (
    MEDIAN_INDEX,
    QUANTILES,
    RUL_CAP,
    SEED,
    SENSOR_INFO,
)
from aeroguard.models.cnn import PointCNN, QuantileCNN, predict_point, predict_quantiles

logger = logging.getLogger(__name__)

__all__ = [
    "aggregate_by_sensor",
    "cnn_occlusion",
    "cnn_permutation_importance",
    "lgbm_shap_values",
    "top_k_contributions",
]


def _sensor_from_column(col_name: str) -> str:
    """Extract base sensor name from a tabular feature column name.

    Handles standard formats such as ``sensor_X_mean``, ``sensor_X_last``,
    ``sensor_X``, as well as arbitrary prefix formats ``<name>_<stat>``.

    Args:
        col_name: Feature column name.

    Returns:
        Extracted base sensor name string.
    """
    # Pattern 1: standard C-MAPSS sensor_X with window stat suffix
    match = re.match(r"^(sensor_\d+)_(?:mean|std|slope|last)$", col_name)
    if match:
        return match.group(1)

    # Pattern 2: bare sensor_X without stat suffix
    if re.match(r"^sensor_\d+$", col_name):
        return col_name

    # Pattern 3: any column ending with standard summary statistics
    for stat in ("_mean", "_std", "_slope", "_last"):
        if col_name.endswith(stat):
            return col_name[: -len(stat)]

    # Pattern 4: general fallback splitting on the final underscore
    if "_" in col_name:
        parts = col_name.rsplit("_", 1)
        if parts[1].isdigit() or parts[1] in ("mean", "std", "slope", "last", "stat"):
            return parts[0]

    return col_name


def lgbm_shap_values(
    model: Any,
    X_tab: pd.DataFrame | np.ndarray,  # noqa: N803
) -> np.ndarray:
    """Compute TreeExplainer SHAP attribution values for a fitted LightGBM model.

    Args:
        model: Fitted :class:`lightgbm.LGBMRegressor` or :class:`lightgbm.Booster`.
        X_tab: 2D tabular feature matrix (typically :class:`pandas.DataFrame`).

    Returns:
        NumPy array of shape ``(N, F)`` containing signed SHAP values.

    Raises:
        ValueError: If ``X_tab`` is empty or not 2D.
    """
    if isinstance(X_tab, (pd.DataFrame, pd.Series)):
        x_mat = X_tab.to_numpy()
    else:
        x_mat = np.asarray(X_tab)

    if x_mat.ndim != 2:
        raise ValueError(f"X_tab must be a 2D matrix, got shape {x_mat.shape}.")
    if x_mat.shape[0] == 0 or x_mat.shape[1] == 0:
        raise ValueError(f"X_tab must be non-empty, got shape {x_mat.shape}.")

    explainer = shap.TreeExplainer(model)
    # Pass original X_tab to preserve feature names if DataFrame
    input_data = X_tab if isinstance(X_tab, pd.DataFrame) else x_mat
    raw_shap = explainer.shap_values(input_data)

    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[0]

    arr = np.asarray(raw_shap, dtype=np.float64)
    logger.debug("Computed SHAP values matrix with shape %s", arr.shape)
    return arr


def aggregate_by_sensor(
    values: Sequence[float] | np.ndarray | pd.Series,
    feature_columns: Sequence[str],
) -> pd.Series:
    """Aggregate feature-level attribution values to the physical sensor level.

    For each sensor channel, sums the attribution values of all constituent
    features (e.g. mean, std, slope, last value).

    Args:
        values: 1D array-like of feature values (e.g. mean |SHAP| per feature),
            or 2D array of shape ``(N, F)`` which is first averaged across
            samples by absolute value (global importance).
        feature_columns: Ordered sequence of feature column names of length ``F``.

    Returns:
        :class:`pandas.Series` mapping each sensor name to its aggregated
        attribution sum, ordered by first appearance in ``feature_columns``.

    Raises:
        ValueError: If ``values`` and ``feature_columns`` dimensions mismatch,
            or if inputs are empty.
    """
    cols = list(feature_columns)
    if not cols:
        raise ValueError("feature_columns must not be empty.")

    if isinstance(values, pd.Series):
        val_arr = values.to_numpy(dtype=np.float64)
    else:
        val_arr = np.asarray(values, dtype=np.float64)

    if val_arr.ndim == 2:
        if val_arr.shape[0] == 1:
            val_arr = val_arr.squeeze(0)
        elif val_arr.shape[1] == len(cols):
            # 2D SHAP matrix: take mean absolute attribution across samples
            val_arr = np.mean(np.abs(val_arr), axis=0)
        else:
            raise ValueError(
                f"2D values shape {val_arr.shape} does not match len(feature_columns)={len(cols)}."
            )

    val_arr = val_arr.ravel()
    if len(val_arr) != len(cols):
        raise ValueError(
            f"Values length ({len(val_arr)}) does not match feature_columns length ({len(cols)})."
        )

    sensor_sums: dict[str, float] = {}
    for val, col in zip(val_arr, cols, strict=True):
        sensor = _sensor_from_column(col)
        sensor_sums[sensor] = sensor_sums.get(sensor, 0.0) + float(val)

    return pd.Series(sensor_sums, dtype=np.float64)


def top_k_contributions(
    shap_row: Sequence[float] | np.ndarray | pd.Series,
    feature_columns: Sequence[str],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Extract top-k feature contributions from a single window's SHAP values.

    Ranks features by absolute attribution magnitude and attaches sensor
    metadata and human-readable direction text.

    Args:
        shap_row: 1D vector of SHAP values for a single window.
        feature_columns: Ordered sequence of column names matching ``shap_row``.
        k: Maximum number of top features to return (default 5).

    Returns:
        List of dictionaries ordered by descending ``abs(value)``. Each dict
        contains:
        - ``feature``: Feature column name (str).
        - ``sensor``: Base sensor name (str).
        - ``symbol``: Engineering sensor symbol from :data:`SENSOR_INFO` (str).
        - ``value``: Signed attribution value (float).
        - ``direction``: Direction text, e.g. ``"decreases RUL"`` or ``"increases RUL"``.
        - ``description``: Physical sensor description (str).

    Raises:
        ValueError: If ``k < 1`` or lengths of ``shap_row`` and
            ``feature_columns`` mismatch.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    cols = list(feature_columns)
    if isinstance(shap_row, (pd.Series, pd.DataFrame)):
        vals = shap_row.to_numpy(dtype=np.float64).ravel()
    else:
        vals = np.asarray(shap_row, dtype=np.float64).ravel()

    if len(vals) != len(cols):
        raise ValueError(
            f"shap_row length ({len(vals)}) does not match feature_columns length ({len(cols)})."
        )

    items: list[dict[str, Any]] = []
    for val, feat in zip(vals, cols, strict=True):
        v = float(val)
        sensor = _sensor_from_column(feat)
        info = SENSOR_INFO.get(sensor, (sensor, "", ""))
        symbol = info[0]
        desc = info[1]

        if v < 0:
            direction = "decreases RUL"
        elif v > 0:
            direction = "increases RUL"
        else:
            direction = "neutral"

        items.append(
            {
                "feature": feat,
                "sensor": sensor,
                "symbol": symbol,
                "value": v,
                "direction": direction,
                "description": desc,
            }
        )

    items.sort(key=lambda item: abs(item["value"]), reverse=True)
    return items[:k]


def _predict_q50(
    model: nn.Module,
    X: np.ndarray,  # noqa: N803
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Predict median RUL (q50) in flight cycles for sequence windows X."""
    if isinstance(model, QuantileCNN):
        preds = predict_quantiles(model, X, batch_size=batch_size, device=device)
        return preds[:, MEDIAN_INDEX]
    if isinstance(model, PointCNN):
        preds = predict_point(model, X, batch_size=batch_size, device=device)
        return preds[:, 0]

    # Generic PyTorch model fallback
    orig_device = next((param.device for param in model.parameters()), torch.device("cpu"))
    target_device = torch.device(device) if device is not None else orig_device
    was_training = model.training

    try:
        if target_device != orig_device:
            model.to(target_device)
        model.eval()
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                xb = torch.as_tensor(
                    X[start : start + batch_size],
                    dtype=torch.float32,
                    device=target_device,
                )
                out = model(xb)
                out_np = out.detach().cpu().numpy()
                if out_np.ndim == 1:
                    q = out_np * float(RUL_CAP)
                elif out_np.shape[1] == len(QUANTILES):
                    q = out_np[:, MEDIAN_INDEX] * float(RUL_CAP)
                elif out_np.shape[1] == 1:
                    q = out_np[:, 0] * float(RUL_CAP)
                else:
                    q = out_np[:, out_np.shape[1] // 2] * float(RUL_CAP)
                outputs.append(q)
        return np.concatenate(outputs, axis=0) if outputs else np.empty(0, dtype=np.float64)
    finally:
        if target_device != orig_device:
            model.to(orig_device)
        model.train(was_training)


def cnn_permutation_importance(
    model: nn.Module,
    X: np.ndarray | torch.Tensor,  # noqa: N803
    y: np.ndarray | torch.Tensor | Sequence[float],
    features: Sequence[str],
    repeats: int = 3,
    seed: int = SEED,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> pd.Series:
    """Compute global channel permutation feature importance for a 1D-CNN.

    For each sensor channel, shuffles that channel across samples ``repeats``
    times and measures the average increase in median RUL (q50) RMSE in flight
    cycles (SPEC §11).

    Args:
        model: Trained or initialized PyTorch CNN model.
        X: Sequence windows array of shape ``(N, W, F)``.
        y: Ground truth RUL array of shape ``(N,)`` in flight cycles.
        features: Ordered sequence of channel/sensor names of length ``F``.
        repeats: Number of permutation iterations per channel (default 3).
        seed: Random seed for reproducible permutation shuffling.
        batch_size: Batch size for model forward passes.
        device: Device override for model evaluation (defaults to model's device).

    Returns:
        :class:`pandas.Series` mapping each feature name to its mean RMSE
        increase over the intact baseline.

    Raises:
        ValueError: If input dimensions mismatch or parameters are invalid.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    feat_names = list(features)
    if not feat_names:
        raise ValueError("features must not be empty.")

    if isinstance(X, torch.Tensor):
        x_arr = X.detach().cpu().numpy().astype(np.float32)
    else:
        x_arr = np.asarray(X, dtype=np.float32)

    if x_arr.ndim != 3:
        raise ValueError(f"X must be a 3D array (N, W, F), got shape {x_arr.shape}.")

    n_samples, _, n_feats = x_arr.shape
    if n_samples == 0:
        raise ValueError("X must contain at least one sample.")
    if n_feats != len(feat_names):
        raise ValueError(
            f"X feature dimension ({n_feats}) does not match len(features)={len(feat_names)}."
        )

    if isinstance(y, torch.Tensor):
        y_arr = y.detach().cpu().numpy().astype(np.float64).ravel()
    else:
        y_arr = np.asarray(y, dtype=np.float64).ravel()

    if len(y_arr) != n_samples:
        raise ValueError(
            f"y length ({len(y_arr)}) does not match number of samples in X ({n_samples})."
        )

    # 1. Baseline median RUL prediction and RMSE
    base_q50 = _predict_q50(model, x_arr, batch_size=batch_size, device=device)
    base_rmse = float(np.sqrt(np.mean((base_q50 - y_arr) ** 2)))

    # 2. Permutation across samples for each channel
    rng = np.random.default_rng(seed)
    scores: dict[str, float] = {}

    for j, feat in enumerate(feat_names):
        diffs: list[float] = []
        for _ in range(repeats):
            perm = rng.permutation(n_samples)
            x_perm = x_arr.copy()
            x_perm[:, :, j] = x_arr[perm, :, j]
            perm_q50 = _predict_q50(model, x_perm, batch_size=batch_size, device=device)
            perm_rmse = float(np.sqrt(np.mean((perm_q50 - y_arr) ** 2)))
            diffs.append(perm_rmse - base_rmse)
        scores[feat] = float(np.mean(diffs))

    return pd.Series(scores, index=feat_names, dtype=np.float64)


def cnn_occlusion(
    model: nn.Module,
    x_window: np.ndarray | torch.Tensor,
    features: Sequence[str],
    device: str | torch.device | None = None,
) -> pd.Series:
    r"""Compute local feature attribution by channel occlusion on a single window.

    For each sensor channel, the channel values across the window are set to
    0.0 (the standardised training mean). The returned change is:

    .. math::
        \\Delta = q_{50}(\\text{intact}) - q_{50}(\\text{occluded})

    A negative value indicates that the channel's observed values push
    predicted RUL down (accelerated wear), matching the direction of SHAP
    attributions (SPEC §11).

    Args:
        model: Trained or initialized PyTorch CNN model.
        x_window: Input window of shape ``(W, F)`` or ``(1, W, F)``.
        features: Ordered sequence of channel/sensor names of length ``F``.
        device: Device override for model evaluation (defaults to model's device).

    Returns:
        :class:`pandas.Series` mapping each feature name to its signed change
        in median predicted RUL (q50 in cycles).

    Raises:
        ValueError: If input dimensions mismatch or parameters are invalid.
    """
    feat_names = list(features)
    if not feat_names:
        raise ValueError("features must not be empty.")

    if isinstance(x_window, torch.Tensor):
        x_arr = x_window.detach().cpu().numpy().astype(np.float32)
    else:
        x_arr = np.asarray(x_window, dtype=np.float32)

    if x_arr.ndim == 2:
        x_arr = np.expand_dims(x_arr, axis=0)
    elif x_arr.ndim == 3 and x_arr.shape[0] == 1:
        pass
    else:
        raise ValueError(f"x_window must have shape (W, F) or (1, W, F), got {x_arr.shape}.")

    _, width, n_feats = x_arr.shape
    if n_feats != len(feat_names):
        raise ValueError(
            f"x_window feature dimension ({n_feats}) does not match "
            f"len(features)={len(feat_names)}."
        )

    # Build batched evaluation tensor: [intact_window, occ_0, occ_1, ..., occ_{F-1}]
    batch = np.empty((n_feats + 1, width, n_feats), dtype=np.float32)
    batch[0] = x_arr[0]
    for j in range(n_feats):
        occ_win = x_arr[0].copy()
        occ_win[:, j] = 0.0
        batch[j + 1] = occ_win

    q50_preds = _predict_q50(model, batch, batch_size=n_feats + 1, device=device)
    base_q50 = float(q50_preds[0])
    occ_q50 = q50_preds[1:]

    # Delta = intact - occluded
    deltas = (base_q50 - occ_q50).astype(np.float64)
    return pd.Series(deltas, index=feat_names, dtype=np.float64)
