"""Mean and Ridge regression baseline models for AeroGuard RUL estimation.

Implements the performance-floor constant predictor (``M0`` / :class:`MeanBaseline`)
and the L2-regularized linear baseline (``M1`` / :func:`fit_ridge`) operating on
the 56 tabular window features specified in ``docs/SPEC.md`` §8.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.linear_model import Ridge

from aeroguard.config import SEED
from aeroguard.metrics import mae, rmse
from aeroguard.utils import round_floats

logger = logging.getLogger(__name__)

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)

__all__ = [
    "DEFAULT_RIDGE_ALPHAS",
    "MeanBaseline",
    "fit_ridge",
]


def _validate_target_array(values: ArrayLike, name: str) -> np.ndarray:
    """Validate and convert a target vector to a non-empty 1D finite float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_tabular_matrix(
    features: pd.DataFrame | np.ndarray,
    n_expected_rows: int,
    name: str,
) -> int:
    """Validate a 2D tabular feature matrix against expected row count and finiteness."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array or DataFrame, got shape {arr.shape}.")
    if arr.shape[0] != n_expected_rows:
        raise ValueError(
            f"Row count mismatch for {name}: got {arr.shape[0]}, expected {n_expected_rows}."
        )
    if arr.shape[1] == 0:
        raise ValueError(f"{name} must have at least one feature column.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return int(arr.shape[1])


class MeanBaseline:
    """Constant RUL predictor returning the training-target sample mean (M0)."""

    def __init__(self) -> None:
        """Initialise an unfitted mean RUL predictor."""
        self.mean_: float | None = None

    def fit(
        self,
        X: Any = None,  # noqa: N803
        y: ArrayLike | None = None,
    ) -> MeanBaseline:
        """Fit the constant baseline by storing the mean of training RUL targets.

        Supports both ``fit(X, y)`` (scikit-learn style) and ``fit(y)`` or
        ``fit(y=y)`` since input features are ignored by the mean predictor.

        Args:
            X: Ignored feature matrix (or 1D target array when ``y`` is ``None``).
            y: Training target RUL vector of shape ``(N,)``.

        Returns:
            Fitted ``MeanBaseline`` instance.

        Raises:
            ValueError: If target values are missing, empty, non-1D, or non-finite,
                or if ``X`` and ``y`` lengths differ when both are provided.
        """
        if y is None:
            if X is None:
                raise ValueError("Target array y must be provided to MeanBaseline.fit().")
            candidate = np.asarray(X)
            if candidate.ndim != 1:
                raise ValueError(
                    "Target array y must be provided when X is not a 1D target vector."
                )
            y_arr = _validate_target_array(candidate, "y")
        else:
            y_arr = _validate_target_array(y, "y")
            if X is not None and hasattr(X, "__len__") and len(X) != y_arr.shape[0]:
                raise ValueError(f"Length mismatch between X ({len(X)}) and y ({y_arr.shape[0]}).")

        self.mean_ = float(np.mean(y_arr))
        logger.info("Fitted MeanBaseline on n=%d samples (mean=%.4f)", y_arr.size, self.mean_)
        return self

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the stored training mean for every sample in ``X``.

        Args:
            X: Feature matrix, DataFrame, or sequence whose leading dimension
                gives the number of predictions to emit.

        Returns:
            1D ``float64`` NumPy array of shape ``(len(X),)`` filled with
            ``self.mean_``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If ``X`` is a 0D scalar without a leading sample dimension.
        """
        if self.mean_ is None:
            raise RuntimeError("MeanBaseline must be fitted before calling predict().")
        if isinstance(X, np.ndarray) and X.ndim == 0:
            raise ValueError("X must have at least 1 dimension for MeanBaseline.predict().")
        n_samples = len(X)
        return np.full((n_samples,), self.mean_, dtype=np.float64)


def fit_ridge(
    X_tab_train: pd.DataFrame | np.ndarray,  # noqa: N803
    y_train: ArrayLike,
    X_tab_val: pd.DataFrame | np.ndarray,  # noqa: N803
    y_val: ArrayLike,
    alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
) -> tuple[Ridge, list[dict[str, float]]]:
    """Fit Ridge regression across ``alphas`` and select the best model by val RMSE.

    Args:
        X_tab_train: Training tabular features of shape ``(N_train, P)``.
        y_train: Training RUL targets of shape ``(N_train,)``.
        X_tab_val: Validation tabular features of shape ``(N_val, P)``.
        y_val: Validation RUL targets of shape ``(N_val,)``.
        alphas: Candidate L2 regularization penalties to evaluate on ``val``.

    Returns:
        Tuple ``(best_model, grid_results)`` where ``best_model`` is the fitted
        :class:`sklearn.linear_model.Ridge` achieving the lowest validation RMSE
        and ``grid_results`` is a list of dictionaries recording ``alpha``,
        ``train_rmse``, ``val_rmse``, and ``val_mae`` for each candidate.

    Raises:
        ValueError: If ``alphas`` is empty or invalid, or if inputs fail shape
            and finiteness checks.
    """
    alpha_values = [float(alpha) for alpha in alphas]
    if not alpha_values:
        raise ValueError("alphas must contain at least one regularization value.")
    if any((not np.isfinite(alpha)) or alpha < 0.0 for alpha in alpha_values):
        raise ValueError(f"All alphas must be finite and non-negative, got {alpha_values}.")

    y_train_arr = _validate_target_array(y_train, "y_train")
    y_val_arr = _validate_target_array(y_val, "y_val")
    n_train_cols = _validate_tabular_matrix(X_tab_train, y_train_arr.shape[0], "X_tab_train")
    n_val_cols = _validate_tabular_matrix(X_tab_val, y_val_arr.shape[0], "X_tab_val")
    if n_train_cols != n_val_cols:
        raise ValueError(
            f"Feature count mismatch: X_tab_train has {n_train_cols} columns, "
            f"X_tab_val has {n_val_cols} columns."
        )

    best_model: Ridge | None = None
    best_val_rmse = float("inf")
    grid_results: list[dict[str, float]] = []

    for alpha in alpha_values:
        candidate = Ridge(alpha=alpha, random_state=SEED)
        candidate.fit(X_tab_train, y_train_arr)

        train_pred = candidate.predict(X_tab_train)
        val_pred = candidate.predict(X_tab_val)
        train_rmse_val = rmse(y_train_arr, train_pred)
        val_rmse_val = rmse(y_val_arr, val_pred)
        val_mae_val = mae(y_val_arr, val_pred)

        grid_results.append(
            round_floats(
                {
                    "alpha": alpha,
                    "train_rmse": train_rmse_val,
                    "val_rmse": val_rmse_val,
                    "val_mae": val_mae_val,
                }
            )
        )
        if val_rmse_val < best_val_rmse:
            best_val_rmse = val_rmse_val
            best_model = candidate

    assert best_model is not None  # guaranteed because alpha_values is non-empty
    logger.info(
        "Selected Ridge alpha=%s with val_rmse=%.4f",
        best_model.alpha,
        best_val_rmse,
    )
    return best_model, grid_results
