"""LightGBM point and quantile regression models for AeroGuard RUL estimation.

Implements the strong tabular gradient-boosted decision tree benchmark (``M2``)
and the q10/q50/q90 quantile interval benchmark (``M2q``) from ``docs/SPEC.md`` §8
using 56 summary window features, validation early stopping, hyperparameter grid
search, and text-format ``Booster`` persistence.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from aeroguard.config import INTERVAL_HIGH_Q, INTERVAL_LOW_Q, MEDIAN_INDEX, QUANTILES, SEED
from aeroguard.metrics import mae, rmse
from aeroguard.utils import ensure_dir, round_floats

logger = logging.getLogger(__name__)

EARLY_STOPPING_ROUNDS: int = 100
DEFAULT_LGBM_QUANTILES: tuple[float, float, float] = (
    INTERVAL_LOW_Q,
    QUANTILES[MEDIAN_INDEX],
    INTERVAL_HIGH_Q,
)
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "learning_rate": 0.05,
    "n_estimators": 3000,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "num_leaves": 31,
    "min_child_samples": 20,
    "random_state": SEED,
    "verbose": -1,
}
DEFAULT_LGBM_GRID: dict[str, tuple[int, ...]] = {
    "num_leaves": (15, 31),
    "min_child_samples": (20, 50),
}

__all__ = [
    "DEFAULT_LGBM_GRID",
    "DEFAULT_LGBM_PARAMS",
    "DEFAULT_LGBM_QUANTILES",
    "EARLY_STOPPING_ROUNDS",
    "fit_lgbm_point",
    "fit_lgbm_quantiles",
    "grid_search_lgbm",
    "load_booster",
    "predict_lgbm_quantiles",
    "save_booster",
]


def _validate_targets(values: ArrayLike, name: str) -> np.ndarray:
    """Validate and convert a target vector to a non-empty 1D finite float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _validate_features(
    features: pd.DataFrame | np.ndarray,
    expected_rows: int,
    name: str,
) -> tuple[int, list[str] | None]:
    """Validate a 2D feature table and return column count plus optional names."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array or DataFrame, got shape {arr.shape}.")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"Row count mismatch for {name}: got {arr.shape[0]}, expected {expected_rows}."
        )
    if arr.shape[1] == 0:
        raise ValueError(f"{name} must have at least one feature column.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    col_names = list(features.columns) if isinstance(features, pd.DataFrame) else None
    return int(arr.shape[1]), col_names


def _validate_fit_inputs(
    Xtr: pd.DataFrame | np.ndarray,  # noqa: N803
    ytr: ArrayLike,
    Xval: pd.DataFrame | np.ndarray,  # noqa: N803
    yval: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate train and validation feature matrices and target arrays."""
    ytr_arr = _validate_targets(ytr, "ytr")
    yval_arr = _validate_targets(yval, "yval")
    n_tr_cols, tr_cols = _validate_features(Xtr, ytr_arr.shape[0], "Xtr")
    n_val_cols, val_cols = _validate_features(Xval, yval_arr.shape[0], "Xval")
    if n_tr_cols != n_val_cols:
        raise ValueError(
            f"Feature count mismatch: Xtr has {n_tr_cols} columns, Xval has {n_val_cols} columns."
        )
    if tr_cols is not None and val_cols is not None and tr_cols != val_cols:
        raise ValueError("Feature column names in Xtr and Xval must match in order.")
    return ytr_arr, yval_arr


def _effective_best_iteration(model: lgb.LGBMRegressor) -> int:
    """Return the active tree count after early stopping (or full fitted trees)."""
    best_iter = getattr(model, "best_iteration_", 0) or 0
    if best_iter > 0:
        return int(best_iter)
    return int(model.booster_.current_iteration())


def _expand_param_grid(
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Expand a parameter grid mapping or candidate sequence into concrete dicts."""
    if param_grid is None:
        grid_source: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]] = DEFAULT_LGBM_GRID
    else:
        grid_source = param_grid

    if isinstance(grid_source, Mapping):
        if not grid_source:
            raise ValueError("param_grid mapping must not be empty.")
        keys = list(grid_source.keys())
        value_lists: list[list[Any]] = []
        for key in keys:
            vals = list(grid_source[key])
            if not vals:
                raise ValueError(f"param_grid entry for {key!r} must not be empty.")
            value_lists.append(vals)
        return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*value_lists)]

    candidates = [dict(item) for item in grid_source]
    if not candidates:
        raise ValueError("param_grid sequence must not be empty.")
    return candidates


def fit_lgbm_point(
    Xtr: pd.DataFrame | np.ndarray,  # noqa: N803
    ytr: ArrayLike,
    Xval: pd.DataFrame | np.ndarray,  # noqa: N803
    yval: ArrayLike,
    params: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> lgb.LGBMRegressor:
    """Fit a LightGBM point regressor with validation early stopping.

    Uses the SPEC §8 hyperparameters as defaults (``objective="regression"``,
    ``learning_rate=0.05``, ``n_estimators=3000``, ``subsample=0.8``,
    ``subsample_freq=1``, ``colsample_bytree=0.8``, ``random_state=SEED``,
    ``verbose=-1``) merged with any overrides in ``params``.

    Args:
        Xtr: Training tabular features of shape ``(N_train, P)``.
        ytr: Training RUL targets of shape ``(N_train,)``.
        Xval: Validation tabular features of shape ``(N_val, P)``.
        yval: Validation RUL targets of shape ``(N_val,)``.
        params: Optional hyperparameter overrides merged onto
            :data:`DEFAULT_LGBM_PARAMS`.
        early_stopping_rounds: Number of validation rounds without RMSE
            improvement before stopping early (defaults to ``100``).

    Returns:
        Fitted :class:`lightgbm.LGBMRegressor` instance.

    Raises:
        ValueError: If inputs fail shape/finiteness checks or
            ``early_stopping_rounds`` is not positive.
    """
    if early_stopping_rounds < 1:
        raise ValueError(
            f"early_stopping_rounds must be at least 1, got {early_stopping_rounds}."
        )

    ytr_arr, yval_arr = _validate_fit_inputs(Xtr, ytr, Xval, yval)

    merged_params = dict(DEFAULT_LGBM_PARAMS)
    if params is not None:
        merged_params.update(params)

    model = lgb.LGBMRegressor(**merged_params)
    model.fit(
        Xtr,
        ytr_arr,
        eval_X=Xval,
        eval_y=yval_arr,
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    logger.debug(
        "Fitted LGBMRegressor (num_leaves=%s, min_child_samples=%s, best_iteration=%d)",
        merged_params.get("num_leaves"),
        merged_params.get("min_child_samples"),
        _effective_best_iteration(model),
    )
    return model


def grid_search_lgbm(
    Xtr: pd.DataFrame | np.ndarray,  # noqa: N803
    ytr: ArrayLike,
    Xval: pd.DataFrame | np.ndarray,  # noqa: N803
    yval: ArrayLike,
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]] | None = None,
    base_params: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> tuple[lgb.LGBMRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Search a LightGBM hyperparameter grid and select the lowest validation RMSE.

    By default searches ``DEFAULT_LGBM_GRID`` (``num_leaves`` in ``{15, 31}``
    x ``min_child_samples`` in ``{20, 50}``) per SPEC §8.

    Args:
        Xtr: Training tabular features of shape ``(N_train, P)``.
        ytr: Training RUL targets of shape ``(N_train,)``.
        Xval: Validation tabular features of shape ``(N_val, P)``.
        yval: Validation RUL targets of shape ``(N_val,)``.
        param_grid: Grid mapping ``{param: values}`` or explicit sequence of
            parameter dicts. Defaults to :data:`DEFAULT_LGBM_GRID`.
        base_params: Optional shared hyperparameter overrides applied before
            each grid candidate.
        early_stopping_rounds: Validation early-stopping patience in rounds.

    Returns:
        Tuple ``(best_model, best_params, grid_results)`` where ``best_model``
        is the winning :class:`lightgbm.LGBMRegressor`, ``best_params`` is its
        complete parameter dictionary, and ``grid_results`` records candidate
        parameters, ``best_iteration``, ``train_rmse``, ``val_rmse``, and
        ``val_mae``.

    Raises:
        ValueError: If inputs fail validation or ``param_grid`` is empty.
    """
    ytr_arr, yval_arr = _validate_fit_inputs(Xtr, ytr, Xval, yval)
    candidates = _expand_param_grid(param_grid)

    best_model: lgb.LGBMRegressor | None = None
    best_params: dict[str, Any] = {}
    best_val_rmse = float("inf")
    grid_results: list[dict[str, Any]] = []

    for candidate in candidates:
        cand_params = dict(DEFAULT_LGBM_PARAMS)
        if base_params is not None:
            cand_params.update(base_params)
        cand_params.update(candidate)

        model = fit_lgbm_point(
            Xtr,
            ytr_arr,
            Xval,
            yval_arr,
            params=cand_params,
            early_stopping_rounds=early_stopping_rounds,
        )
        train_pred = model.predict(Xtr)
        val_pred = model.predict(Xval)
        train_rmse_val = rmse(ytr_arr, train_pred)
        val_rmse_val = rmse(yval_arr, val_pred)
        val_mae_val = mae(yval_arr, val_pred)
        best_iter = _effective_best_iteration(model)

        grid_results.append(
            round_floats(
                {
                    **candidate,
                    "best_iteration": best_iter,
                    "train_rmse": train_rmse_val,
                    "val_rmse": val_rmse_val,
                    "val_mae": val_mae_val,
                }
            )
        )
        logger.info(
            "Grid candidate %s -> best_iter=%d, train_rmse=%.4f, val_rmse=%.4f",
            candidate,
            best_iter,
            train_rmse_val,
            val_rmse_val,
        )
        if val_rmse_val < best_val_rmse:
            best_val_rmse = val_rmse_val
            best_model = model
            best_params = dict(cand_params)

    assert best_model is not None  # guaranteed because candidates is non-empty
    logger.info(
        "Selected LightGBM params=%s (best_iteration=%d, val_rmse=%.4f)",
        {k: best_params.get(k) for k in ("num_leaves", "min_child_samples")},
        _effective_best_iteration(best_model),
        best_val_rmse,
    )
    return best_model, best_params, grid_results


def fit_lgbm_quantiles(
    Xtr: pd.DataFrame | np.ndarray,  # noqa: N803
    ytr: ArrayLike,
    Xval: pd.DataFrame | np.ndarray,  # noqa: N803
    yval: ArrayLike,
    params: Mapping[str, Any] | None = None,
    alphas: Sequence[float] = DEFAULT_LGBM_QUANTILES,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
) -> dict[float, lgb.LGBMRegressor]:
    """Fit independent LightGBM quantile regressors for each level in ``alphas``.

    Trains one :class:`lightgbm.LGBMRegressor` per quantile level using
    ``objective="quantile"`` and validation early stopping on the ``"quantile"``
    (pinball) metric per ``docs/SPEC.md`` §8 (``M2q``).

    Args:
        Xtr: Training tabular features of shape ``(N_train, P)``.
        ytr: Training RUL targets of shape ``(N_train,)``.
        Xval: Validation tabular features of shape ``(N_val, P)``.
        yval: Validation RUL targets of shape ``(N_val,)``.
        params: Optional base hyperparameters (e.g., best point params from
            :func:`grid_search_lgbm`), merged onto :data:`DEFAULT_LGBM_PARAMS`.
            ``objective`` and ``alpha`` are always set per quantile.
        alphas: Strictly interior quantile levels in ``(0, 1)``. Defaults to
            ``(0.10, 0.50, 0.90)`` from ``aeroguard.config``.
        early_stopping_rounds: Validation early-stopping patience in rounds.

    Returns:
        Dictionary mapping each sorted quantile level ``alpha`` (float) to its
        fitted :class:`lightgbm.LGBMRegressor`.

    Raises:
        ValueError: If inputs fail validation, ``early_stopping_rounds < 1``,
            or ``alphas`` is empty, contains duplicates, or lies outside ``(0, 1)``.
    """
    if early_stopping_rounds < 1:
        raise ValueError(
            f"early_stopping_rounds must be at least 1, got {early_stopping_rounds}."
        )

    ytr_arr, yval_arr = _validate_fit_inputs(Xtr, ytr, Xval, yval)

    alpha_values = [float(alpha) for alpha in alphas]
    if not alpha_values:
        raise ValueError("alphas must not be empty.")
    for alpha in alpha_values:
        if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise ValueError(f"Each quantile alpha must lie strictly in (0, 1), got {alpha}.")
    if len(set(alpha_values)) != len(alpha_values):
        raise ValueError("alphas must not contain duplicate quantile levels.")

    base_params = dict(DEFAULT_LGBM_PARAMS)
    if params is not None:
        base_params.update(params)
    # Ensure early stopping tracks only the quantile validation metric.
    base_params.pop("metric", None)

    models: dict[float, lgb.LGBMRegressor] = {}
    for alpha in sorted(alpha_values):
        q_params = dict(base_params)
        q_params["objective"] = "quantile"
        q_params["alpha"] = alpha

        model = lgb.LGBMRegressor(**q_params)
        model.fit(
            Xtr,
            ytr_arr,
            eval_X=Xval,
            eval_y=yval_arr,
            eval_metric="quantile",
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        best_iter = _effective_best_iteration(model)
        logger.info(
            "Fitted LightGBM quantile alpha=%.2f (num_leaves=%s, min_child_samples=%s, "
            "best_iteration=%d)",
            alpha,
            q_params.get("num_leaves"),
            q_params.get("min_child_samples"),
            best_iter,
        )
        models[alpha] = model
    return models


def predict_lgbm_quantiles(
    models: Mapping[float, lgb.LGBMModel | lgb.Booster],
    X: pd.DataFrame | np.ndarray,  # noqa: N803
) -> np.ndarray:
    """Predict quantile estimates and sort each row to prevent crossing.

    Args:
        models: Mapping from quantile level ``alpha`` to fitted LightGBM model
            (``LGBMModel`` or reloaded ``Booster``), ordered ascending by key.
        X: Input tabular features of shape ``(N, P)``.

    Returns:
        NumPy ``float64`` array of shape ``(N, K)`` (``(N, 3)`` for q10/q50/q90)
        sorted in non-decreasing order along each row.

    Raises:
        ValueError: If ``models`` is empty or ``X`` fails 2D finite validation.
    """
    if not models:
        raise ValueError("models mapping must not be empty.")

    x_arr = np.asarray(X, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array or DataFrame, got shape {x_arr.shape}.")
    if x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError(f"X must have at least one row and one column, got {x_arr.shape}.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X must contain only finite values.")

    ordered_keys = sorted(models.keys(), key=float)
    columns: list[np.ndarray] = []
    for key in ordered_keys:
        pred = np.asarray(models[key].predict(X), dtype=np.float64)
        if pred.shape != (x_arr.shape[0],):
            raise ValueError(
                f"Expected predictions of shape ({x_arr.shape[0]},) for alpha={key}, "
                f"got {pred.shape}."
            )
        columns.append(pred)

    stacked = np.column_stack(columns)
    # Independent quantile boosters can occasionally cross; row-wise sort enforces monotonicity.
    return np.sort(stacked, axis=1)


def save_booster(model: lgb.LGBMModel | lgb.Booster, path: str | Path) -> Path:
    """Save a fitted LightGBM regressor or ``Booster`` to a text model file.

    Args:
        model: Fitted scikit-learn wrapper (with ``booster_``) or
            :class:`lightgbm.Booster` instance.
        path: Destination model file path (parent directories are created).

    Returns:
        Resolved ``Path`` written to disk.

    Raises:
        TypeError: If ``model`` is neither an unfitted/invalid object nor a
            :class:`lightgbm.Booster` / :class:`lightgbm.LGBMModel`.
        RuntimeError: If an :class:`lightgbm.LGBMModel` is not yet fitted.
    """
    if isinstance(model, lgb.Booster):
        booster = model
        num_iter = booster.best_iteration if booster.best_iteration > 0 else None
    elif isinstance(model, lgb.LGBMModel):
        if not hasattr(model, "booster_") or model.booster_ is None:
            raise RuntimeError("LGBMModel must be fitted before calling save_booster().")
        booster = model.booster_
        best_iter = getattr(model, "best_iteration_", 0) or 0
        num_iter = int(best_iter) if best_iter > 0 else None
    else:
        raise TypeError(
            f"Expected lightgbm.LGBMModel or lightgbm.Booster, got {type(model).__name__}."
        )

    target = Path(path)
    ensure_dir(target.parent)
    booster.save_model(str(target), num_iteration=num_iter)
    logger.info("Saved LightGBM booster to %s", target)
    return target


def load_booster(path: str | Path) -> lgb.Booster:
    """Load a persisted LightGBM ``Booster`` from a text model file.

    Args:
        path: Path to a saved LightGBM model file.

    Returns:
        Loaded :class:`lightgbm.Booster` ready for prediction and SHAP.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"LightGBM booster file not found: {source}")
    booster = lgb.Booster(model_file=str(source))
    logger.debug("Loaded LightGBM booster from %s (%d trees)", source, booster.num_trees())
    return booster
