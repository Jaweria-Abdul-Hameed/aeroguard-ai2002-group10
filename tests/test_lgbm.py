from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from aeroguard import evaluation, train_lgbm
from aeroguard.config import SEED
from aeroguard.datasets import build_standard_dataset
from aeroguard.metrics import rmse
from aeroguard.models.lgbm import (
    DEFAULT_LGBM_GRID,
    fit_lgbm_point,
    grid_search_lgbm,
    load_booster,
    save_booster,
)


def _make_synthetic_regression(
    seed: int = 123,
    n_train: int = 300,
    n_val: int = 100,
    n_test: int = 80,
    n_features: int = 8,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = [f"sensor_{idx}_mean" for idx in range(n_features)]
    x_tr = pd.DataFrame(rng.normal(size=(n_train, n_features)), columns=cols)
    x_val = pd.DataFrame(rng.normal(size=(n_val, n_features)), columns=cols)
    x_te = pd.DataFrame(rng.normal(size=(n_test, n_features)), columns=cols)

    def _target(df: pd.DataFrame, noise_scale: float) -> np.ndarray:
        signal = 15.0 * df["sensor_0_mean"] - 8.0 * np.abs(df["sensor_1_mean"]) + 4.0 * (
            df["sensor_2_mean"] > 0.0
        )
        return (50.0 + signal + rng.normal(scale=noise_scale, size=len(df))).to_numpy(dtype=float)

    return x_tr, _target(x_tr, 0.5), x_val, _target(x_val, 0.5), x_te, _target(x_te, 0.5)


def test_fit_lgbm_point_and_save_load_booster_predict_identically(tmp_path: Path) -> None:
    x_tr, y_tr, x_val, y_val, x_te, y_te = _make_synthetic_regression()

    model = fit_lgbm_point(
        x_tr,
        y_tr,
        x_val,
        y_val,
        params={"num_leaves": 15, "min_child_samples": 10},
    )
    assert isinstance(model, lgb.LGBMRegressor)
    assert 0 < model.best_iteration_ < model.get_params()["n_estimators"]

    preds_df = model.predict(x_te)
    assert preds_df.shape == (len(x_te),)
    assert np.all(np.isfinite(preds_df))
    assert rmse(y_te, preds_df) < 5.0

    booster_path = save_booster(model, tmp_path / "nested" / "lgbm_point.txt")
    assert booster_path.is_file()
    assert booster_path.stat().st_size > 0

    reloaded = load_booster(booster_path)
    assert isinstance(reloaded, lgb.Booster)
    assert reloaded.feature_name() == list(x_tr.columns)
    assert reloaded.num_trees() == model.best_iteration_

    reloaded_preds_df = reloaded.predict(x_te)
    reloaded_preds_np = reloaded.predict(x_te.to_numpy())
    assert np.allclose(preds_df, reloaded_preds_df, rtol=0.0, atol=1e-12)
    assert np.allclose(preds_df, reloaded_preds_np, rtol=0.0, atol=1e-12)

    with pytest.raises(RuntimeError, match="fitted"):
        save_booster(lgb.LGBMRegressor(), tmp_path / "unfitted.txt")
    with pytest.raises(FileNotFoundError, match="not found"):
        load_booster(tmp_path / "does_not_exist.txt")


def test_grid_search_lgbm_selects_lowest_val_rmse_over_spec_grid() -> None:
    x_tr, y_tr, x_val, y_val, _, _ = _make_synthetic_regression(n_train=240, n_val=90)

    best_model, best_params, grid_results = grid_search_lgbm(
        x_tr,
        y_tr,
        x_val,
        y_val,
        base_params={"n_estimators": 250},
        early_stopping_rounds=25,
    )

    assert len(grid_results) == (
        len(DEFAULT_LGBM_GRID["num_leaves"]) * len(DEFAULT_LGBM_GRID["min_child_samples"])
    )
    seen_pairs = {(row["num_leaves"], row["min_child_samples"]) for row in grid_results}
    assert seen_pairs == {(15, 20), (15, 50), (31, 20), (31, 50)}

    best_row = min(grid_results, key=lambda row: row["val_rmse"])
    assert best_params["num_leaves"] == best_row["num_leaves"]
    assert best_params["min_child_samples"] == best_row["min_child_samples"]
    assert best_params["objective"] == "regression"
    assert best_params["learning_rate"] == pytest.approx(0.05)
    assert best_params["subsample"] == pytest.approx(0.8)
    assert best_params["subsample_freq"] == 1
    assert best_params["colsample_bytree"] == pytest.approx(0.8)
    assert best_params["random_state"] == SEED
    assert rmse(y_val, best_model.predict(x_val)) == pytest.approx(best_row["val_rmse"], abs=1e-4)

    with pytest.raises(ValueError, match="Feature count mismatch"):
        grid_search_lgbm(x_tr, y_tr, x_val.iloc[:, :-1], y_val)
    with pytest.raises(ValueError, match="empty"):
        grid_search_lgbm(x_tr, y_tr, x_val, y_val, param_grid={})


def test_plot_feature_importance_creates_png(tmp_path: Path) -> None:
    x_tr, y_tr, x_val, y_val, _, _ = _make_synthetic_regression(n_features=24)
    model = fit_lgbm_point(
        x_tr,
        y_tr,
        x_val,
        y_val,
        params={"n_estimators": 100, "num_leaves": 15, "min_child_samples": 10},
        early_stopping_rounds=20,
    )
    booster_path = save_booster(model, tmp_path / "booster.txt")
    booster = load_booster(booster_path)

    fig_path = train_lgbm.plot_feature_importance(
        booster,
        tmp_path / "importance.png",
        subset="SYNTH",
        top_n=20,
    )
    assert fig_path.is_file()
    raw = fig_path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 1024


def test_run_lgbm_persists_artifacts_metrics_and_figures_in_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics_dir = tmp_path / "metrics"
    model_dir = tmp_path / "models" / "fd001"
    figures_dir = tmp_path / "figures"
    monkeypatch.setattr(evaluation, "METRICS_DIR", metrics_dir)

    result = train_lgbm.run_lgbm(
        subset="FD001",
        model_dir=model_dir,
        metrics_name="lgbm_fd001",
        figures_dir=figures_dir,
    )

    booster_path = model_dir / "lgbm_point.txt"
    metrics_path = metrics_dir / "lgbm_fd001.json"
    pred_fig = figures_dir / "lgbm_pred_vs_true_fd001.png"
    imp_fig = figures_dir / "lgbm_feature_importance_fd001.png"

    assert booster_path.is_file()
    assert metrics_path.is_file()
    assert pred_fig.is_file() and pred_fig.stat().st_size > 1024
    assert imp_fig.is_file() and imp_fig.stat().st_size > 1024

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert {"best_params", "best_iteration", "grid", "records", "created"}.issubset(payload.keys())
    assert len(payload["grid"]) == 4
    assert payload["best_iteration"] > 0

    splits = {rec["split"] for rec in payload["records"]}
    assert splits == {"val", "test_last", "test_all"}
    for rec in payload["records"]:
        assert rec["model"] == "lgbm"
        if rec["split"] == "val":
            assert "rmse_uncapped" not in rec
        else:
            assert "rmse_uncapped" in rec

    prepared = build_standard_dataset(subset="FD001", fit_on="FD001")
    reloaded = load_booster(booster_path)
    reloaded_preds = reloaded.predict(prepared.tabular("test"))
    test_last_rec = next(rec for rec in result["records"] if rec["split"] == "test_last")
    assert round(rmse(prepared.splits["test"]["y"], reloaded_preds), 4) == test_last_rec["rmse"]


def test_train_lgbm_cli_help_works() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "aeroguard.train_lgbm", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--subset" in proc.stdout
