from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from aeroguard import evaluation, train_baselines
from aeroguard.config import FEATURES_14, RUL_CAP, WINDOW
from aeroguard.datasets import build_standard_dataset
from aeroguard.metrics import rmse
from aeroguard.models.baselines import DEFAULT_RIDGE_ALPHAS, MeanBaseline, fit_ridge


def test_mean_baseline_predicts_hand_computed_mean_and_validates_inputs() -> None:
    x_train = np.zeros((4, 3), dtype=np.float64)
    y_train = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    model = MeanBaseline().fit(x_train, y_train)

    assert model.mean_ == pytest.approx(25.0)

    x_test = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    preds = model.predict(x_test)
    assert preds.shape == (3,)
    assert preds.dtype == np.float64
    assert np.allclose(preds, 25.0)

    # Also supports direct 1D target fit(y).
    shorthand = MeanBaseline().fit(np.array([2.0, 6.0]))
    assert shorthand.mean_ == pytest.approx(4.0)
    assert np.allclose(shorthand.predict(np.zeros((2, 1))), [4.0, 4.0])

    with pytest.raises(RuntimeError, match="fitted"):
        MeanBaseline().predict(x_test)
    with pytest.raises(ValueError, match="Length mismatch"):
        MeanBaseline().fit(np.zeros((2, 3)), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="empty"):
        MeanBaseline().fit(y=np.array([]))


def test_fit_ridge_recovers_toy_linear_problem_with_low_error() -> None:
    rng = np.random.default_rng(123)
    true_weights = np.array([3.0, -2.0, 0.5], dtype=np.float64)
    true_bias = 7.0

    x_train = rng.normal(size=(80, 3))
    y_train = x_train @ true_weights + true_bias
    x_val = rng.normal(size=(40, 3))
    y_val = x_val @ true_weights + true_bias
    x_test = rng.normal(size=(30, 3))
    y_test = x_test @ true_weights + true_bias

    model, grid = fit_ridge(x_train, y_train, x_val, y_val)

    assert isinstance(model, Ridge)
    assert [row["alpha"] for row in grid] == list(DEFAULT_RIDGE_ALPHAS)
    best_grid_row = min(grid, key=lambda row: row["val_rmse"])
    assert float(model.alpha) == pytest.approx(best_grid_row["alpha"])

    test_preds = model.predict(x_test)
    assert rmse(y_test, test_preds) < 1e-2
    assert np.allclose(model.coef_, true_weights, atol=1e-2)
    assert model.intercept_ == pytest.approx(true_bias, abs=1e-2)


def test_fit_ridge_selects_alpha_by_val_rmse_not_train_rmse() -> None:
    rng = np.random.default_rng(7)
    # High-dimensional collinear features with noise so tiny alpha overfits train.
    n_train, n_val, n_features = 25, 40, 24
    signal_train = rng.normal(size=(n_train, 1))
    x_train = np.hstack([signal_train, rng.normal(scale=0.35, size=(n_train, n_features - 1))])
    y_train = 4.0 * signal_train[:, 0] + rng.normal(scale=0.8, size=n_train)

    signal_val = rng.normal(size=(n_val, 1))
    x_val = np.hstack([signal_val, rng.normal(scale=0.35, size=(n_val, n_features - 1))])
    y_val = 4.0 * signal_val[:, 0]

    model, grid = fit_ridge(x_train, y_train, x_val, y_val, alphas=(0.001, 10.0, 100.0))

    assert len(grid) == 3
    best_row = min(grid, key=lambda row: row["val_rmse"])
    assert float(model.alpha) == pytest.approx(best_row["alpha"])
    assert float(model.alpha) > 0.001
    assert grid[0]["train_rmse"] < grid[-1]["train_rmse"]

    with pytest.raises(ValueError, match="alphas"):
        fit_ridge(x_train, y_train, x_val, y_val, alphas=())
    with pytest.raises(ValueError, match="Feature count mismatch"):
        fit_ridge(x_train, y_train, x_val[:, :-1], y_val)


def test_run_baselines_persists_artifacts_and_metrics_in_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics_dir = tmp_path / "metrics"
    model_dir = tmp_path / "models" / "fd001"
    monkeypatch.setattr(evaluation, "METRICS_DIR", metrics_dir)

    # Pre-seed metadata to confirm update_json preserves existing keys.
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "metadata.json").write_text(
        json.dumps({"preexisting_key": "keep_me"}),
        encoding="utf-8",
    )

    result = train_baselines.run_baselines(
        subset="FD001",
        model_dir=model_dir,
        metrics_name="baselines_fd001",
    )

    scaler_path = model_dir / "scaler.joblib"
    ridge_path = model_dir / "ridge.joblib"
    metadata_path = model_dir / "metadata.json"
    metrics_path = metrics_dir / "baselines_fd001.json"
    assert scaler_path.is_file()
    assert ridge_path.is_file()
    assert metadata_path.is_file()
    assert metrics_path.is_file()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["preexisting_key"] == "keep_me"
    assert metadata["subset"] == "FD001"
    assert metadata["features"] == FEATURES_14
    assert metadata["window"] == WINDOW
    assert metadata["cap"] == RUL_CAP
    assert set(metadata["split_sizes"].keys()) == {
        "train",
        "val",
        "calib",
        "test_last",
        "test_all",
    }
    assert "python" in metadata["library_versions"]
    assert "scikit_learn" in metadata["library_versions"]
    assert "timestamp" in metadata

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(["records", "ridge_grid", "created"]).issubset(payload.keys())
    assert len(payload["ridge_grid"]) == len(DEFAULT_RIDGE_ALPHAS)
    assert len(payload["records"]) == 6

    combos = {(rec["model"], rec["split"]) for rec in payload["records"]}
    assert combos == {
        ("mean_baseline", "val"),
        ("mean_baseline", "test_last"),
        ("mean_baseline", "test_all"),
        ("ridge", "val"),
        ("ridge", "test_last"),
        ("ridge", "test_all"),
    }
    for rec in payload["records"]:
        if rec["split"] == "val":
            assert "rmse_uncapped" not in rec
        else:
            assert "rmse_uncapped" in rec

    # Saved Ridge artifact reproduces offline test_last predictions identically.
    loaded_ridge = joblib.load(ridge_path)
    loaded_scaler = joblib.load(scaler_path)
    prepared = build_standard_dataset(subset="FD001", fit_on="FD001")
    assert np.allclose(loaded_scaler.mean_, prepared.scaler.mean_)
    reloaded_preds = loaded_ridge.predict(prepared.tabular("test"))
    test_last_ridge = next(
        rec
        for rec in result["records"]
        if rec["model"] == "ridge" and rec["split"] == "test_last"
    )
    assert round(rmse(prepared.splits["test"]["y"], reloaded_preds), 4) == test_last_ridge["rmse"]


def test_train_baselines_cli_help_works() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "aeroguard.train_baselines", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--subset" in proc.stdout
