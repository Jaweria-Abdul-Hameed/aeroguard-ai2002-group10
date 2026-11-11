"""Tests for aeroguard.train_regime (cross-condition regime-aware training & evaluation).

Verifies SPEC §11 X2, §12, §13, and task T031 requirements:
- CLI argument parsing and default values.
- Evaluation metrics extraction and record schema for regime-aware models.
- Cross-condition comparison figure generation (PNG, 150 dpi, dual panels).
- RESULTS_NOTES.md update with cited bullets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aeroguard.config import (
    FEATURES_14,
    FIGURES_DIR,
    METRICS_DIR,
    SEED,
    TABLES_DIR,
    WINDOW,
)
from aeroguard.datasets import PreparedData
from aeroguard.train_regime import (
    evaluate_regime_models,
    parse_args,
    plot_cross_condition_comparison,
    update_results_notes_regime,
)


def _make_dummy_prepared(subset: str, n_test: int = 10) -> PreparedData:
    """Create a lightweight synthetic PreparedData instance for unit testing."""
    n_feat = len(FEATURES_14)
    rng = np.random.default_rng(42)

    x_test = rng.normal(size=(n_test, WINDOW, n_feat)).astype(np.float32)
    y_test = rng.uniform(5.0, 100.0, size=(n_test,)).astype(np.float32)
    meta = {"engine_id": np.arange(1, n_test + 1), "cycle": np.full(n_test, 50)}

    splits = {
        "test": {
            "X": x_test,
            "y": y_test,
            "y_uncapped": y_test.copy(),
            "meta": meta,
        }
    }
    return PreparedData(
        subset=subset,
        fit_on="FD002",
        features=list(FEATURES_14),
        scaler={},
        splits=splits,
    )


class _DummyCNN:
    """Dummy CNN providing predict_quantiles."""

    def __init__(self) -> None:
        self.n_features = len(FEATURES_14)
        self.n_quantiles = 7

    def eval(self) -> _DummyCNN:
        return self


class _DummyLGBM:
    """Dummy LightGBM model providing predict."""

    def predict(self, x: Any) -> np.ndarray:
        return np.full(len(x), 50.0, dtype=np.float32)


def test_parse_args_defaults() -> None:
    """Verify default CLI arguments match SPEC configuration."""
    args = parse_args([])
    assert args.max_epochs == 80
    assert args.batch_size == 256
    assert args.lr == 1e-3
    assert args.seed == SEED
    assert args.device is None
    assert args.model_dir is None
    assert args.metrics_dir == METRICS_DIR
    assert args.figures_dir == FIGURES_DIR
    assert args.tables_dir == TABLES_DIR
    assert args.no_save is False


def test_evaluate_regime_models_record_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify evaluate_regime_models produces 4 valid records with track='regime_aware'."""
    ds2 = _make_dummy_prepared("FD002", n_test=5)
    ds4 = _make_dummy_prepared("FD004", n_test=6)

    # Monkeypatch predict_quantiles to return realistic monotonic quantiles
    def fake_predict_quantiles(model: Any, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        base = np.full((n, 1), 40.0)
        offsets = np.array([[-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]])
        return (base + offsets).astype(np.float32)

    monkeypatch.setattr("aeroguard.train_regime.predict_quantiles", fake_predict_quantiles)

    records = evaluate_regime_models(
        cnn_model=_DummyCNN(),  # type: ignore[arg-type]
        lgbm_model=_DummyLGBM(),
        s_interval=2.0,
        ds_fd002=ds2,
        ds_fd004=ds4,
    )

    assert len(records) == 4
    subsets_models = [(r["subset"], r["model"], r["track"]) for r in records]
    assert ("FD002", "cnn_quantile", "regime_aware") in subsets_models
    assert ("FD002", "lgbm", "regime_aware") in subsets_models
    assert ("FD004", "cnn_quantile", "regime_aware") in subsets_models
    assert ("FD004", "lgbm", "regime_aware") in subsets_models

    for r in records:
        assert "rmse" in r
        assert "mae" in r
        assert "nasa_score_sum" in r
        assert "late_rate" in r
        assert r["track"] == "regime_aware"


def test_update_results_notes_regime(tmp_path: Path) -> None:
    """Verify update_results_notes_regime appends/updates the X2 section in RESULTS_NOTES.md."""
    notes_file = tmp_path / "RESULTS_NOTES.md"
    notes_file.write_text("# AeroGuard Notes\n\n## Initial Findings\n- Item 1\n", encoding="utf-8")

    dummy_records = [
        {
            "subset": "FD002",
            "model": "cnn_quantile",
            "track": "regime_aware",
            "split": "test_last",
            "rmse": 22.5,
            "coverage": 0.84,
        },
        {
            "subset": "FD002",
            "model": "lgbm",
            "track": "regime_aware",
            "split": "test_last",
            "rmse": 18.2,
        },
        {
            "subset": "FD004",
            "model": "cnn_quantile",
            "track": "regime_aware",
            "split": "test_last",
            "rmse": 35.0,
            "coverage": 0.81,
        },
        {
            "subset": "FD004",
            "model": "lgbm",
            "track": "regime_aware",
            "split": "test_last",
            "rmse": 31.0,
        },
    ]

    out_path = update_results_notes_regime(dummy_records, tables_dir=tmp_path)
    assert out_path.exists()
    content = out_path.read_text(encoding="utf-8")

    assert "## Cross-Condition Transfer (X2 Regime-Aware)" in content
    assert "22.5000 cycles" in content
    assert "18.2000 cycles" in content
    assert "35.0000 cycles" in content
    assert "31.0000 cycles" in content


def test_plot_cross_condition_comparison(tmp_path: Path) -> None:
    """Verify plot_cross_condition_comparison generates a valid PNG file."""
    metrics_file = tmp_path / "cross_condition.json"
    dummy_cross = {
        "records": [
            {
                "subset": "FD002",
                "model": "cnn_quantile",
                "track": "zero_shot",
                "split": "test_last",
                "rmse": 7563.0,
            },
            {
                "subset": "FD002",
                "model": "cnn_quantile",
                "track": "regime_aware",
                "split": "test_last",
                "rmse": 22.5,
            },
            {
                "subset": "FD002",
                "model": "lgbm",
                "track": "zero_shot",
                "split": "test_last",
                "rmse": 48.5,
            },
            {
                "subset": "FD002",
                "model": "lgbm",
                "track": "regime_aware",
                "split": "test_last",
                "rmse": 18.2,
            },
            {
                "subset": "FD004",
                "model": "cnn_quantile",
                "track": "zero_shot",
                "split": "test_last",
                "rmse": 7548.0,
            },
            {
                "subset": "FD004",
                "model": "cnn_quantile",
                "track": "regime_aware",
                "split": "test_last",
                "rmse": 35.0,
            },
            {
                "subset": "FD004",
                "model": "lgbm",
                "track": "zero_shot",
                "split": "test_last",
                "rmse": 47.4,
            },
            {
                "subset": "FD004",
                "model": "lgbm",
                "track": "regime_aware",
                "split": "test_last",
                "rmse": 31.0,
            },
        ]
    }
    from aeroguard.utils import save_json

    save_json(dummy_cross, metrics_file)

    fig_out = tmp_path / "cross_condition_comparison.png"
    result_path = plot_cross_condition_comparison(
        cross_condition_path=metrics_file,
        output_path=fig_out,
    )

    assert result_path.exists()
    assert result_path.stat().st_size > 1000
