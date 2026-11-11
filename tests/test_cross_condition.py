"""Unit and behavioral tests for cross-condition zero-shot transfer evaluation.

Tests the functionality of ``aeroguard/cross_condition.py`` including record merging,
transfer evaluation on C-MAPSS subsets, figure generation (with infinite NASA score handling),
and factual results notes updating.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from aeroguard.config import FEATURES_14
from aeroguard.cross_condition import (
    MODEL_CNN,
    MODEL_LGBM,
    ZERO_SHOT_TRACK,
    evaluate_zero_shot_subsets,
    load_merge_cross_condition_records,
    plot_cross_condition_zero_shot,
    plot_domain_shift_sensor11,
    update_results_notes,
)
from aeroguard.datasets import PreparedData
from aeroguard.utils import save_json


def test_load_merge_cross_condition_records_no_file(tmp_path: Path) -> None:
    """Verify merging when no prior metrics JSON exists."""
    p = tmp_path / "cross_condition.json"
    new_records = [
        {"model": MODEL_LGBM, "subset": "FD001", "rmse": 13.3},
        {"model": MODEL_CNN, "subset": "FD001", "rmse": 17.3},
    ]
    merged = load_merge_cross_condition_records(p, new_records, track=ZERO_SHOT_TRACK)
    assert len(merged) == 2
    assert all(r["track"] == ZERO_SHOT_TRACK for r in merged)
    assert merged[0]["rmse"] == 13.3


def test_load_merge_cross_condition_records_preserves_other_tracks(tmp_path: Path) -> None:
    """Verify merging preserves other tracks (e.g. regime_aware) while replacing zero_shot."""
    p = tmp_path / "cross_condition.json"
    prior_payload = {
        "records": [
            {"model": MODEL_CNN, "subset": "FD002", "track": "regime_aware", "rmse": 22.5},
            {"model": MODEL_CNN, "subset": "FD001", "track": "zero_shot", "rmse": 99.9},  # old
        ]
    }
    save_json(prior_payload, p)

    new_records = [
        {"model": MODEL_CNN, "subset": "FD001", "rmse": 17.3194},
    ]
    merged = load_merge_cross_condition_records(p, new_records, track=ZERO_SHOT_TRACK)
    assert len(merged) == 2
    regime_rec = next(r for r in merged if r["track"] == "regime_aware")
    assert regime_rec["rmse"] == 22.5
    zero_shot_rec = next(r for r in merged if r["track"] == ZERO_SHOT_TRACK)
    assert zero_shot_rec["rmse"] == 17.3194


def test_plot_cross_condition_zero_shot(tmp_path: Path) -> None:
    """Verify plot_cross_condition_zero_shot creates a valid figure."""
    records = [
        {
            "model": MODEL_LGBM,
            "subset": "FD001",
            "rmse": 13.3,
            "nasa_score_mean": 2.78,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD001",
            "rmse": 17.3,
            "nasa_score_mean": 4.93,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_LGBM,
            "subset": "FD002",
            "rmse": 48.6,
            "nasa_score_mean": 1680.9,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD002",
            "rmse": 7563.1,
            "nasa_score_mean": float("inf"),
            "track": ZERO_SHOT_TRACK,
        },
    ]
    out_path = tmp_path / "test_grouped_bars.png"
    result = plot_cross_condition_zero_shot(records, out_path)
    assert result.exists()
    assert result.stat().st_size > 5000
    plt.close("all")


def test_plot_domain_shift_sensor11(tmp_path: Path) -> None:
    """Verify plot_domain_shift_sensor11 generates a valid histogram figure."""
    n_engines = 10
    n_windows = 30
    n_feats = len(FEATURES_14)
    rng = np.random.default_rng(42)

    x1 = rng.normal(loc=0.0, scale=1.0, size=(n_engines, n_windows, n_feats)).astype(np.float32)
    x2 = rng.normal(loc=-17.0, scale=12.0, size=(n_engines, n_windows, n_feats)).astype(np.float32)

    ds1 = PreparedData(
        subset="FD001",
        fit_on="FD001",
        features=list(FEATURES_14),
        scaler=None,
        splits={
            "test": {
                "X": x1,
                "y": np.zeros(n_engines),
                "y_uncapped": np.zeros(n_engines),
                "meta": None,
            }
        },
    )
    ds2 = PreparedData(
        subset="FD002",
        fit_on="FD001",
        features=list(FEATURES_14),
        scaler=None,
        splits={
            "test": {
                "X": x2,
                "y": np.zeros(n_engines),
                "y_uncapped": np.zeros(n_engines),
                "meta": None,
            }
        },
    )

    out_path = tmp_path / "test_domain_shift.png"
    result = plot_domain_shift_sensor11(ds1, ds2, out_path)
    assert result.exists()
    assert result.stat().st_size > 5000
    plt.close("all")


def test_evaluate_zero_shot_subsets_fd001_only() -> None:
    """Verify zero-shot evaluation on FD001 produces valid records and metrics."""
    records, datasets = evaluate_zero_shot_subsets(subsets=["FD001"], fit_on="FD001")
    assert len(records) == 2
    assert "FD001" in datasets

    cnn_rec = next(r for r in records if r["model"] == MODEL_CNN)
    lgbm_rec = next(r for r in records if r["model"] == MODEL_LGBM)

    assert cnn_rec["split"] == "test_last"
    assert cnn_rec["track"] == ZERO_SHOT_TRACK
    assert cnn_rec["n"] == 100
    assert 15.0 < cnn_rec["rmse"] < 20.0
    assert 0.70 < cnn_rec["coverage"] <= 1.0

    assert lgbm_rec["split"] == "test_last"
    assert lgbm_rec["track"] == ZERO_SHOT_TRACK
    assert lgbm_rec["n"] == 100
    assert 10.0 < lgbm_rec["rmse"] < 16.0


def test_update_results_notes(tmp_path: Path) -> None:
    """Verify update_results_notes formats numbers and section correctly."""
    records = [
        {
            "model": MODEL_LGBM,
            "subset": "FD001",
            "rmse": 13.3045,
            "nasa_score_mean": 2.7779,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD001",
            "rmse": 17.3194,
            "nasa_score_mean": 4.9308,
            "coverage": 0.86,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_LGBM,
            "subset": "FD002",
            "rmse": 48.5692,
            "nasa_score_mean": 1680.876,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD002",
            "rmse": 7563.0602,
            "coverage": 0.0,
            "nasa_score_mean": float("inf"),
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_LGBM,
            "subset": "FD003",
            "rmse": 23.5077,
            "nasa_score_mean": 19.4039,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD003",
            "rmse": 40.1149,
            "nasa_score_mean": 1602.1506,
            "coverage": 0.64,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_LGBM,
            "subset": "FD004",
            "rmse": 47.4097,
            "nasa_score_mean": 1286.8982,
            "track": ZERO_SHOT_TRACK,
        },
        {
            "model": MODEL_CNN,
            "subset": "FD004",
            "rmse": 7548.3704,
            "coverage": 0.0,
            "nasa_score_mean": float("inf"),
            "track": ZERO_SHOT_TRACK,
        },
    ]

    n_engines = 5
    n_windows = 30
    n_feats = len(FEATURES_14)
    x1 = np.zeros((n_engines, n_windows, n_feats), dtype=np.float32)
    x2 = -17.0 * np.ones((n_engines, n_windows, n_feats), dtype=np.float32)

    ds1 = PreparedData("FD001", "FD001", list(FEATURES_14), None, {"test": {"X": x1}})
    ds2 = PreparedData("FD002", "FD001", list(FEATURES_14), None, {"test": {"X": x2}})

    notes_file = tmp_path / "RESULTS_NOTES.md"
    notes_file.write_text("# Initial Notes\n\nSome text.\n", encoding="utf-8")

    out_path = update_results_notes(records, ds1, ds2, notes_path=notes_file)
    content = out_path.read_text(encoding="utf-8")

    assert "## Cross-Condition Transfer (X1 Zero-Shot)" in content
    assert "13.3045" in content
    assert "7563.0602" in content
    assert "1680.8760" in content
    assert "-17.0000" in content
