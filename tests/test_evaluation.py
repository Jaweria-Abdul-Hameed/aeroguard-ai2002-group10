from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from PIL import Image

from aeroguard import evaluation, metrics, plotting
from aeroguard.config import ACTION_COLORS, FIG_DPI, PLAN_THRESHOLD, PULL_THRESHOLD, QUANTILES


def _assert_valid_png(path: Path) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 1000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(path) as img:
        dpi_x, dpi_y = img.info.get("dpi", (0, 0))
        assert dpi_x == pytest.approx(FIG_DPI, abs=1.0)
        assert dpi_y == pytest.approx(FIG_DPI, abs=1.0)


def test_make_record_point_only_schema_and_rounding() -> None:
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([8.0, 20.0, 33.0])

    rec = evaluation.make_record("ridge", "FD001", "val", y, yhat)

    expected_keys = {
        "model",
        "subset",
        "split",
        "n",
        "rmse",
        "mae",
        "nasa_score_sum",
        "nasa_score_mean",
        "late_rate",
    }
    assert set(rec.keys()) == expected_keys
    assert rec["model"] == "ridge"
    assert rec["subset"] == "FD001"
    assert rec["split"] == "val"
    assert isinstance(rec["n"], int) and rec["n"] == 3
    assert rec["rmse"] == round(math.sqrt(13.0 / 3.0), 4)
    assert rec["mae"] == round(5.0 / 3.0, 4)
    assert rec["late_rate"] == round(1.0 / 3.0, 4)
    expected_nasa_sum = (math.exp(2.0 / 13.0) - 1.0) + 0.0 + (math.exp(3.0 / 10.0) - 1.0)
    assert rec["nasa_score_sum"] == round(expected_nasa_sum, 4)
    assert rec["nasa_score_mean"] == round(expected_nasa_sum / 3.0, 4)
    for val in rec.values():
        if isinstance(val, float):
            assert round(val, 4) == val


def test_make_record_with_intervals_quantiles_uncapped_and_extras() -> None:
    y = np.array([15.0, 25.0, 40.0])
    y_uncapped = np.array([15.0, 25.0, 60.0])
    yhat = np.array([16.0, 24.0, 38.0])
    lo = np.array([10.0, 20.0, 39.0])  # sample 2 (y=40) inside? 39<=40<=45 -> yes; make one miss
    hi = np.array([20.0, 23.0, 45.0])  # sample 1 (y=25) > 23 -> miss -> coverage = 2/3
    q_matrix = np.tile(np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]), (3, 1))

    rec = evaluation.make_record(
        "cnn_quantile",
        "FD001",
        "test_last",
        y,
        yhat,
        lo=lo,
        hi=hi,
        Q=q_matrix,
        y_uncapped=y_uncapped,
        variant="calibrated",
        seed=42,
        extra_float=1.234567,
    )

    assert {
        "rmse_uncapped",
        "coverage",
        "mean_width",
        "pinball",
        "variant",
        "seed",
        "extra_float",
    }.issubset(rec.keys())
    assert rec["coverage"] == round(2.0 / 3.0, 4)
    assert rec["mean_width"] == round((10.0 + 3.0 + 6.0) / 3.0, 4)
    assert rec["rmse_uncapped"] == round(metrics.rmse(y_uncapped, yhat), 4)
    assert rec["pinball"] == round(metrics.pinball(y, q_matrix, QUANTILES), 4)
    assert rec["variant"] == "calibrated"
    assert isinstance(rec["seed"], int) and rec["seed"] == 42
    assert rec["extra_float"] == 1.2346

    with pytest.raises(ValueError, match="Both 'lo' and 'hi'"):
        evaluation.make_record("m", "FD001", "val", y, yhat, lo=lo)


def test_save_and_load_metrics_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluation, "METRICS_DIR", tmp_path / "metrics")
    rec = evaluation.make_record("mean_baseline", "FD001", "val", [10.0, 20.0], [15.0, 15.0])
    payload = {"records": [rec], "alpha": 10}

    out_path = evaluation.save_metrics("baselines_fd001", payload)

    assert out_path == tmp_path / "metrics" / "baselines_fd001.json"
    assert out_path.exists()
    assert "created" not in payload

    loaded = evaluation.load_metrics("baselines_fd001")
    loaded_with_ext = evaluation.load_metrics("baselines_fd001.json")
    assert loaded == loaded_with_ext
    assert loaded["alpha"] == 10
    assert loaded["records"] == [rec]
    parsed_dt = datetime.fromisoformat(loaded["created"])
    assert parsed_dt.tzinfo is not None

    with pytest.raises(ValueError):
        evaluation.save_metrics("", payload)


def test_records_to_markdown_and_save_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluation, "TABLES_DIR", tmp_path / "tables")
    records = [
        {"model": "ridge", "rmse": 18.4567, "late_rate": 0.3333, "coverage": None},
        {"model": "cnn_quantile", "rmse": 13.1, "late_rate": 0.0, "coverage": 0.8123},
    ]

    md = evaluation.records_to_markdown(
        records,
        columns=["model", "rmse", "late_rate", "coverage"],
        headers=["Model", "RMSE", "Late Rate", "Coverage"],
        pct_columns=("late_rate", "coverage"),
    )

    lines = md.splitlines()
    assert len(lines) == 2 + len(records)
    assert lines[0] == "| Model | RMSE | Late Rate | Coverage |"
    assert lines[1] == "|---|---|---|---|"
    assert lines[2] == "| ridge | 18.4567 | 33.3 % | - |"
    assert lines[3] == "| cnn_quantile | 13.1 | 0.0 % | 81.2 % |"

    empty_md = evaluation.records_to_markdown([], columns=["model", "rmse"])
    assert len(empty_md.splitlines()) == 2

    with pytest.raises(ValueError, match="headers length"):
        evaluation.records_to_markdown(records, columns=["model", "rmse"], headers=["OnlyOne"])

    table_path = evaluation.save_table("model_comparison_fd001", md)
    assert table_path == tmp_path / "tables" / "model_comparison_fd001.md"
    assert table_path.read_text(encoding="utf-8") == md + "\n"


def test_plotting_helpers_create_pngs_and_close_figures(tmp_path: Path) -> None:
    assert matplotlib.get_backend().lower() == "agg"

    y = np.array([10.0, 25.0, 50.0, 80.0, 110.0])
    yhat = np.array([12.0, 22.0, 54.0, 75.0, 105.0])
    lo = yhat - 8.0
    hi = yhat + 9.0

    pred_path = tmp_path / "pred_vs_true.png"
    ret_pred = plotting.plot_pred_vs_true(y, yhat, "Pred vs True (test)", pred_path)
    assert ret_pred == pred_path
    _assert_valid_png(pred_path)

    pred_ci_path = tmp_path / "pred_vs_true_ci.png"
    plotting.plot_pred_vs_true(y, yhat, "Pred vs True CI", pred_ci_path, lo=lo, hi=hi)
    _assert_valid_png(pred_ci_path)

    hist_path = tmp_path / "error_hist.png"
    ret_hist = plotting.plot_error_hist(yhat - y, "Error Distribution", hist_path)
    assert ret_hist == hist_path
    _assert_valid_png(hist_path)

    cycles = np.arange(1, 21, dtype=float)
    true_rul = np.linspace(80.0, 5.0, 20)
    q50 = true_rul + 2.0
    traj_lo = np.maximum(0.0, q50 - 10.0)
    traj_hi = q50 + 10.0
    decision = np.maximum(0.0, q50 - 6.0)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    returned_ax = plotting.plot_engine_trajectory(
        ax,
        cycles,
        true_rul,
        q50,
        lo=traj_lo,
        hi=traj_hi,
        decision=decision,
    )
    assert returned_ax is ax
    assert len(ax.collections) >= 1

    hline_colors = {
        round(float(np.asarray(line.get_ydata())[0]), 4): to_hex(line.get_color()).lower()
        for line in ax.get_lines()
        if np.asarray(line.get_ydata()).size == 2
        and np.allclose(line.get_ydata(), line.get_ydata()[0])
    }
    assert hline_colors[float(PULL_THRESHOLD)] == ACTION_COLORS["PULL NOW"].lower()
    assert hline_colors[float(PLAN_THRESHOLD)] == ACTION_COLORS["PLAN SOON"].lower()

    traj_path = tmp_path / "engine_trajectory.png"
    ret_traj = plotting.savefig(fig, traj_path)
    assert ret_traj == traj_path
    _assert_valid_png(traj_path)
    assert not plt.fignum_exists(fig.number)
    assert len(plt.get_fignums()) == 0
