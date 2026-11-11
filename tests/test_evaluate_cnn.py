from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from aeroguard.config import (
    FEATURES_14,
    FIG_DPI,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    QUANTILES,
    RUL_CAP,
    SEED,
    WINDOW,
)
from aeroguard.evaluate_cnn import (
    main,
    parse_args,
    plot_holdout_trajectories,
    run_evaluate_cnn,
)
from aeroguard.metrics import interval_metrics, pinball, point_metrics
from aeroguard.models.cnn import PointCNN, QuantileCNN, predict_quantiles, save_cnn


def _assert_valid_png(path: Path) -> None:
    assert path.is_file()
    data = path.read_bytes()
    assert len(data) > 1000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(path) as img:
        dpi_x, dpi_y = img.info.get("dpi", (0, 0))
        assert dpi_x == pytest.approx(FIG_DPI, abs=1.0)
        assert dpi_y == pytest.approx(FIG_DPI, abs=1.0)


def _make_split(
    rng: np.random.Generator,
    engine_lengths: dict[int, int],
    last_only: bool = False,
    uncapped_offset: float = 0.0,
) -> dict[str, object]:
    n_features = len(FEATURES_14)
    meta_rows: list[tuple[int, int]] = []
    y_uncapped_list: list[float] = []
    for eid, total_cycles in engine_lengths.items():
        cycles = [total_cycles] if last_only else list(range(1, total_cycles + 1))
        for cyc in cycles:
            meta_rows.append((eid, cyc))
            y_uncapped_list.append(float(total_cycles - cyc) + uncapped_offset)

    n_rows = len(meta_rows)
    x = rng.normal(size=(n_rows, WINDOW, n_features)).astype(np.float32)
    y_uncapped = np.asarray(y_uncapped_list, dtype=np.float32)
    y_capped = np.minimum(y_uncapped, float(RUL_CAP)).astype(np.float32)
    meta = pd.DataFrame(meta_rows, columns=["engine_id", "cycle"])
    return {
        "X": x,
        "y": y_capped,
        "y_uncapped": y_uncapped,
        "meta": meta,
    }


def _make_fake_prepared(seed: int = SEED) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    val_split = _make_split(rng, {7: 12, 12: 18})
    calib_split = _make_split(rng, {9: 15, 13: 24})
    test_lengths = {1: 40, 2: 55, 3: 70, 4: 85, 5: 100}
    test_last = _make_split(rng, test_lengths, last_only=True, uncapped_offset=40.0)
    test_all = _make_split(rng, test_lengths, last_only=False, uncapped_offset=40.0)
    return SimpleNamespace(
        subset="FD001",
        fit_on="FD001",
        features=list(FEATURES_14),
        splits={
            "val": val_split,
            "calib": calib_split,
            "test": test_last,
            "test_all": test_all,
        },
    )


def test_run_evaluate_cnn_persists_records_csv_and_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _make_fake_prepared()
    monkeypatch.setattr("aeroguard.evaluate_cnn.build_standard_dataset", lambda **_: prepared)

    torch.manual_seed(SEED)
    model = QuantileCNN(n_features=len(FEATURES_14), n_quantiles=len(QUANTILES))
    model.eval()
    ckpt_path = tmp_path / "models" / "fd001" / "cnn.pt"
    save_cnn(
        model,
        ckpt_path,
        {
            "kind": "quantile",
            "seed": 7,
            "best_epoch": 6,
            "val_loss": 0.0305,
            "n_features": len(FEATURES_14),
            "window": WINDOW,
            "quantiles": list(QUANTILES),
            "rul_cap": RUL_CAP,
        },
    )

    metrics_dir = tmp_path / "reports" / "metrics"
    figures_dir = tmp_path / "reports" / "figures"

    result = run_evaluate_cnn(
        subset="FD001",
        checkpoint_path=ckpt_path,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    assert result["subset"] == "FD001"
    assert result["model"] == "cnn_quantile"
    assert result["seed"] == 7
    assert result["best_epoch"] == 6
    assert result["selected_holdout_engines"] == [7, 9, 12, 13]

    json_path = metrics_dir / "cnn_fd001.json"
    csv_path = metrics_dir / "cnn_test_predictions_fd001.csv"
    pred_fig = figures_dir / "cnn_pred_vs_true_fd001.png"
    hist_fig = figures_dir / "cnn_error_hist_fd001.png"
    traj_fig = figures_dir / "cnn_engine_trajectories_fd001.png"

    assert json_path.is_file()
    assert csv_path.is_file()
    _assert_valid_png(pred_fig)
    _assert_valid_png(hist_fig)
    _assert_valid_png(traj_fig)
    assert len(plt.get_fignums()) == 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload["records"]
    assert [r["split"] for r in records] == ["val", "calib", "test_last", "test_all"]
    assert all(r["model"] == "cnn_quantile" for r in records)
    assert all(r["subset"] == "FD001" for r in records)

    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)
    split_key_map = {
        "val": ("val", False),
        "calib": ("calib", False),
        "test_last": ("test", True),
        "test_all": ("test_all", True),
    }
    for rec in records:
        prep_key, has_uncapped = split_key_map[rec["split"]]
        sp = prepared.splits[prep_key]
        q_expected = predict_quantiles(model, sp["X"])
        pt_expected = point_metrics(
            sp["y"],
            q_expected[:, MEDIAN_INDEX],
            y_uncapped=sp["y_uncapped"] if has_uncapped else None,
        )
        iv_expected = interval_metrics(sp["y"], q_expected[:, lo_idx], q_expected[:, hi_idx])
        pb_expected = pinball(sp["y"], q_expected, quantiles=QUANTILES)

        assert rec["n"] == pt_expected["n"]
        assert rec["rmse"] == pytest.approx(round(pt_expected["rmse"], 4), abs=1e-4)
        assert rec["mae"] == pytest.approx(round(pt_expected["mae"], 4), abs=1e-4)
        assert rec["coverage"] == pytest.approx(round(iv_expected["coverage"], 4), abs=1e-4)
        assert rec["mean_width"] == pytest.approx(round(iv_expected["mean_width"], 4), abs=1e-4)
        assert rec["pinball"] == pytest.approx(round(pb_expected, 4), abs=1e-4)
        if has_uncapped:
            assert rec["rmse_uncapped"] == pytest.approx(
                round(pt_expected["rmse_uncapped"], 4), abs=1e-4
            )
        else:
            assert "rmse_uncapped" not in rec

    df_csv = pd.read_csv(csv_path)
    expected_q_cols = [f"q{round(q * 100):02d}" for q in QUANTILES]
    assert list(df_csv.columns) == ["engine_id", "cycle", "y", "y_uncapped", *expected_q_cols]
    assert len(df_csv) == len(prepared.splits["test"]["y"])
    assert np.array_equal(
        df_csv["engine_id"].to_numpy(),
        prepared.splits["test"]["meta"]["engine_id"].to_numpy(),
    )
    assert np.array_equal(
        df_csv["cycle"].to_numpy(),
        prepared.splits["test"]["meta"]["cycle"].to_numpy(),
    )
    q_csv = df_csv[expected_q_cols].to_numpy()
    assert np.all(np.diff(q_csv, axis=1) >= -1e-6)
    q_direct = predict_quantiles(model, prepared.splits["test"]["X"])
    assert np.allclose(q_csv, q_direct, atol=1e-4, rtol=1e-5)


def test_evaluate_cnn_validation_errors_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = parse_args([])
    assert args.subset == "FD001"
    assert args.checkpoint is None

    prepared = _make_fake_prepared()
    monkeypatch.setattr("aeroguard.evaluate_cnn.build_standard_dataset", lambda **_: prepared)

    mse_ckpt = tmp_path / "cnn_mse.pt"
    save_cnn(PointCNN(n_features=len(FEATURES_14)), mse_ckpt, {"kind": "mse"})
    with pytest.raises(ValueError, match="QuantileCNN"):
        run_evaluate_cnn(
            subset="FD001",
            checkpoint_path=mse_ckpt,
            metrics_dir=tmp_path / "m1",
            figures_dir=tmp_path / "f1",
        )

    wrong_feat_ckpt = tmp_path / "cnn_wrong_feat.pt"
    save_cnn(QuantileCNN(n_features=4), wrong_feat_ckpt, {"kind": "quantile", "n_features": 4})
    with pytest.raises(ValueError, match="n_features"):
        run_evaluate_cnn(
            subset="FD001",
            checkpoint_path=wrong_feat_ckpt,
            metrics_dir=tmp_path / "m2",
            figures_dir=tmp_path / "f2",
        )

    with pytest.raises(ValueError, match="empty"):
        plot_holdout_trajectories(pd.DataFrame(), tmp_path / "empty.png")

    two_engine_df = pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3],
            "split": ["val", "val", "val", "calib", "calib", "calib"],
            "y": [10.0, 9.0, 8.0, 20.0, 19.0, 18.0],
            "q50": [11.0, 10.0, 9.0, 19.0, 18.0, 17.0],
            "q10": [8.0, 7.0, 6.0, 15.0, 14.0, 13.0],
            "q90": [14.0, 13.0, 12.0, 23.0, 22.0, 21.0],
        }
    )
    small_traj_path, selected_ids = plot_holdout_trajectories(
        two_engine_df,
        tmp_path / "two_engines.png",
    )
    assert selected_ids == [1, 2]
    _assert_valid_png(small_traj_path)

    stub_result = {
        "subset": "FD001",
        "seed": 7,
        "elapsed_seconds": 0.42,
        "selected_holdout_engines": [91, 35, 75, 67],
        "metrics_path": str(tmp_path / "cnn_fd001.json"),
        "predictions_csv_path": str(tmp_path / "cnn_test_predictions_fd001.csv"),
        "figure_paths": [str(tmp_path / "fig1.png")],
        "records": [
            {
                "model": "cnn_quantile",
                "split": "test_last",
                "n": 100,
                "rmse": 17.3194,
                "mae": 14.0618,
                "rmse_uncapped": 18.8593,
                "nasa_score_sum": 493.0772,
                "nasa_score_mean": 4.9308,
                "late_rate": 0.44,
                "coverage": 0.82,
                "mean_width": 45.9967,
                "pinball": 3.9648,
            }
        ],
    }
    monkeypatch.setattr("aeroguard.evaluate_cnn.run_evaluate_cnn", lambda **_: stub_result)
    assert main(["--subset", "FD001"]) == 0
    out = capsys.readouterr().out
    assert "cnn_quantile" in out
    assert "44.0 %" in out
    assert "82.0 %" in out
