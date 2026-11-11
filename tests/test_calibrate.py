from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from aeroguard.calibrate import (
    main,
    parse_args,
    plot_calibration_coverage,
    plot_quantile_reliability,
    run_calibrate,
)
from aeroguard.calibration import (
    apply_cqr_interval,
    apply_lower_quantile_shifts,
    fit_cqr_interval,
    fit_lower_quantile_shifts,
)
from aeroguard.config import (
    CQR_ALPHA,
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
from aeroguard.datasets import PreparedData
from aeroguard.metrics import coverage as compute_coverage
from aeroguard.metrics import mean_width as compute_mean_width
from aeroguard.models.cnn import PointCNN, QuantileCNN, predict_quantiles, save_cnn
from aeroguard.models.lgbm import (
    DEFAULT_LGBM_QUANTILES,
    fit_lgbm_quantiles,
    load_booster,
    predict_lgbm_quantiles,
    save_booster,
)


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
    windows_list: list[np.ndarray] = []
    for eid, total_cycles in engine_lengths.items():
        cycles = [total_cycles] if last_only else list(range(1, total_cycles + 1))
        for cyc in cycles:
            meta_rows.append((eid, cyc))
            rul_raw = float(total_cycles - cyc) + uncapped_offset
            y_uncapped_list.append(rul_raw)
            # Encode mild RUL signal into synthetic windows so LightGBM/CNN vary smoothly.
            base = (min(rul_raw, float(RUL_CAP)) / float(RUL_CAP)) - 0.5
            win = rng.normal(loc=base, scale=0.4, size=(WINDOW, n_features)).astype(np.float32)
            windows_list.append(win)

    x = np.stack(windows_list, axis=0)
    y_uncapped = np.asarray(y_uncapped_list, dtype=np.float32)
    y_capped = np.minimum(y_uncapped, float(RUL_CAP)).astype(np.float32)
    meta = pd.DataFrame(meta_rows, columns=["engine_id", "cycle"])
    return {
        "X": x,
        "y": y_capped,
        "y_uncapped": y_uncapped,
        "meta": meta,
    }


def _make_fake_prepared(seed: int = SEED) -> PreparedData:
    rng = np.random.default_rng(seed)
    train_split = _make_split(rng, {1: 45, 2: 55, 3: 65})
    val_split = _make_split(rng, {4: 40, 5: 50})
    calib_split = _make_split(rng, {6: 45, 7: 55})
    test_lengths = {11: 35, 12: 50, 13: 65, 14: 80}
    test_last = _make_split(rng, test_lengths, last_only=True, uncapped_offset=20.0)
    test_all = _make_split(rng, test_lengths, last_only=False, uncapped_offset=20.0)
    return PreparedData(
        subset="FD001",
        fit_on="FD001",
        features=list(FEATURES_14),
        scaler=None,
        splits={
            "train": train_split,
            "val": val_split,
            "calib": calib_split,
            "test": test_last,
            "test_all": test_all,
        },
    )


def _write_synthetic_models(prepared: PreparedData, model_dir: Path) -> QuantileCNN:
    torch.manual_seed(SEED)
    cnn = QuantileCNN(n_features=len(FEATURES_14), n_quantiles=len(QUANTILES))
    cnn.eval()
    save_cnn(
        cnn,
        model_dir / "cnn.pt",
        {
            "kind": "quantile",
            "seed": SEED,
            "best_epoch": 1,
            "val_loss": 0.1,
            "n_features": len(FEATURES_14),
            "window": WINDOW,
            "quantiles": list(QUANTILES),
            "rul_cap": RUL_CAP,
        },
    )

    q_models = fit_lgbm_quantiles(
        prepared.tabular("train"),
        prepared.splits["train"]["y"],
        prepared.tabular("val"),
        prepared.splits["val"]["y"],
        params={
            "n_estimators": 20,
            "num_leaves": 7,
            "min_child_samples": 5,
            "subsample": 1.0,
            "subsample_freq": 0,
            "colsample_bytree": 1.0,
        },
        alphas=DEFAULT_LGBM_QUANTILES,
        early_stopping_rounds=5,
    )
    for alpha, model in q_models.items():
        tag = f"q{round(float(alpha) * 100):02d}"
        save_booster(model, model_dir / f"lgbm_{tag}.txt")
    return cnn


def test_run_calibrate_persists_artifacts_metrics_reliability_and_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _make_fake_prepared()
    model_dir = tmp_path / "models" / "fd001"
    cnn = _write_synthetic_models(prepared, model_dir)
    lgbm_boosters = {
        float(a): load_booster(model_dir / f"lgbm_q{round(float(a) * 100):02d}.txt")
        for a in DEFAULT_LGBM_QUANTILES
    }

    monkeypatch.setattr("aeroguard.calibrate.build_standard_dataset", lambda **_: prepared)

    metrics_dir = tmp_path / "reports" / "metrics"
    figures_dir = tmp_path / "reports" / "figures"
    result = run_calibrate(
        subset="FD001",
        model_dir=model_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    cnn_cal_path = model_dir / "calibration.json"
    lgbm_cal_path = model_dir / "lgbm_calibration.json"
    metrics_path = metrics_dir / "calibration_fd001.json"
    cov_fig_path = figures_dir / "calibration_coverage_fd001.png"
    rel_fig_path = figures_dir / "quantile_reliability_fd001.png"

    assert cnn_cal_path.is_file()
    assert lgbm_cal_path.is_file()
    assert metrics_path.is_file()
    _assert_valid_png(cov_fig_path)
    _assert_valid_png(rel_fig_path)
    assert len(plt.get_fignums()) == 0

    cnn_cal = json.loads(cnn_cal_path.read_text(encoding="utf-8"))
    lgbm_cal = json.loads(lgbm_cal_path.read_text(encoding="utf-8"))
    cal_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Verify calibration artifacts match direct calib-only CQR calls.
    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)
    y_calib = prepared.splits["calib"]["y"]
    cnn_q_calib = predict_quantiles(cnn, prepared.splits["calib"]["X"])
    expected_cnn_s = fit_cqr_interval(
        y_calib, cnn_q_calib[:, lo_idx], cnn_q_calib[:, hi_idx], alpha=CQR_ALPHA
    )
    expected_s_lower = fit_lower_quantile_shifts(y_calib, cnn_q_calib, quantiles=QUANTILES)

    assert cnn_cal["n_calib"] == len(y_calib)
    assert cnn_cal["s_interval"] == pytest.approx(expected_cnn_s)
    assert list(cnn_cal["s_lower"].keys()) == ["0.05", "0.10", "0.25"]
    for tau, shift in expected_s_lower.items():
        assert cnn_cal["s_lower"][f"{tau:.2f}"] == pytest.approx(shift)

    lgbm_q_calib = predict_lgbm_quantiles(lgbm_boosters, prepared.tabular("calib"))
    expected_lgbm_s = fit_cqr_interval(
        y_calib, lgbm_q_calib[:, 0], lgbm_q_calib[:, 2], alpha=CQR_ALPHA
    )
    assert lgbm_cal["n_calib"] == len(y_calib)
    assert lgbm_cal["s_interval"] == pytest.approx(expected_lgbm_s)

    # Verify zero test-set leakage: perturbing test targets leaves fitted shifts identical.
    prepared_perturbed = _make_fake_prepared()
    prepared_perturbed.splits["test"]["y"] = prepared_perturbed.splits["test"]["y"] + 500.0
    prepared_perturbed.splits["test_all"]["y"] = prepared_perturbed.splits["test_all"]["y"] + 500.0
    monkeypatch.setattr(
        "aeroguard.calibrate.build_standard_dataset", lambda **_: prepared_perturbed
    )
    pert_model_dir = tmp_path / "models_pert" / "fd001"
    for fname in ("cnn.pt", "lgbm_q10.txt", "lgbm_q50.txt", "lgbm_q90.txt"):
        pert_model_dir.parent.mkdir(parents=True, exist_ok=True)
        pert_model_dir.mkdir(parents=True, exist_ok=True)
        (pert_model_dir / fname).write_bytes((model_dir / fname).read_bytes())
    run_calibrate(
        subset="FD001",
        model_dir=pert_model_dir,
        metrics_dir=tmp_path / "m_pert",
        figures_dir=tmp_path / "f_pert",
    )
    cnn_cal_pert = json.loads((pert_model_dir / "calibration.json").read_text(encoding="utf-8"))
    lgbm_cal_pert = json.loads(
        (pert_model_dir / "lgbm_calibration.json").read_text(encoding="utf-8")
    )
    assert cnn_cal_pert["s_interval"] == pytest.approx(cnn_cal["s_interval"])
    assert cnn_cal_pert["s_lower"] == pytest.approx(cnn_cal["s_lower"])
    assert lgbm_cal_pert["s_interval"] == pytest.approx(lgbm_cal["s_interval"])

    # Verify records structure and values on val, test_last, test_all.
    records = cal_metrics["records"]
    assert len(records) == 12
    assert {(r["model"], r["split"], r["variant"]) for r in records} == {
        (m, sp, var)
        for m in ("cnn_quantile", "lgbm_quantile")
        for sp in ("val", "test_last", "test_all")
        for var in ("raw", "calibrated")
    }

    split_map = {"val": "val", "test_last": "test", "test_all": "test_all"}
    for rec in records:
        sp = prepared.splits[split_map[rec["split"]]]
        y_true = sp["y"]
        if rec["model"] == "cnn_quantile":
            q = predict_quantiles(cnn, sp["X"])
            lo_raw, med, hi_raw = q[:, lo_idx], q[:, MEDIAN_INDEX], q[:, hi_idx]
            s_val = expected_cnn_s
        else:
            q = predict_lgbm_quantiles(lgbm_boosters, prepared.tabular(split_map[rec["split"]]))
            lo_raw, med, hi_raw = q[:, 0], q[:, 1], q[:, 2]
            s_val = expected_lgbm_s

        if rec["variant"] == "raw":
            lo_exp, hi_exp = lo_raw, hi_raw
        else:
            lo_exp, hi_exp = apply_cqr_interval(lo_raw, med, hi_raw, s_val)
        assert rec["coverage"] == pytest.approx(round(compute_coverage(y_true, lo_exp, hi_exp), 4))
        assert rec["mean_width"] == pytest.approx(round(compute_mean_width(lo_exp, hi_exp), 4))

    # Verify CNN lower-quantile reliability table.
    reliability = cal_metrics["reliability"]
    expected_taus = [float(q) for q in QUANTILES[: MEDIAN_INDEX + 1]]
    assert len(reliability) == 2 * len(expected_taus)
    for row in reliability:
        sp = prepared.splits[split_map[row["split"]]]
        q = predict_quantiles(cnn, sp["X"])
        curve = apply_lower_quantile_shifts(q, cnn_cal["s_lower"], quantiles=QUANTILES)
        emp_exp = float(np.mean(sp["y"] < curve[row["tau"]]))
        assert row["empirical"] == pytest.approx(round(emp_exp, 4), abs=1e-4)

    assert len(result["records"]) == 12
    assert len(result["reliability"]) == 8


def test_calibrate_validation_errors_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = parse_args([])
    assert args.subset == "FD001"

    prepared = _make_fake_prepared()
    monkeypatch.setattr("aeroguard.calibrate.build_standard_dataset", lambda **_: prepared)

    bad_dir = tmp_path / "bad_models"
    save_cnn(PointCNN(n_features=len(FEATURES_14)), bad_dir / "cnn.pt", {"kind": "mse"})
    with pytest.raises(ValueError, match="QuantileCNN"):
        run_calibrate(
            subset="FD001",
            model_dir=bad_dir,
            metrics_dir=tmp_path / "m1",
            figures_dir=tmp_path / "f1",
        )

    wrong_feat_dir = tmp_path / "wrong_feat"
    save_cnn(
        QuantileCNN(n_features=4),
        wrong_feat_dir / "cnn.pt",
        {"kind": "quantile", "n_features": 4},
    )
    with pytest.raises(ValueError, match="n_features"):
        run_calibrate(
            subset="FD001",
            model_dir=wrong_feat_dir,
            metrics_dir=tmp_path / "m2",
            figures_dir=tmp_path / "f2",
        )

    missing_lgb_dir = tmp_path / "missing_lgb"
    save_cnn(
        QuantileCNN(n_features=len(FEATURES_14)),
        missing_lgb_dir / "cnn.pt",
        {"kind": "quantile", "n_features": len(FEATURES_14), "quantiles": list(QUANTILES)},
    )
    with pytest.raises(FileNotFoundError):
        run_calibrate(
            subset="FD001",
            model_dir=missing_lgb_dir,
            metrics_dir=tmp_path / "m3",
            figures_dir=tmp_path / "f3",
        )

    with pytest.raises(ValueError, match="Missing coverage record"):
        plot_calibration_coverage([], tmp_path / "missing_cov.png")
    with pytest.raises(ValueError, match="must not be empty"):
        plot_quantile_reliability([], tmp_path / "empty_rel.png")
    with pytest.raises(ValueError, match="missing split"):
        plot_quantile_reliability(
            [{"split": "test_last", "tau": 0.10, "empirical": 0.09}],
            tmp_path / "missing_split.png",
        )

    stub_result = {
        "subset": "FD001",
        "elapsed_seconds": 0.55,
        "cnn_calibration": {
            "s_interval": 1.8597,
            "s_lower": {"0.05": 2.015, "0.10": 3.1831, "0.25": 2.7491},
            "n_calib": 3064,
        },
        "lgbm_calibration": {"s_interval": 2.2063, "n_calib": 3064},
        "records": [
            {
                "model": "cnn_quantile",
                "split": "test_last",
                "variant": "calibrated",
                "n": 100,
                "rmse": 17.3194,
                "coverage": 0.86,
                "mean_width": 49.21,
            }
        ],
        "reliability": [
            {
                "split": "test_last",
                "tau": 0.1,
                "n": 100,
                "empirical_raw": 0.12,
                "empirical": 0.09,
                "shift": 3.1831,
            }
        ],
        "cnn_calibration_path": str(tmp_path / "calibration.json"),
        "lgbm_calibration_path": str(tmp_path / "lgbm_calibration.json"),
        "metrics_path": str(tmp_path / "calibration_fd001.json"),
        "figure_paths": [str(tmp_path / "cov.png"), str(tmp_path / "rel.png")],
    }
    monkeypatch.setattr("aeroguard.calibrate.run_calibrate", lambda **_: stub_result)
    assert main(["--subset", "FD001"]) == 0
    out = capsys.readouterr().out
    assert "cnn_quantile" in out
    assert "86.0 %" in out
    assert "9.0 %" in out
