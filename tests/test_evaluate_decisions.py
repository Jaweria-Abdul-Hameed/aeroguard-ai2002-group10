from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.metrics import f1_score

from aeroguard.calibration import apply_lower_quantile_shifts
from aeroguard.config import (
    ACTIONS,
    FEATURES_14,
    FIG_DPI,
    MEDIAN_INDEX,
    QUANTILES,
    R_DEFAULT,
    R_MAX,
    R_MIN,
    RUL_CAP,
    SEED,
    WINDOW,
)
from aeroguard.datasets import PreparedData
from aeroguard.decision import action_from_rul, decision_rul, true_action
from aeroguard.evaluate_decisions import (
    DEFAULT_EVAL_COST_RATIOS,
    build_cost_ratio_grid,
    compute_decision_metrics,
    main,
    parse_args,
    plot_decision_confusion,
    plot_decision_vs_r,
    run_evaluate_decisions,
)
from aeroguard.models.cnn import PointCNN, QuantileCNN, predict_quantiles, save_cnn
from aeroguard.models.lgbm import fit_lgbm_point, save_booster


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
) -> dict[str, object]:
    n_features = len(FEATURES_14)
    meta_rows: list[tuple[int, int]] = []
    y_uncapped_list: list[float] = []
    windows_list: list[np.ndarray] = []
    for eid, total_cycles in engine_lengths.items():
        cycles = [total_cycles] if last_only else list(range(1, total_cycles + 1))
        for cyc in cycles:
            meta_rows.append((eid, cyc))
            rul_raw = float(total_cycles - cyc)
            y_uncapped_list.append(rul_raw)
            base = (min(rul_raw, float(RUL_CAP)) / float(RUL_CAP)) - 0.5
            win = rng.normal(loc=base, scale=0.35, size=(WINDOW, n_features)).astype(np.float32)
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
    train_split = _make_split(rng, {1: 50, 2: 65, 3: 80})
    val_split = _make_split(rng, {4: 50, 5: 60})
    calib_split = _make_split(rng, {6: 55, 7: 70})
    test_lengths = {11: 10, 12: 25, 13: 55, 14: 75}
    test_last = _make_split(rng, test_lengths, last_only=True)
    test_all = _make_split(rng, test_lengths, last_only=False)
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


def _write_synthetic_artifacts(prepared: PreparedData, model_dir: Path) -> tuple[QuantileCNN, dict]:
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

    s_lower = {"0.05": 3.0, "0.10": 2.5, "0.25": 1.5}
    cal_payload = {
        "subset": "FD001",
        "s_interval": 2.0,
        "s_lower": s_lower,
        "n_calib": len(prepared.splits["calib"]["y"]),
    }
    (model_dir / "calibration.json").write_text(json.dumps(cal_payload), encoding="utf-8")

    lgbm_model = fit_lgbm_point(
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
        early_stopping_rounds=5,
    )
    save_booster(lgbm_model, model_dir / "lgbm_point.txt")
    return cnn, s_lower


def test_compute_decision_metrics_hand_computed() -> None:
    y_true = np.array([10.0, 15.0, 5.0, 30.0, 50.0, 80.0])
    y_pred = np.array([5.0, 25.0, 45.0, 30.0, 12.0, 60.0])

    res = compute_decision_metrics(y_true, y_pred)
    expected_cm = [
        [1, 1, 1],  # true PULL NOW: 1 PULL, 1 PLAN, 1 SAFE (critical miss)
        [0, 1, 0],  # true PLAN SOON: 1 PLAN
        [1, 0, 1],  # true SAFE TO FLY: 1 PULL, 1 SAFE
    ]
    assert res["n"] == 6
    assert res["confusion_matrix"] == expected_cm
    assert res["accuracy"] == pytest.approx(3.0 / 6.0)

    expected_f1 = float(
        f1_score(
            true_action(y_true),
            action_from_rul(y_pred),
            labels=list(ACTIONS),
            average="macro",
            zero_division=0.0,
        )
    )
    assert res["macro_f1"] == pytest.approx(expected_f1)
    assert res["pull_now_recall"] == pytest.approx(1.0 / 3.0)
    assert res["critical_miss_rate"] == pytest.approx(1.0 / 3.0)
    # Strictly late (pred > y_true): sample 1 (25>15) and sample 2 (45>5); 30==30 is not late.
    assert res["late_rate"] == pytest.approx(2.0 / 6.0)
    assert res["pull_now_share"] == pytest.approx(2.0 / 6.0)
    assert res["mean_decision_rul"] == pytest.approx(np.mean(y_pred))
    assert res["n_true_pull_now"] == 3
    assert res["n_pred_pull_now"] == 2

    # When no true PULL NOW rows exist, recall and critical-miss safely default to 0.0.
    no_pull = compute_decision_metrics([50.0, 60.0], [10.0, 70.0])
    assert no_pull["n_true_pull_now"] == 0
    assert no_pull["pull_now_recall"] == 0.0
    assert no_pull["critical_miss_rate"] == 0.0


def test_build_cost_ratio_grid_and_input_validation() -> None:
    grid = build_cost_ratio_grid()
    assert len(grid) == 39
    assert grid[0] == float(R_MIN)
    assert grid[-1] == float(R_MAX)
    assert float(R_DEFAULT) in grid
    assert all(b - a == pytest.approx(0.5) for a, b in zip(grid, grid[1:], strict=False))

    with pytest.raises(ValueError, match="r_min"):
        build_cost_ratio_grid(r_min=0.5)
    with pytest.raises(ValueError, match="r_max"):
        build_cost_ratio_grid(r_min=5.0, r_max=2.0)
    with pytest.raises(ValueError, match="step"):
        build_cost_ratio_grid(step=0.0)

    with pytest.raises(ValueError, match="1D"):
        compute_decision_metrics(np.ones((2, 2)), np.ones(4))
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_decision_metrics([10.0, 20.0], [10.0])
    with pytest.raises(ValueError, match="finite"):
        compute_decision_metrics([10.0, np.nan], [10.0, 20.0])


def test_run_evaluate_decisions_end_to_end_and_monotonic_late_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = _make_fake_prepared()
    model_dir = tmp_path / "models" / "fd001"
    cnn, s_lower = _write_synthetic_artifacts(prepared, model_dir)
    monkeypatch.setattr(
        "aeroguard.evaluate_decisions.build_standard_dataset", lambda **_: prepared
    )

    metrics_dir = tmp_path / "reports" / "metrics"
    figures_dir = tmp_path / "reports" / "figures"
    result = run_evaluate_decisions(
        subset="FD001",
        model_dir=model_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    metrics_path = metrics_dir / "decision_fd001.json"
    cm_fig = figures_dir / "decision_confusion_fd001.png"
    vs_r_fig = figures_dir / "decision_vs_R_fd001.png"

    assert metrics_path.is_file()
    _assert_valid_png(cm_fig)
    _assert_valid_png(vs_r_fig)
    assert len(plt.get_fignums()) == 0

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {
        "subset",
        "actions",
        "eval_cost_ratios",
        "sweep_step",
        "records",
        "sweep",
        "created",
    }
    assert payload["actions"] == list(ACTIONS)
    assert len(payload["records"]) == 8  # 2 splits x (3 CNN ratios + 1 LGBM point)

    # Check CNN R=5 record against direct decision_rul + compute_decision_metrics.
    holdout_y = prepared.holdout()["y"]
    holdout_q = predict_quantiles(cnn, prepared.holdout()["X"])
    holdout_curve = apply_lower_quantile_shifts(holdout_q, s_lower, quantiles=QUANTILES)
    expected_r5 = compute_decision_metrics(holdout_y, decision_rul(holdout_curve, float(R_DEFAULT)))
    actual_r5 = next(
        rec
        for rec in payload["records"]
        if rec["split"] == "holdout"
        and rec["model"] == "cnn_quantile"
        and rec["R"] == float(R_DEFAULT)
    )
    assert actual_r5["confusion_matrix"] == expected_r5["confusion_matrix"]
    assert actual_r5["late_rate"] == pytest.approx(round(expected_r5["late_rate"], 4))
    assert actual_r5["accuracy"] == pytest.approx(round(expected_r5["accuracy"], 4))

    # Check LightGBM point record exists on both splits with R=None.
    lgbm_recs = [rec for rec in payload["records"] if rec["model"] == "lgbm"]
    assert {rec["split"] for rec in lgbm_recs} == {"test_last", "holdout"}
    assert all(rec["R"] is None and rec["tau"] is None for rec in lgbm_recs)

    # Check sweep length and monotonicity invariants on both splits.
    for split_name in ("test_last", "holdout"):
        rows = payload["sweep"][split_name]
        assert len(rows) == 39
        late_rates = [row["late_rate"] for row in rows]
        crit_rates = [row["critical_miss_rate"] for row in rows]
        pull_shares = [row["pull_now_share"] for row in rows]
        mean_ruls = [row["mean_decision_rul"] for row in rows]
        assert all(b <= a for a, b in zip(late_rates, late_rates[1:], strict=False))
        assert all(b <= a for a, b in zip(crit_rates, crit_rates[1:], strict=False))
        assert all(b >= a for a, b in zip(pull_shares, pull_shares[1:], strict=False))
        assert all(b <= a for a, b in zip(mean_ruls, mean_ruls[1:], strict=False))

    assert len(result["records"]) == 8


def test_evaluate_decisions_validation_cli_and_monotonic_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = parse_args([])
    assert args.subset == "FD001"

    prepared = _make_fake_prepared()
    monkeypatch.setattr(
        "aeroguard.evaluate_decisions.build_standard_dataset", lambda **_: prepared
    )

    bad_cnn_dir = tmp_path / "bad_cnn"
    save_cnn(PointCNN(n_features=len(FEATURES_14)), bad_cnn_dir / "cnn.pt", {"kind": "mse"})
    with pytest.raises(ValueError, match="QuantileCNN"):
        run_evaluate_decisions(
            subset="FD001",
            model_dir=bad_cnn_dir,
            metrics_dir=tmp_path / "m1",
            figures_dir=tmp_path / "f1",
        )

    missing_cal_dir = tmp_path / "missing_cal"
    cnn = QuantileCNN(n_features=len(FEATURES_14), n_quantiles=len(QUANTILES))
    save_cnn(
        cnn,
        missing_cal_dir / "cnn.pt",
        {"kind": "quantile", "n_features": len(FEATURES_14), "quantiles": list(QUANTILES)},
    )
    with pytest.raises(FileNotFoundError, match="calibration.json"):
        run_evaluate_decisions(
            subset="FD001",
            model_dir=missing_cal_dir,
            metrics_dir=tmp_path / "m2",
            figures_dir=tmp_path / "f2",
        )

    # Verify the late_rate non-increasing assertion catches an inverted lower curve bug.
    broken_dir = tmp_path / "broken_curve"
    _write_synthetic_artifacts(prepared, broken_dir)

    def _broken_lower_curve(q_preds: np.ndarray, *_args, **_kwargs) -> dict[float, np.ndarray]:
        n = q_preds.shape[0]
        # Deliberately inverted curve: q05 > q50 so decision_rul increases with R.
        return {
            0.05: np.full(n, 100.0),
            0.10: np.full(n, 80.0),
            0.25: np.full(n, 40.0),
            float(QUANTILES[MEDIAN_INDEX]): np.full(n, 5.0),
        }

    monkeypatch.setattr(
        "aeroguard.evaluate_decisions.apply_lower_quantile_shifts",
        _broken_lower_curve,
    )
    with pytest.raises(AssertionError, match="late_rate increased"):
        run_evaluate_decisions(
            subset="FD001",
            model_dir=broken_dir,
            metrics_dir=tmp_path / "m3",
            figures_dir=tmp_path / "f3",
        )

    # Plot validation guards.
    with pytest.raises(ValueError, match="Missing CNN decision record"):
        plot_decision_confusion([], tmp_path / "bad_cm.png", cost_ratios=DEFAULT_EVAL_COST_RATIOS)
    with pytest.raises(ValueError, match="sweep must contain"):
        plot_decision_vs_r({}, tmp_path / "bad_vs_r.png")

    stub_result = {
        "subset": "FD001",
        "elapsed_seconds": 0.42,
        "records": [
            {
                "split": "test_last",
                "model": "cnn_quantile",
                "R": 5.0,
                "tau": 0.1667,
                "n": 100,
                "accuracy": 0.86,
                "macro_f1": 0.7292,
                "pull_now_recall": 1.0,
                "critical_miss_rate": 0.0,
                "late_rate": 0.17,
                "mean_decision_rul": 56.8315,
            }
        ],
        "metrics_path": str(tmp_path / "decision_fd001.json"),
        "figure_paths": [str(tmp_path / "cm.png"), str(tmp_path / "vs_r.png")],
    }
    monkeypatch.setattr(
        "aeroguard.evaluate_decisions.run_evaluate_decisions",
        lambda **_: stub_result,
    )
    assert main(["--subset", "FD001"]) == 0
    out = capsys.readouterr().out
    assert "cnn_quantile" in out
    assert "100.0 %" in out
