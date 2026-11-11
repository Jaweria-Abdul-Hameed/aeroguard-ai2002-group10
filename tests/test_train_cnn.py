from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aeroguard import evaluation
from aeroguard.config import (
    CNN_SEEDS,
    FEATURES_14,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    QUANTILES,
    RUL_CAP,
    SEED,
    WINDOW,
)
from aeroguard.metrics import coverage as compute_coverage
from aeroguard.metrics import late_rate, mae, nasa_score_sum, rmse
from aeroguard.models.cnn import (
    PointCNN,
    QuantileCNN,
    load_cnn,
    pinball_loss,
    predict_point,
    predict_quantiles,
    train_cnn,
)
from aeroguard.train_cnn import main, parse_args, run_train_cnn


def _make_synthetic_windows(
    n_train: int = 48,
    n_val: int = 20,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_features = len(FEATURES_14)
    x_train = rng.normal(size=(n_train, WINDOW, n_features)).astype(np.float32)
    x_val = rng.normal(size=(n_val, WINDOW, n_features)).astype(np.float32)
    y_train = np.clip(
        60.0 + 25.0 * x_train[:, -1, 0] + 5.0 * rng.normal(size=n_train),
        0.0,
        float(RUL_CAP),
    ).astype(np.float32)
    y_val = np.clip(
        60.0 + 25.0 * x_val[:, -1, 0] + 5.0 * rng.normal(size=n_val),
        0.0,
        float(RUL_CAP),
    ).astype(np.float32)
    return x_train, y_train, x_val, y_val


def test_train_cnn_quantile_two_epochs_cpu_history_and_predict() -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()

    model, history = train_cnn(
        x_tr,
        y_tr,
        x_va,
        y_va,
        seed=SEED,
        kind="quantile",
        max_epochs=2,
        batch_size=16,
        device="cpu",
    )

    assert isinstance(model, QuantileCNN)
    assert not model.training
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert all(b.device.type == "cpu" for b in model.buffers())

    assert 1 <= len(history["train_loss"]) <= 2
    n_epochs = len(history["train_loss"])
    assert len(history["val_loss"]) == n_epochs
    assert len(history["lr"]) == n_epochs
    assert len(history["seconds"]) == n_epochs
    assert np.all(np.isfinite(history["train_loss"]))
    assert np.all(np.isfinite(history["val_loss"]))
    assert np.all(np.isfinite(history["lr"]))
    assert all(sec >= 0.0 for sec in history["seconds"])
    assert history["device"] == "cpu"
    assert history["best_val_loss"] == min(history["val_loss"])
    assert history["best_epoch"] == int(np.argmin(history["val_loss"])) + 1

    # Returned model weights must match the recorded best validation checkpoint.
    with torch.no_grad():
        scaled_pred = model(torch.from_numpy(x_va))
        scaled_y = torch.from_numpy(y_va / np.float32(RUL_CAP))
        recomputed_val_loss = pinball_loss(scaled_pred, scaled_y, QUANTILES).item()
    assert recomputed_val_loss == pytest.approx(history["best_val_loss"], rel=1e-5, abs=1e-5)

    preds = predict_quantiles(model, x_va, batch_size=8)
    assert preds.shape == (x_va.shape[0], len(QUANTILES))
    assert np.all(np.isfinite(preds))
    assert np.all(np.diff(preds, axis=1) >= 0.0)
    assert np.allclose(preds, scaled_pred.numpy() * float(RUL_CAP), atol=1e-4, rtol=1e-5)

    empty_preds = predict_quantiles(model, x_va[:0])
    assert empty_preds.shape == (0, len(QUANTILES))


def test_train_cnn_determinism_same_seed_cpu() -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()

    model_a, hist_a = train_cnn(
        x_tr,
        y_tr,
        x_va,
        y_va,
        seed=SEED,
        kind="quantile",
        max_epochs=2,
        batch_size=16,
        device="cpu",
    )
    model_b, hist_b = train_cnn(
        x_tr,
        y_tr,
        x_va,
        y_va,
        seed=SEED,
        kind="quantile",
        max_epochs=2,
        batch_size=16,
        device="cpu",
    )

    assert hist_a["train_loss"] == hist_b["train_loss"]
    assert hist_a["val_loss"] == hist_b["val_loss"]
    assert hist_a["best_epoch"] == hist_b["best_epoch"]
    assert hist_a["best_val_loss"] == hist_b["best_val_loss"]
    assert np.array_equal(predict_quantiles(model_a, x_va), predict_quantiles(model_b, x_va))


def test_train_cnn_mse_and_predict_point_cpu() -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()

    model, history = train_cnn(
        x_tr,
        y_tr,
        x_va,
        y_va,
        seed=SEED,
        kind="mse",
        max_epochs=2,
        batch_size=16,
        device="cpu",
    )

    assert isinstance(model, PointCNN)
    assert not model.training
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert 1 <= len(history["val_loss"]) <= 2
    assert np.all(np.isfinite(history["train_loss"]))
    assert np.all(np.isfinite(history["val_loss"]))

    point_preds = predict_point(model, x_va, batch_size=8)
    assert point_preds.shape == (x_va.shape[0],)
    assert np.all(np.isfinite(point_preds))

    empty_point = predict_point(model, x_va[:0])
    assert empty_point.shape == (0,)


def test_train_cnn_validation_errors() -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()
    with pytest.raises(ValueError, match="Unsupported CNN kind"):
        train_cnn(x_tr, y_tr, x_va, y_va, seed=SEED, kind="invalid", max_epochs=1, device="cpu")
    with pytest.raises(ValueError, match="max_epochs"):
        train_cnn(x_tr, y_tr, x_va, y_va, seed=SEED, max_epochs=0, device="cpu")
    with pytest.raises(ValueError, match="Feature count mismatch"):
        train_cnn(x_tr, y_tr, x_va[:, :, :-1], y_va, seed=SEED, max_epochs=1, device="cpu")


def test_train_cnn_cli_parse_args_and_no_save_runner(monkeypatch, caplog, capsys) -> None:
    default_args = parse_args([])
    assert default_args.subset == "FD001"
    assert default_args.kind == "quantile"
    assert default_args.seeds == list(CNN_SEEDS)
    assert default_args.max_epochs == 80
    assert default_args.no_save is False

    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()
    fake_prepared = SimpleNamespace(
        splits={
            "train": {"X": x_tr, "y": y_tr},
            "val": {"X": x_va, "y": y_va},
        }
    )
    monkeypatch.setattr("aeroguard.train_cnn.build_standard_dataset", lambda **_: fake_prepared)
    monkeypatch.setattr("aeroguard.models.cnn.get_device", lambda: torch.device("cpu"))

    with caplog.at_level(logging.INFO):
        res = run_train_cnn(
            subset="FD001",
            kind="quantile",
            seeds=[SEED],
            max_epochs=2,
            no_save=True,
            device="cpu",
        )
    assert res["best_seed"] == SEED
    assert len(res["seed_runs"][SEED]["history"]["val_loss"]) <= 2
    assert any("Epoch 01/02" in rec.message for rec in caplog.records)

    exit_code = main(["--seeds", str(SEED), "--max-epochs", "2", "--no-save"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert f"seed={SEED}: final_val_loss=" in captured.out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_train_cnn_cuda_returns_cpu_model() -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows()

    model, history = train_cnn(
        x_tr,
        y_tr,
        x_va,
        y_va,
        seed=SEED,
        kind="quantile",
        max_epochs=1,
        batch_size=16,
        device="cuda",
    )

    assert history["device"] == "cuda"
    assert len(history["train_loss"]) == 1
    assert np.all(np.isfinite(history["train_loss"]))
    assert np.all(np.isfinite(history["val_loss"]))
    assert not model.training
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert all(b.device.type == "cpu" for b in model.buffers())

    preds = predict_quantiles(model, x_va)
    assert preds.shape == (x_va.shape[0], len(QUANTILES))
    assert np.all(np.isfinite(preds))


def test_run_train_cnn_persists_artifacts_and_selects_by_val_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows(n_train=32, n_val=16)
    rng = np.random.default_rng(999)
    n_test = 12
    x_te = rng.normal(size=(n_test, WINDOW, len(FEATURES_14))).astype(np.float32)
    y_te_uncapped = np.linspace(10.0, 150.0, n_test, dtype=np.float32)
    y_te = np.minimum(y_te_uncapped, float(RUL_CAP)).astype(np.float32)

    fake_prepared = SimpleNamespace(
        subset="FD001",
        features=list(FEATURES_14),
        splits={
            "train": {"X": x_tr, "y": y_tr},
            "val": {"X": x_va, "y": y_va},
            "test": {"X": x_te, "y": y_te, "y_uncapped": y_te_uncapped},
        },
    )
    monkeypatch.setattr("aeroguard.train_cnn.build_standard_dataset", lambda **_: fake_prepared)

    # Construct two deterministic models: seed 7 has lower val_loss even though
    # seed 42 matches test targets much better (proving test set never selects seed).
    model_42 = QuantileCNN(len(FEATURES_14))
    model_42.eval()
    with torch.no_grad():
        for p in model_42.parameters():
            p.zero_()
        model_42.head.bias.copy_(torch.tensor([0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

    model_7 = QuantileCNN(len(FEATURES_14))
    model_7.eval()
    with torch.no_grad():
        for p in model_7.parameters():
            p.zero_()
        model_7.head.bias.copy_(torch.tensor([0.10, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]))

    fake_runs = {
        42: (
            model_42,
            {
                "train_loss": [0.060, 0.050],
                "val_loss": [0.055, 0.048],
                "lr": [1e-3, 1e-3],
                "seconds": [0.1, 0.1],
                "best_epoch": 2,
                "best_val_loss": 0.048,
                "epochs_ran": 2,
                "device": "cpu",
                "kind": "quantile",
                "seed": 42,
            },
        ),
        7: (
            model_7,
            {
                "train_loss": [0.040, 0.032],
                "val_loss": [0.035, 0.030],
                "lr": [1e-3, 1e-3],
                "seconds": [0.1, 0.1],
                "best_epoch": 2,
                "best_val_loss": 0.030,
                "epochs_ran": 2,
                "device": "cpu",
                "kind": "quantile",
                "seed": 7,
            },
        ),
    }

    def _fake_train_cnn(*args, seed, **kwargs):
        return fake_runs[int(seed)]

    monkeypatch.setattr("aeroguard.train_cnn.train_cnn", _fake_train_cnn)

    model_dir = tmp_path / "models" / "fd001"
    metrics_dir = tmp_path / "reports" / "metrics"
    figures_dir = tmp_path / "reports" / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "metadata.json").write_text(
        json.dumps({"preexisting_key": "preserve"}),
        encoding="utf-8",
    )

    result = run_train_cnn(
        subset="FD001",
        kind="quantile",
        seeds=[42, 7],
        max_epochs=2,
        no_save=False,
        device="cpu",
        model_dir=model_dir,
        metrics_dir=metrics_dir,
        figures_dir=figures_dir,
    )

    assert result["best_seed"] == 7

    ckpt_path = model_dir / "cnn.pt"
    metadata_path = model_dir / "metadata.json"
    history_path = metrics_dir / "cnn_history_fd001.json"
    seeds_path = metrics_dir / "cnn_seeds_fd001.json"
    fig_path = figures_dir / "cnn_training_curves_fd001.png"

    assert ckpt_path.is_file() and ckpt_path.stat().st_size < 5 * 1024 * 1024
    assert metadata_path.is_file()
    assert history_path.is_file()
    assert seeds_path.is_file()
    assert fig_path.is_file()
    assert fig_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert fig_path.stat().st_size > 1024

    loaded_model, loaded_cfg = load_cnn(ckpt_path)
    assert isinstance(loaded_model, QuantileCNN)
    assert loaded_cfg == {
        "kind": "quantile",
        "seed": 7,
        "best_epoch": 2,
        "val_loss": 0.030,
        "n_features": len(FEATURES_14),
        "window": WINDOW,
        "quantiles": list(QUANTILES),
        "rul_cap": RUL_CAP,
    }
    assert np.allclose(predict_quantiles(loaded_model, x_te), predict_quantiles(model_7, x_te))

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["preexisting_key"] == "preserve"
    assert metadata["cnn_selected_seed"] == 7

    histories = json.loads(history_path.read_text(encoding="utf-8"))
    assert set(histories.keys()) == {"42", "7"}
    assert histories["7"]["best_val_loss"] == pytest.approx(0.030)
    assert len(histories["42"]["train_loss"]) == 2

    seeds_payload = json.loads(seeds_path.read_text(encoding="utf-8"))
    assert seeds_payload["selected_seed"] == 7
    assert len(seeds_payload["records"]) == 2

    rec_42 = next(rec for rec in seeds_payload["records"] if rec["seed"] == 42)
    rec_7 = next(rec for rec in seeds_payload["records"] if rec["seed"] == 7)
    assert rec_42["rmse"] < rec_7["rmse"]  # seed 42 was better on test, yet seed 7 won by val_loss

    # Hand-verify raw metrics and aggregate mean/std (ddof=1) against actual predictions.
    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)
    raw_per_seed = []
    for m in (model_42, model_7):
        q = predict_quantiles(m, x_te)
        raw_per_seed.append(
            {
                "rmse": rmse(y_te, q[:, MEDIAN_INDEX]),
                "mae": mae(y_te, q[:, MEDIAN_INDEX]),
                "nasa_score_sum": nasa_score_sum(y_te, q[:, MEDIAN_INDEX]),
                "late_rate": late_rate(y_te, q[:, MEDIAN_INDEX]),
                "coverage": compute_coverage(y_te, q[:, lo_idx], q[:, hi_idx]),
            }
        )

    agg = seeds_payload["aggregate"]
    assert set(agg.keys()) == {"rmse", "mae", "nasa_score_sum", "late_rate", "coverage"}
    for metric_name, stats in agg.items():
        vals = [item[metric_name] for item in raw_per_seed]
        assert stats["mean"] == pytest.approx(round(float(np.mean(vals)), 4), abs=1e-4)
        assert stats["std"] == pytest.approx(round(float(np.std(vals, ddof=1)), 4), abs=1e-4)


def test_run_train_cnn_mse_does_not_overwrite_quantile_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    x_tr, y_tr, x_va, y_va = _make_synthetic_windows(n_train=32, n_val=16)
    x_te = x_va[:6]
    y_te = y_va[:6]
    y_te_uncapped = y_te + np.float32(15.0)
    x_te_all = x_va[:10]
    y_te_all = y_va[:10]
    y_te_all_uncapped = y_te_all + np.float32(25.0)

    fake_prepared = SimpleNamespace(
        subset="FD001",
        features=list(FEATURES_14),
        splits={
            "train": {"X": x_tr, "y": y_tr},
            "val": {"X": x_va, "y": y_va},
            "test": {"X": x_te, "y": y_te, "y_uncapped": y_te_uncapped},
            "test_all": {"X": x_te_all, "y": y_te_all, "y_uncapped": y_te_all_uncapped},
        },
    )
    monkeypatch.setattr("aeroguard.train_cnn.build_standard_dataset", lambda **_: fake_prepared)
    monkeypatch.setattr(evaluation, "METRICS_DIR", tmp_path / "metrics")

    model_dir = tmp_path / "models" / "fd001"
    figures_dir = tmp_path / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    sentinel_ckpt = model_dir / "cnn.pt"
    sentinel_ckpt.write_bytes(b"quantile-sentinel")
    (model_dir / "metadata.json").write_text(
        json.dumps({"cnn_selected_seed": 2026}),
        encoding="utf-8",
    )

    result = run_train_cnn(
        subset="FD001",
        kind="mse",
        seeds=[SEED],
        max_epochs=2,
        no_save=False,
        device="cpu",
        model_dir=model_dir,
        figures_dir=figures_dir,
    )

    assert sentinel_ckpt.read_bytes() == b"quantile-sentinel"
    assert (model_dir / "cnn_mse.pt").is_file()
    assert (tmp_path / "metrics" / "cnn_mse_history_fd001.json").is_file()
    assert (tmp_path / "metrics" / "cnn_mse_seeds_fd001.json").is_file()
    eval_path = tmp_path / "metrics" / "cnn_mse_fd001.json"
    assert eval_path.is_file()
    assert (figures_dir / "cnn_mse_training_curves_fd001.png").is_file()

    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["cnn_selected_seed"] == 2026
    assert metadata["cnn_mse_selected_seed"] == SEED
    assert result["aggregate"]["rmse"]["std"] == 0.0

    loaded_mse, mse_cfg = load_cnn(model_dir / "cnn_mse.pt")
    assert isinstance(loaded_mse, PointCNN)
    assert mse_cfg["kind"] == "mse"
    assert mse_cfg["seed"] == SEED

    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_payload["subset"] == "FD001"
    assert eval_payload["model"] == "cnn_mse"
    assert eval_payload["seed"] == SEED
    records = eval_payload["records"]
    assert [rec["split"] for rec in records] == ["val", "test_last", "test_all"]
    assert all(rec["model"] == "cnn_mse" for rec in records)

    split_lookup = {
        "val": (x_va, y_va, None),
        "test_last": (x_te, y_te, y_te_uncapped),
        "test_all": (x_te_all, y_te_all, y_te_all_uncapped),
    }
    for rec in records:
        x_sp, y_sp, y_unc = split_lookup[rec["split"]]
        preds_sp = predict_point(loaded_mse, x_sp)
        expected_rmse = rmse(y_sp, preds_sp)
        expected_mae = mae(y_sp, preds_sp)
        expected_nasa = nasa_score_sum(y_sp, preds_sp)
        expected_late = late_rate(y_sp, preds_sp)
        assert rec["rmse"] == pytest.approx(round(expected_rmse, 4), abs=1e-4)
        assert rec["mae"] == pytest.approx(round(expected_mae, 4), abs=1e-4)
        assert rec["nasa_score_sum"] == pytest.approx(round(expected_nasa, 4), abs=1e-4)
        assert rec["late_rate"] == pytest.approx(round(expected_late, 4), abs=1e-4)
        assert "coverage" not in rec
        assert "pinball" not in rec
        if y_unc is not None:
            assert rec["rmse_uncapped"] == pytest.approx(round(rmse(y_unc, preds_sp), 4), abs=1e-4)
        else:
            assert "rmse_uncapped" not in rec

    # Verify CLI output prints MSE evaluation table and comparison line when cnn_fd001.json exists.
    (tmp_path / "metrics" / "cnn_fd001.json").write_text(
        json.dumps({"records": [{"model": "cnn_quantile", "split": "test_last", "rmse": 17.3194}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "aeroguard.train_cnn.run_train_cnn",
        lambda **_: {
            **result,
            "eval_metrics_path": str(eval_path),
        },
    )
    assert main(["--subset", "FD001", "--kind", "mse", "--seeds", str(SEED)]) == 0
    cli_out = capsys.readouterr().out
    assert "Selected MSE CNN evaluation (FD001, seed=42):" in cli_out
    assert "cnn_quantile q50 RMSE=17.3194 vs cnn_mse RMSE=" in cli_out

    with pytest.raises(ValueError, match="duplicates"):
        run_train_cnn(seeds=[SEED, SEED], max_epochs=1, no_save=True)
