from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aeroguard.config import CNN_SEEDS, FEATURES_14, QUANTILES, RUL_CAP, SEED, WINDOW
from aeroguard.models.cnn import (
    PointCNN,
    QuantileCNN,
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
