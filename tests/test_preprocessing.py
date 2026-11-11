import time

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from aeroguard.config import EXPECTED_ROWS, FEATURES_14, RUL_CAP, WINDOW
from aeroguard.data import (
    add_test_targets,
    add_train_targets,
    filter_engines,
    get_splits,
    load_raw,
    load_test_rul,
)
from aeroguard.preprocessing import apply_scaler, fit_scaler, make_windows


def test_scaler_fitted_on_train_only_gives_expected_shifted_test_mean() -> None:
    # sensor_2: mean=1.0, std(ddof=0)=1.0; sensor_3: mean=20.0, std(ddof=0)=10.0
    train_df = pd.DataFrame(
        {
            "engine_id": [1, 1, 2, 2],
            "cycle": [1, 2, 1, 2],
            "sensor_2": [0.0, 2.0, 0.0, 2.0],
            "sensor_3": [10.0, 10.0, 30.0, 30.0],
            "sensor_4": [500.0, 501.0, 502.0, 503.0],
            "rul": [3, 2, 1, 0],
        }
    )
    # Shifted test frame: sensor_2 -> [99.0, 101.0] (mean=100.0); sensor_3 -> [4.0, 6.0] (mean=5.0)
    test_df = pd.DataFrame(
        {
            "engine_id": [3, 3],
            "cycle": [1, 2],
            "sensor_2": [100.0, 102.0],
            "sensor_3": [60.0, 80.0],
            "sensor_4": [700.0, 701.0],
            "rul": [1, 0],
        }
    )

    features = ["sensor_2", "sensor_3"]
    scaler = fit_scaler(train_df, features)
    assert isinstance(scaler, StandardScaler)

    scaled_train = apply_scaler(train_df, scaler, features)
    scaled_test = apply_scaler(test_df, scaler, features)

    # Copy semantics and untouched non-feature columns.
    assert train_df["sensor_2"].tolist() == [0.0, 2.0, 0.0, 2.0]
    assert test_df["sensor_2"].tolist() == [100.0, 102.0]
    assert scaled_test["engine_id"].tolist() == [3, 3]
    assert scaled_test["cycle"].tolist() == [1, 2]
    assert scaled_test["sensor_4"].tolist() == [700.0, 701.0]
    assert scaled_test["rul"].tolist() == [1, 0]
    assert pd.api.types.is_integer_dtype(scaled_test["engine_id"])
    assert pd.api.types.is_integer_dtype(scaled_test["rul"])
    assert scaled_test["sensor_4"].dtype == np.float64

    assert scaled_train["sensor_2"].dtype == np.float32
    assert scaled_train["sensor_3"].dtype == np.float32
    assert scaled_test["sensor_2"].dtype == np.float32
    assert scaled_test["sensor_3"].dtype == np.float32

    assert np.allclose(scaled_train[features].mean().to_numpy(), [0.0, 0.0], atol=1e-6)
    assert np.allclose(scaled_train[features].std(ddof=0).to_numpy(), [1.0, 1.0], atol=1e-6)
    assert np.allclose(scaled_test["sensor_2"].to_numpy(), [99.0, 101.0], atol=1e-6)
    assert np.allclose(scaled_test["sensor_3"].to_numpy(), [4.0, 6.0], atol=1e-6)
    assert np.isclose(float(scaled_test["sensor_2"].mean()), 100.0, atol=1e-6)
    assert np.isclose(float(scaled_test["sensor_3"].mean()), 5.0, atol=1e-6)


def test_make_windows_toy_engine_padding_and_label_alignment() -> None:
    # Supply cycles out of order to verify per-engine cycle sorting.
    toy = pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 1, 1],
            "cycle": [3, 1, 5, 2, 4],
            "f1": [3.0, 1.0, 5.0, 2.0, 4.0],
            "f2": [30.0, 10.0, 50.0, 20.0, 40.0],
            "rul": [2, 4, 0, 3, 1],
        }
    )

    x_win, y_win, meta = make_windows(toy, ["f1", "f2"], window=3, label_col="rul")

    r1, r2, r3, r4, r5 = [1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]
    expected_x = np.array(
        [
            [r1, r1, r1],
            [r1, r1, r2],
            [r1, r2, r3],
            [r2, r3, r4],
            [r3, r4, r5],
        ],
        dtype=np.float32,
    )
    expected_y = np.array([4.0, 3.0, 2.0, 1.0, 0.0], dtype=np.float32)

    assert x_win.dtype == np.float32
    assert y_win.dtype == np.float32
    assert x_win.shape == (5, 3, 2)
    assert np.array_equal(x_win, expected_x)
    assert np.array_equal(y_win, expected_y)
    assert list(meta.columns) == ["engine_id", "cycle"]
    assert meta["engine_id"].tolist() == [1, 1, 1, 1, 1]
    assert meta["cycle"].tolist() == [1, 2, 3, 4, 5]


def test_make_windows_never_mixes_engines() -> None:
    # Engine 10 has 3 rows (< window=4); Engine 2 has 4 rows (== window=4).
    toy = pd.DataFrame(
        {
            "engine_id": [10, 2, 10, 2, 2, 10, 2],
            "cycle": [2, 3, 1, 1, 4, 3, 2],
            "f1": [2.0, 103.0, 1.0, 101.0, 104.0, 3.0, 102.0],
            "rul": [1, 1, 2, 3, 0, 0, 2],
        }
    )

    x_win, y_win, meta = make_windows(toy, ["f1"], window=4, label_col="rul")

    assert x_win.shape == (7, 4, 1)
    assert x_win.dtype == np.float32
    assert y_win.dtype == np.float32

    # Engine 2 (rows 0..3) must only ever contain values in {101, 102, 103, 104}.
    eng2_expected = np.array(
        [
            [[101.0], [101.0], [101.0], [101.0]],
            [[101.0], [101.0], [101.0], [102.0]],
            [[101.0], [101.0], [102.0], [103.0]],
            [[101.0], [102.0], [103.0], [104.0]],
        ],
        dtype=np.float32,
    )
    # Engine 10 (rows 4..6) must only ever contain values in {1, 2, 3}.
    eng10_expected = np.array(
        [
            [[1.0], [1.0], [1.0], [1.0]],
            [[1.0], [1.0], [1.0], [2.0]],
            [[1.0], [1.0], [2.0], [3.0]],
        ],
        dtype=np.float32,
    )

    assert meta["engine_id"].tolist() == [2, 2, 2, 2, 10, 10, 10]
    assert meta["cycle"].tolist() == [1, 2, 3, 4, 1, 2, 3]
    assert np.array_equal(x_win[:4], eng2_expected)
    assert np.array_equal(x_win[4:], eng10_expected)
    assert np.array_equal(y_win, np.array([3.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0], dtype=np.float32))


def test_fd001_train_all_cycle_windows_count_speed_and_dtype() -> None:
    train_df = add_train_targets(load_raw("FD001", "train"))
    splits = get_splits("FD001")
    train_split_df = filter_engines(train_df, splits["train"])

    scaler = fit_scaler(train_split_df, FEATURES_14)
    scaled_all = apply_scaler(train_df, scaler, FEATURES_14)

    t0 = time.perf_counter()
    x_all, y_all, meta = make_windows(
        scaled_all,
        FEATURES_14,
        window=WINDOW,
        label_col="rul",
        last_only=False,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0
    assert len(x_all) == len(train_df) == EXPECTED_ROWS["FD001"]["train"]
    assert x_all.shape == (len(train_df), WINDOW, len(FEATURES_14))
    assert y_all.shape == (len(train_df),)
    assert x_all.dtype == np.float32
    assert y_all.dtype == np.float32
    assert np.isfinite(x_all).all()
    assert np.isfinite(y_all).all()
    assert list(meta.columns) == ["engine_id", "cycle"]
    assert meta["engine_id"].tolist() == train_df["engine_id"].tolist()
    assert meta["cycle"].tolist() == train_df["cycle"].tolist()
    assert np.array_equal(y_all, train_df["rul"].to_numpy(dtype=np.float32))


def test_last_only_matches_final_engine_cycles_on_toy_and_fd001_test() -> None:
    toy = pd.DataFrame(
        {
            "engine_id": [1, 1, 2, 2, 2, 2],
            "cycle": [1, 2, 1, 2, 3, 4],
            "f1": [10.0, 11.0, 20.0, 21.0, 22.0, 23.0],
            "rul": [1, 0, 3, 2, 1, 0],
        }
    )
    x_all, y_all, meta_all = make_windows(toy, ["f1"], window=3, label_col="rul", last_only=False)
    x_last, y_last, meta_last = make_windows(toy, ["f1"], window=3, label_col="rul", last_only=True)

    last_indices = meta_all.groupby("engine_id").tail(1).index.to_numpy()
    assert x_last.shape == (2, 3, 1)
    assert x_last.dtype == np.float32
    assert y_last.dtype == np.float32
    assert np.array_equal(x_last, x_all[last_indices])
    assert np.array_equal(y_last, y_all[last_indices])
    assert meta_last["engine_id"].tolist() == [1, 2]
    assert meta_last["cycle"].tolist() == [2, 4]

    # Real FD001 test set: fit scaler only on FD001 train split, never test.
    train_df = load_raw("FD001", "train")
    splits = get_splits("FD001")
    scaler = fit_scaler(filter_engines(train_df, splits["train"]), FEATURES_14)

    test_rul = load_test_rul("FD001")
    test_df = add_test_targets(load_raw("FD001", "test"), test_rul, cap=RUL_CAP)
    scaled_test = apply_scaler(test_df, scaler, FEATURES_14)
    x_test, y_test, meta_test = make_windows(
        scaled_test,
        FEATURES_14,
        window=WINDOW,
        label_col="rul",
        last_only=True,
    )

    n_test_engines = EXPECTED_ROWS["FD001"]["test_engines"]
    expected_last_cycles = test_df.groupby("engine_id")["cycle"].max()
    assert x_test.shape == (n_test_engines, WINDOW, len(FEATURES_14))
    assert x_test.dtype == np.float32
    assert y_test.dtype == np.float32
    assert len(meta_test) == n_test_engines
    assert meta_test["engine_id"].tolist() == list(range(1, n_test_engines + 1))
    assert meta_test["cycle"].tolist() == expected_last_cycles.tolist()
    assert np.array_equal(y_test, test_rul.clip(upper=RUL_CAP).to_numpy(dtype=np.float32))


def test_make_windows_missing_or_none_label_empty_and_validation_errors() -> None:
    toy = pd.DataFrame(
        {
            "engine_id": [1, 1],
            "cycle": [1, 2],
            "f1": [5.0, 6.0],
        }
    )

    x_none, y_none, meta_none = make_windows(toy, ["f1"], window=2, label_col=None)
    assert x_none.dtype == np.float32
    assert y_none.dtype == np.float32
    assert y_none.shape == (2,)
    assert np.isnan(y_none).all()
    assert len(meta_none) == 2

    x_missing, y_missing, _ = make_windows(toy, ["f1"], window=2, label_col="rul")
    assert x_missing.dtype == np.float32
    assert y_missing.dtype == np.float32
    assert np.isnan(y_missing).all()

    # Window size 1 edge case.
    x_w1, y_w1, _ = make_windows(toy, ["f1"], window=1, label_col=None)
    assert x_w1.shape == (2, 1, 1)
    assert np.array_equal(x_w1, np.array([[[5.0]], [[6.0]]], dtype=np.float32))
    assert np.isnan(y_w1).all()

    # Empty DataFrame edge cases.
    empty_df = toy.iloc[0:0].copy()
    x_emp, y_emp, meta_emp = make_windows(empty_df, ["f1"], window=3, label_col=None)
    assert x_emp.shape == (0, 3, 1)
    assert x_emp.dtype == np.float32
    assert y_emp.shape == (0,)
    assert y_emp.dtype == np.float32
    assert list(meta_emp.columns) == ["engine_id", "cycle"]
    assert len(meta_emp) == 0

    scaler = fit_scaler(toy, ["f1"])
    scaled_empty = apply_scaler(empty_df, scaler, ["f1"])
    assert scaled_empty.empty
    assert scaled_empty["f1"].dtype == np.float32

    with pytest.raises(ValueError):
        fit_scaler(empty_df, ["f1"])
    with pytest.raises(ValueError):
        fit_scaler(toy, [])
    with pytest.raises(KeyError):
        fit_scaler(toy, ["missing_sensor"])
    with pytest.raises(ValueError):
        apply_scaler(toy, StandardScaler(), ["f1"])
    with pytest.raises(ValueError):
        make_windows(toy, ["f1"], window=0)
    with pytest.raises(KeyError):
        make_windows(toy[["cycle", "f1"]], ["f1"], window=2)
