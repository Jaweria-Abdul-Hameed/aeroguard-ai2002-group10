import math
import time

import numpy as np
import pandas as pd
import pytest

from aeroguard.config import EXPECTED_ROWS, FEATURES_14, WINDOW
from aeroguard.data import add_train_targets, filter_engines, get_splits, load_raw
from aeroguard.features import feature_columns, window_features
from aeroguard.preprocessing import apply_scaler, fit_scaler, make_windows


def test_feature_columns_order_and_length() -> None:
    cols = feature_columns(["sensor_2", "sensor_3"])
    assert cols == [
        "sensor_2_mean",
        "sensor_2_std",
        "sensor_2_slope",
        "sensor_2_last",
        "sensor_3_mean",
        "sensor_3_std",
        "sensor_3_slope",
        "sensor_3_last",
    ]

    fd001_cols = feature_columns(FEATURES_14)
    assert len(fd001_cols) == 4 * len(FEATURES_14) == 56
    assert fd001_cols[:4] == [
        "sensor_2_mean",
        "sensor_2_std",
        "sensor_2_slope",
        "sensor_2_last",
    ]
    assert fd001_cols[-4:] == [
        "sensor_21_mean",
        "sensor_21_std",
        "sensor_21_slope",
        "sensor_21_last",
    ]


def test_window_features_linear_and_constant_hand_computed() -> None:
    # Window 0: y = 2x + 1 over x = 0..4 -> [1, 3, 5, 7, 9]
    #   mean = 5.0, last = 9.0, slope = 2.0
    #   std(ddof=0) = sqrt((16 + 4 + 0 + 4 + 16) / 5) = sqrt(8)
    # Window 1: constant 7.5 over x = 0..4 -> mean = 7.5, std = 0.0, slope = 0.0, last = 7.5
    x = np.arange(5, dtype=np.float32)
    linear = 2.0 * x + 1.0
    constant = np.full(5, 7.5, dtype=np.float32)

    # Feature 0: [linear, constant]; Feature 1: [constant * 1000, -linear]
    windows = np.empty((2, 5, 2), dtype=np.float32)
    windows[0, :, 0] = linear
    windows[1, :, 0] = constant
    windows[0, :, 1] = 1000.0 * np.ones(5, dtype=np.float32)
    windows[1, :, 1] = -linear

    names = ["sensor_2", "sensor_3"]
    df = window_features(windows, names)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 4 * len(names))
    assert list(df.columns) == feature_columns(names)

    expected_std = math.sqrt(8.0)
    assert np.isclose(df.loc[0, "sensor_2_mean"], 5.0, atol=1e-12)
    assert np.isclose(df.loc[0, "sensor_2_std"], expected_std, atol=1e-12)
    assert np.isclose(df.loc[0, "sensor_2_slope"], 2.0, atol=1e-12)
    assert np.isclose(df.loc[0, "sensor_2_last"], 9.0, atol=1e-12)

    assert np.isclose(df.loc[1, "sensor_2_mean"], 7.5, atol=1e-12)
    assert df.loc[1, "sensor_2_std"] == 0.0
    assert df.loc[1, "sensor_2_slope"] == 0.0
    assert np.isclose(df.loc[1, "sensor_2_last"], 7.5, atol=1e-12)

    assert np.isclose(df.loc[0, "sensor_3_mean"], 1000.0, atol=1e-12)
    assert df.loc[0, "sensor_3_std"] == 0.0
    assert df.loc[0, "sensor_3_slope"] == 0.0
    assert np.isclose(df.loc[0, "sensor_3_last"], 1000.0, atol=1e-12)

    assert np.isclose(df.loc[1, "sensor_3_mean"], -5.0, atol=1e-12)
    assert np.isclose(df.loc[1, "sensor_3_std"], expected_std, atol=1e-12)
    assert np.isclose(df.loc[1, "sensor_3_slope"], -2.0, atol=1e-12)
    assert np.isclose(df.loc[1, "sensor_3_last"], -9.0, atol=1e-12)


def test_window_features_matches_numpy_polyfit_on_noisy_batch() -> None:
    rng = np.random.default_rng(123)
    windows = rng.normal(loc=100.0, scale=3.5, size=(12, WINDOW, 4)).astype(np.float32)
    names = ["f_a", "f_b", "f_c", "f_d"]

    df = window_features(X=windows, feature_names=names)
    assert df.shape == (12, 16)
    assert list(df.columns) == feature_columns(names)

    x_axis = np.arange(WINDOW, dtype=np.float64)
    for row_idx in range(windows.shape[0]):
        for feat_idx, name in enumerate(names):
            series = windows[row_idx, :, feat_idx].astype(np.float64)
            expected_slope = float(np.polyfit(x_axis, series, deg=1)[0])
            assert np.isclose(df.loc[row_idx, f"{name}_mean"], series.mean(), atol=1e-10)
            assert np.isclose(df.loc[row_idx, f"{name}_std"], series.std(ddof=0), atol=1e-10)
            assert np.isclose(df.loc[row_idx, f"{name}_slope"], expected_slope, atol=1e-10)
            assert np.isclose(df.loc[row_idx, f"{name}_last"], series[-1], atol=1e-10)


def test_window_features_edge_cases_and_validation() -> None:
    # W=1 should yield zero std and zero slope without division-by-zero NaNs.
    w1 = np.array([[[4.5], [-2.0]]], dtype=np.float32)
    w1 = w1.reshape(2, 1, 1)
    df_w1 = window_features(w1, ["sensor_2"])
    assert df_w1.shape == (2, 4)
    assert np.allclose(df_w1.to_numpy(), [[4.5, 0.0, 0.0, 4.5], [-2.0, 0.0, 0.0, -2.0]])

    # N=0 empty batch keeps expected 4F columns.
    empty = np.empty((0, WINDOW, 2), dtype=np.float32)
    df_empty = window_features(empty, ["sensor_2", "sensor_3"])
    assert df_empty.shape == (0, 8)
    assert list(df_empty.columns) == feature_columns(["sensor_2", "sensor_3"])

    with pytest.raises(ValueError):
        window_features(np.zeros((2, 3), dtype=np.float32), ["sensor_2"])
    with pytest.raises(ValueError):
        window_features(np.empty((2, 0, 1), dtype=np.float32), ["sensor_2"])
    with pytest.raises(ValueError):
        window_features(np.zeros((2, 3, 2), dtype=np.float32), ["sensor_2"])
    with pytest.raises(ValueError):
        window_features(np.zeros((2, 3, 0), dtype=np.float32), [])
    with pytest.raises(ValueError):
        window_features(np.zeros((2, 3, 2), dtype=np.float32), ["sensor_2", "sensor_2"])


def test_fd001_all_train_windows_features_speed_and_shape() -> None:
    train_df = add_train_targets(load_raw("FD001", "train"))
    splits = get_splits("FD001")
    scaler = fit_scaler(filter_engines(train_df, splits["train"]), FEATURES_14)
    scaled_df = apply_scaler(train_df, scaler, FEATURES_14)
    windows, _, _ = make_windows(scaled_df, FEATURES_14, window=WINDOW, label_col="rul")

    t0 = time.perf_counter()
    tab_df = window_features(windows, FEATURES_14)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0
    assert tab_df.shape == (EXPECTED_ROWS["FD001"]["train"], 4 * len(FEATURES_14))
    assert list(tab_df.columns) == feature_columns(FEATURES_14)
    assert np.isfinite(tab_df.to_numpy()).all()
