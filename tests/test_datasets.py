import time

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from aeroguard.config import EXPECTED_ROWS, FEATURES_14, RUL_CAP, WINDOW
from aeroguard.data import get_splits, load_test_rul
from aeroguard.datasets import (
    PreparedData,
    build_regime_dataset,
    build_regime_test_dataset,
    build_standard_dataset,
)
from aeroguard.features import feature_columns


@pytest.fixture(scope="module")
def fd001_bundle() -> tuple[PreparedData, float]:
    start = time.perf_counter()
    prepared = build_standard_dataset()
    elapsed = time.perf_counter() - start
    return prepared, elapsed


def test_fd001_split_shapes_runtime_and_disjoint_engines(
    fd001_bundle: tuple[PreparedData, float],
) -> None:
    prepared, elapsed = fd001_bundle

    assert elapsed < 10.0
    assert isinstance(prepared, PreparedData)
    assert prepared.subset == "FD001"
    assert prepared.fit_on == "FD001"
    assert prepared.features == FEATURES_14
    assert isinstance(prepared.scaler, StandardScaler)

    expected_split_names = {"train", "val", "calib", "test", "test_all"}
    assert set(prepared.splits.keys()) == expected_split_names

    n_features = len(FEATURES_14)
    for split_name, split_data in prepared.splits.items():
        assert set(split_data.keys()) == {"X", "y", "y_uncapped", "meta"}
        x_arr = split_data["X"]
        y_arr = split_data["y"]
        y_uncapped = split_data["y_uncapped"]
        meta = split_data["meta"]

        assert x_arr.dtype == np.float32, split_name
        assert y_arr.dtype == np.float32, split_name
        assert y_uncapped.dtype == np.float32, split_name
        assert x_arr.ndim == 3
        assert x_arr.shape[1:] == (WINDOW, n_features)
        assert y_arr.shape == (x_arr.shape[0],)
        assert y_uncapped.shape == (x_arr.shape[0],)
        assert len(meta) == x_arr.shape[0]
        assert list(meta.columns) == ["engine_id", "cycle"]
        assert np.isfinite(x_arr).all()
        assert np.isfinite(y_arr).all()
        assert np.isfinite(y_uncapped).all()

    n_train = len(prepared.splits["train"]["X"])
    n_val = len(prepared.splits["val"]["X"])
    n_calib = len(prepared.splits["calib"]["X"])
    assert n_train > 0 and n_val > 0 and n_calib > 0
    assert n_train + n_val + n_calib == EXPECTED_ROWS["FD001"]["train"]

    assert len(prepared.splits["test"]["X"]) == EXPECTED_ROWS["FD001"]["test_engines"]
    assert len(prepared.splits["test_all"]["X"]) == EXPECTED_ROWS["FD001"]["test"]

    persisted_splits = get_splits("FD001")
    split_engine_sets = {
        name: set(prepared.splits[name]["meta"]["engine_id"].unique().tolist())
        for name in ("train", "val", "calib")
    }
    for name in ("train", "val", "calib"):
        assert split_engine_sets[name] == set(persisted_splits[name])

    assert split_engine_sets["train"].isdisjoint(split_engine_sets["val"])
    assert split_engine_sets["train"].isdisjoint(split_engine_sets["calib"])
    assert split_engine_sets["val"].isdisjoint(split_engine_sets["calib"])
    assert (
        split_engine_sets["train"] | split_engine_sets["val"] | split_engine_sets["calib"]
        == set(range(1, EXPECTED_ROWS["FD001"]["train_engines"] + 1))
    )


def test_fd001_scaling_fitted_on_train_only(
    fd001_bundle: tuple[PreparedData, float],
) -> None:
    prepared, _ = fd001_bundle

    # The final timestep of every all-cycle window equals the exact scaled row for that cycle.
    train_rows = prepared.splits["train"]["X"][:, -1, :]
    val_rows = prepared.splits["val"]["X"][:, -1, :]

    train_means = train_rows.mean(axis=0)
    train_stds = train_rows.std(axis=0, ddof=0)
    assert np.allclose(train_means, 0.0, atol=1e-3)
    assert np.allclose(train_stds, 1.0, atol=1e-3)

    val_means = val_rows.mean(axis=0)
    assert np.max(np.abs(val_means)) > 1e-2
    assert not np.allclose(val_means, 0.0, atol=1e-3)


def test_fd001_targets_cap_and_test_uncapped_alignment(
    fd001_bundle: tuple[PreparedData, float],
) -> None:
    prepared, _ = fd001_bundle

    for split_name, split_data in prepared.splits.items():
        y_capped = split_data["y"]
        y_uncapped = split_data["y_uncapped"]
        assert float(y_capped.min()) >= 0.0, split_name
        assert float(y_capped.max()) <= float(RUL_CAP), split_name
        assert np.array_equal(y_capped, np.minimum(y_uncapped, RUL_CAP)), split_name

    test_rul = load_test_rul("FD001")
    test_split = prepared.splits["test"]
    assert test_split["meta"]["engine_id"].tolist() == list(
        range(1, EXPECTED_ROWS["FD001"]["test_engines"] + 1)
    )
    assert np.array_equal(test_split["y_uncapped"], test_rul.to_numpy(dtype=np.float32))
    assert np.array_equal(
        test_split["y"], test_rul.clip(upper=RUL_CAP).to_numpy(dtype=np.float32)
    )


def test_prepared_data_tabular_cache_and_holdout(
    fd001_bundle: tuple[PreparedData, float],
) -> None:
    prepared, _ = fd001_bundle

    tab_val_first = prepared.tabular("val")
    tab_val_second = prepared.tabular("val")
    assert tab_val_first is tab_val_second
    assert tab_val_first.shape == (
        len(prepared.splits["val"]["X"]),
        4 * len(FEATURES_14),
    )
    assert list(tab_val_first.columns) == feature_columns(FEATURES_14)

    holdout = prepared.holdout()
    n_val = len(prepared.splits["val"]["X"])
    n_calib = len(prepared.splits["calib"]["X"])
    assert set(holdout.keys()) == {"X", "y", "y_uncapped", "meta"}
    assert holdout["X"].shape == (n_val + n_calib, WINDOW, len(FEATURES_14))
    assert np.array_equal(holdout["X"][:n_val], prepared.splits["val"]["X"])
    assert np.array_equal(holdout["X"][n_val:], prepared.splits["calib"]["X"])
    assert np.array_equal(
        holdout["y"],
        np.concatenate([prepared.splits["val"]["y"], prepared.splits["calib"]["y"]]),
    )
    assert np.array_equal(
        holdout["y_uncapped"],
        np.concatenate(
            [prepared.splits["val"]["y_uncapped"], prepared.splits["calib"]["y_uncapped"]]
        ),
    )
    assert list(holdout["meta"].index) == list(range(n_val + n_calib))
    assert set(holdout["meta"]["engine_id"].unique()) == (
        set(prepared.splits["val"]["meta"]["engine_id"].unique())
        | set(prepared.splits["calib"]["meta"]["engine_id"].unique())
    )

    tab_holdout = prepared.tabular("holdout")
    assert tab_holdout is prepared.tabular("holdout")
    assert tab_holdout.shape == (n_val + n_calib, 4 * len(FEATURES_14))
    expected_tab_holdout = pd.concat(
        [prepared.tabular("val"), prepared.tabular("calib")],
        ignore_index=True,
    )
    assert np.allclose(tab_holdout.to_numpy(), expected_tab_holdout.to_numpy())

    with pytest.raises(KeyError):
        prepared.tabular("nonexistent")

    incomplete = PreparedData(
        subset="FD001",
        fit_on="FD001",
        features=FEATURES_14,
        scaler=prepared.scaler,
        splits={"train": prepared.splits["train"]},
    )
    with pytest.raises(KeyError):
        incomplete.holdout()


def test_build_standard_dataset_cross_subset_and_validation(
    fd001_bundle: tuple[PreparedData, float],
) -> None:
    fd001, _ = fd001_bundle
    fd002_on_fd001 = build_standard_dataset(subset="FD002", fit_on="FD001")

    assert fd002_on_fd001.subset == "FD002"
    assert fd002_on_fd001.fit_on == "FD001"
    assert np.allclose(fd002_on_fd001.scaler.mean_, fd001.scaler.mean_)
    assert np.allclose(fd002_on_fd001.scaler.scale_, fd001.scaler.scale_)
    assert len(fd002_on_fd001.splits["train"]["X"]) == len(fd001.splits["train"]["X"])
    assert fd002_on_fd001.splits["test"]["X"].shape == (
        EXPECTED_ROWS["FD002"]["test_engines"],
        WINDOW,
        len(FEATURES_14),
    )
    assert fd002_on_fd001.splits["test_all"]["X"].shape == (
        EXPECTED_ROWS["FD002"]["test"],
        WINDOW,
        len(FEATURES_14),
    )
    assert np.array_equal(
        fd002_on_fd001.splits["test"]["y_uncapped"],
        load_test_rul("FD002").to_numpy(dtype=np.float32),
    )

    with pytest.raises(ValueError):
        build_standard_dataset(subset="FD999")
    with pytest.raises(ValueError):
        build_standard_dataset(fit_on="FD999")


def test_regime_dataset_fd002_shapes_and_splits() -> None:
    """Verify build_regime_dataset on FD002 and build_regime_test_dataset on FD004."""
    start = time.perf_counter()
    ds_fd002 = build_regime_dataset(subset="FD002", fit_on="FD002")
    elapsed = time.perf_counter() - start

    assert elapsed < 20.0
    assert isinstance(ds_fd002, PreparedData)
    assert ds_fd002.subset == "FD002"
    assert ds_fd002.fit_on == "FD002"
    assert ds_fd002.features == FEATURES_14

    assert isinstance(ds_fd002.scaler, dict)
    assert "settings_scaler" in ds_fd002.scaler
    assert "kmeans" in ds_fd002.scaler
    assert "regime_scalers" in ds_fd002.scaler
    assert len(ds_fd002.scaler["regime_scalers"]) == 6

    expected_split_names = {"train", "val", "calib", "test", "test_all"}
    assert set(ds_fd002.splits.keys()) == expected_split_names

    n_features = len(FEATURES_14)
    for split_name, split_data in ds_fd002.splits.items():
        assert set(split_data.keys()) == {"X", "y", "y_uncapped", "meta"}
        x_arr = split_data["X"]
        y_arr = split_data["y"]
        y_uncapped = split_data["y_uncapped"]
        meta = split_data["meta"]

        assert x_arr.dtype == np.float32, split_name
        assert y_arr.dtype == np.float32, split_name
        assert y_uncapped.dtype == np.float32, split_name
        assert x_arr.ndim == 3
        assert x_arr.shape[1:] == (WINDOW, n_features)
        assert y_arr.shape == (x_arr.shape[0],)
        assert y_uncapped.shape == (x_arr.shape[0],)
        assert len(meta) == x_arr.shape[0]
        assert list(meta.columns) == ["engine_id", "cycle"]
        assert np.isfinite(x_arr).all()
        assert np.isfinite(y_arr).all()
        assert np.isfinite(y_uncapped).all()

    n_train = len(ds_fd002.splits["train"]["X"])
    n_val = len(ds_fd002.splits["val"]["X"])
    n_calib = len(ds_fd002.splits["calib"]["X"])
    assert n_train + n_val + n_calib == EXPECTED_ROWS["FD002"]["train"]
    assert len(ds_fd002.splits["test"]["X"]) == EXPECTED_ROWS["FD002"]["test_engines"]
    assert len(ds_fd002.splits["test_all"]["X"]) == EXPECTED_ROWS["FD002"]["test"]

    persisted_splits = get_splits("FD002")
    split_engine_sets = {
        name: set(ds_fd002.splits[name]["meta"]["engine_id"].unique().tolist())
        for name in ("train", "val", "calib")
    }
    for name in ("train", "val", "calib"):
        assert split_engine_sets[name] == set(persisted_splits[name])
    assert split_engine_sets["train"].isdisjoint(split_engine_sets["val"])
    assert split_engine_sets["train"].isdisjoint(split_engine_sets["calib"])
    assert split_engine_sets["val"].isdisjoint(split_engine_sets["calib"])

    # Test FD004 test set helper with pre-fitted regime bundle
    ds_fd004 = build_regime_test_dataset("FD004", fit_on="FD002", regime_bundle=ds_fd002.scaler)
    assert ds_fd004.subset == "FD004"
    assert ds_fd004.fit_on == "FD002"
    assert len(ds_fd004.splits["test"]["X"]) == EXPECTED_ROWS["FD004"]["test_engines"]
    assert len(ds_fd004.splits["test_all"]["X"]) == EXPECTED_ROWS["FD004"]["test"]
    assert ds_fd004.splits["test"]["X"].shape[1:] == (WINDOW, n_features)

    # Test error handling
    with pytest.raises(ValueError):
        build_regime_dataset(subset="FD999")
    with pytest.raises(ValueError):
        build_regime_dataset(fit_on="FD999")

