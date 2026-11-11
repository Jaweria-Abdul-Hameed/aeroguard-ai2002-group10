from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aeroguard.config import DATA_PROCESSED, EXPECTED_ROWS, SEED
from aeroguard.data import (
    filter_engines,
    get_splits,
    load_raw,
    load_splits,
    save_splits,
    split_engines,
)


def test_split_engines_disjoint_union_sorted_and_deterministic() -> None:
    raw_ids = [5, 2, 5, 1, 3, 4, 10, 9, 8, 7, 6]
    first = split_engines(raw_ids)
    second = split_engines(raw_ids)

    assert first == second
    assert set(first.keys()) == {"train", "val", "calib"}

    train_set = set(first["train"])
    val_set = set(first["val"])
    calib_set = set(first["calib"])

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(calib_set)
    assert val_set.isdisjoint(calib_set)
    assert train_set | val_set | calib_set == set(range(1, 11))

    for split_ids in first.values():
        assert split_ids == sorted(split_ids)
        assert all(type(engine_id) is int for engine_id in split_ids)

    different_seed = split_engines(raw_ids, seed=SEED + 1)
    assert different_seed != first


def test_fd001_and_fd002_persisted_splits_contract() -> None:
    expected_sizes = {
        "FD001": (70, 15, 15),
        "FD002": (182, 39, 39),
    }

    for subset, (n_train, n_val, n_calib) in expected_sizes.items():
        split_file = DATA_PROCESSED / f"splits_{subset.lower()}.json"
        assert split_file.is_file()

        splits = get_splits(subset)
        loaded = load_splits(split_file)
        assert splits == loaded

        assert len(splits["train"]) == n_train
        assert len(splits["val"]) == n_val
        assert len(splits["calib"]) == n_calib

        train_set = set(splits["train"])
        val_set = set(splits["val"])
        calib_set = set(splits["calib"])

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(calib_set)
        assert val_set.isdisjoint(calib_set)

        n_engines = EXPECTED_ROWS[subset]["train_engines"]
        expected_all = set(range(1, n_engines + 1))
        assert train_set | val_set | calib_set == expected_all

        for split_ids in splits.values():
            assert split_ids == sorted(split_ids)
            assert all(type(engine_id) is int for engine_id in split_ids)

        assert splits == split_engines(range(1, n_engines + 1))


def test_save_and_load_splits_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "splits_custom.json"
    splits = {
        "train": [np.int64(1), np.int64(3), np.int64(5)],
        "val": [np.int64(2)],
        "calib": [np.int64(4), np.int64(6)],
    }

    saved_path = save_splits(splits, target)
    assert saved_path == target
    assert target.is_file()

    loaded = load_splits(target)
    assert loaded == {"train": [1, 3, 5], "val": [2], "calib": [4, 6]}
    for split_ids in loaded.values():
        assert all(type(engine_id) is int for engine_id in split_ids)


def test_get_splits_creates_then_loads_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("aeroguard.data.DATA_PROCESSED", tmp_path)
    expected_path = tmp_path / "splits_fd001.json"
    assert not expected_path.exists()

    created = get_splits("FD001")
    assert expected_path.is_file()
    assert created == split_engines(range(1, EXPECTED_ROWS["FD001"]["train_engines"] + 1))

    def fail_if_called(*args: object, **kwargs: object) -> pd.DataFrame:
        raise AssertionError("load_raw should not be called when splits JSON already exists")

    monkeypatch.setattr("aeroguard.data.load_raw", fail_if_called)
    reloaded = get_splits("FD001")
    assert reloaded == created


def test_filter_engines_returns_only_requested_ids() -> None:
    toy = pd.DataFrame(
        {
            "engine_id": [1, 1, 2, 3, 3, 3, 4],
            "cycle": [1, 2, 1, 1, 2, 3, 1],
            "sensor_2": [10.0, 11.0, 20.0, 30.0, 31.0, 32.0, 40.0],
        }
    )

    filtered = filter_engines(toy, [3, 1])
    assert set(filtered["engine_id"].unique()) == {1, 3}
    assert len(filtered) == 5
    assert list(filtered.index) == list(range(5))
    assert filtered["sensor_2"].tolist() == [10.0, 11.0, 30.0, 31.0, 32.0]

    filtered.loc[0, "sensor_2"] = -999.0
    assert toy.loc[0, "sensor_2"] == 10.0

    empty = filter_engines(toy, [])
    assert len(empty) == 0
    assert list(empty.columns) == list(toy.columns)

    fd001_train = load_raw("FD001", "train")
    fd001_splits = get_splits("FD001")
    val_df = filter_engines(fd001_train, fd001_splits["val"])
    assert set(val_df["engine_id"].unique()) == set(fd001_splits["val"])
    assert len(val_df) == fd001_train["engine_id"].isin(fd001_splits["val"]).sum()


def test_split_and_filter_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        split_engines([])
    with pytest.raises(ValueError):
        split_engines([1, 2, 3], fractions=(0.7, 0.3))
    with pytest.raises(ValueError):
        split_engines([1, 2, 3], fractions=(0.8, 0.2, 0.1))
    with pytest.raises(ValueError):
        split_engines([1, 2, 3], fractions=(-0.1, 0.6, 0.5))

    with pytest.raises(ValueError):
        save_splits({"train": [1], "val": [1], "calib": [2]}, tmp_path / "overlap.json")
    with pytest.raises(ValueError):
        save_splits({"train": [1, 1], "val": [2], "calib": [3]}, tmp_path / "dup.json")
    with pytest.raises(ValueError):
        save_splits({"train": [1], "val": [2]}, tmp_path / "missing_key.json")

    with pytest.raises(KeyError):
        filter_engines(pd.DataFrame({"cycle": [1, 2]}), [1])

    with pytest.raises(ValueError):
        get_splits("FD999")
