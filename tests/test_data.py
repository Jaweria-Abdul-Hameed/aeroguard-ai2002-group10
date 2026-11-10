from pathlib import Path

import pandas as pd
import pytest

from aeroguard.config import EXPECTED_ROWS, RAW_COLUMNS, RUL_CAP
from aeroguard.data import add_test_targets, add_train_targets, load_raw, load_test_rul


def test_load_raw_fd001_train_and_test_contract() -> None:
    expected = EXPECTED_ROWS["FD001"]

    train_df = load_raw("FD001", "train")
    test_df = load_raw("FD001", "test")

    assert train_df.shape == (expected["train"], len(RAW_COLUMNS))
    assert test_df.shape == (expected["test"], len(RAW_COLUMNS))
    assert list(train_df.columns) == RAW_COLUMNS
    assert list(test_df.columns) == RAW_COLUMNS
    assert train_df["engine_id"].nunique() == expected["train_engines"]
    assert test_df["engine_id"].nunique() == expected["test_engines"]
    assert not train_df.isna().any().any()
    assert not test_df.isna().any().any()
    assert pd.api.types.is_integer_dtype(train_df["engine_id"])
    assert pd.api.types.is_integer_dtype(train_df["cycle"])

    for df in (train_df, test_df):
        for _, grp in df.groupby("engine_id", sort=False):
            cycles = grp["cycle"].to_numpy()
            assert cycles[0] == 1
            assert (cycles == range(1, len(cycles) + 1)).all()


def test_fd001_train_lifetimes_and_targets() -> None:
    train_df = load_raw("FD001", "train")
    labeled = add_train_targets(train_df)

    assert "rul_raw" not in train_df.columns
    assert "rul" not in train_df.columns
    assert pd.api.types.is_integer_dtype(labeled["rul_raw"])
    assert pd.api.types.is_integer_dtype(labeled["rul"])

    lifetimes = labeled.groupby("engine_id")["cycle"].max()
    assert int(lifetimes.min()) == 128
    assert int(lifetimes.max()) == 362

    last_rows = labeled.sort_values("cycle").groupby("engine_id").tail(1)
    assert (last_rows["rul_raw"] == 0).all()
    assert (last_rows["rul"] == 0).all()
    assert int(labeled["rul"].max()) <= RUL_CAP
    assert int(labeled["rul"].min()) == 0


def test_load_test_rul_fd001() -> None:
    rul_last = load_test_rul("FD001")
    expected_engines = EXPECTED_ROWS["FD001"]["test_engines"]

    assert isinstance(rul_last, pd.Series)
    assert rul_last.name == "rul_last"
    assert rul_last.index.name == "engine_id"
    assert len(rul_last) == expected_engines
    assert list(rul_last.index) == list(range(1, expected_engines + 1))
    assert pd.api.types.is_integer_dtype(rul_last)
    assert not rul_last.isna().any()


def test_add_train_targets_toy_three_engines() -> None:
    # Engine 1: 3 cycles (max=3 -> raw 2,1,0; cap=2 -> 2,1,0)
    # Engine 2: 5 cycles (max=5 -> raw 4,3,2,1,0; cap=2 -> 2,2,2,1,0)
    # Engine 3: 1 cycle  (max=1 -> raw 0; cap=2 -> 0)
    toy = pd.DataFrame(
        {
            "engine_id": [2, 1, 2, 1, 2, 3, 2, 1, 2],
            "cycle": [5, 2, 1, 1, 3, 1, 4, 3, 2],
            "sensor_2": [10.0] * 9,
        }
    )
    out = add_train_targets(toy, cap=2)

    expected_raw = [0, 1, 4, 2, 2, 0, 1, 0, 3]
    expected_cap = [0, 1, 2, 2, 2, 0, 1, 0, 2]
    assert out["rul_raw"].tolist() == expected_raw
    assert out["rul"].tolist() == expected_cap
    assert pd.api.types.is_integer_dtype(out["rul_raw"])
    assert pd.api.types.is_integer_dtype(out["rul"])


def test_add_test_targets_toy_alignment() -> None:
    toy = pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
        }
    )
    rul_last = pd.Series([10, 150], index=pd.Index([1, 2], name="engine_id"), name="rul_last")

    out = add_test_targets(toy, rul_last, cap=RUL_CAP)

    # Engine 1 (last_cycle=3, rul_last=10): raw=[12, 11, 10], capped=[12, 11, 10]
    # Engine 2 (last_cycle=2, rul_last=150): raw=[151, 150], capped=[125, 125]
    assert out["rul_raw"].tolist() == [12, 11, 10, 151, 150]
    assert out["rul"].tolist() == [12, 11, 10, RUL_CAP, RUL_CAP]
    last_rows = out.groupby("engine_id").tail(1)
    assert last_rows["rul_raw"].tolist() == [10, 150]
    assert pd.api.types.is_integer_dtype(out["rul_raw"])
    assert pd.api.types.is_integer_dtype(out["rul"])


def test_add_test_targets_fd001_real_alignment() -> None:
    test_df = load_raw("FD001", "test")
    rul_last = load_test_rul("FD001")
    labeled = add_test_targets(test_df, rul_last)

    last_rows = labeled.groupby("engine_id").tail(1).set_index("engine_id")
    assert (last_rows["rul_raw"] == rul_last).all()
    assert (last_rows["rul"] == rul_last.clip(upper=RUL_CAP)).all()
    assert int(labeled["rul"].max()) <= RUL_CAP


def test_load_and_target_validation_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        load_raw("FD999", "train")
    with pytest.raises(ValueError):
        load_raw("FD001", "val")
    with pytest.raises(ValueError):
        load_test_rul("FD999")

    monkeypatch.setattr("aeroguard.data.DATA_RAW", tmp_path)
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_raw("FD001", "train")
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_test_rul("FD001")

    toy = pd.DataFrame({"engine_id": [1, 2], "cycle": [1, 1]})
    incomplete_rul = pd.Series([5], index=[1], name="rul_last")
    with pytest.raises(KeyError, match="2"):
        add_test_targets(toy, incomplete_rul)
