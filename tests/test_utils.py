import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from aeroguard import utils


def test_save_and_load_json_roundtrip_with_numpy_and_path(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "payload.json"
    payload = {
        "int_val": np.int64(7),
        "float_val": np.float32(3.25),
        "bool_val": np.bool_(True),
        "array_val": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "path_val": tmp_path / "artifact.pt",
        "tuple_val": (np.float64(0.5), "ok"),
        np.int64(1): "numpy_key",
    }

    written_path = utils.save_json(payload, target)
    assert written_path == target
    assert target.is_file()

    loaded = utils.load_json(target)
    assert loaded["int_val"] == 7
    assert type(loaded["int_val"]) is int
    assert loaded["float_val"] == pytest.approx(3.25)
    assert loaded["bool_val"] is True
    assert loaded["array_val"] == [[1, 2], [3, 4]]
    assert loaded["path_val"] == str(tmp_path / "artifact.pt")
    assert loaded["tuple_val"] == [0.5, "ok"]
    assert loaded["1"] == "numpy_key"


def test_update_json_creates_and_merges(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "meta.json"

    first = utils.update_json(target, {"a": 1, "b": np.int64(2)})
    assert first == {"a": 1, "b": 2}
    assert utils.load_json(target) == {"a": 1, "b": 2}

    second = utils.update_json(target, {"b": 20, "c": np.float64(3.5)})
    assert second == {"a": 1, "b": 20, "c": 3.5}
    assert utils.load_json(target) == {"a": 1, "b": 20, "c": 3.5}


def test_update_json_rejects_non_object_file(tmp_path: Path) -> None:
    target = tmp_path / "list.json"
    utils.save_json([1, 2, 3], target)
    with pytest.raises(TypeError):
        utils.update_json(target, {"a": 1})


def test_set_seed_reproducibility() -> None:
    utils.set_seed(123)
    py_a = random.random()
    np_a = float(np.random.rand())
    torch_a = torch.rand(1)

    utils.set_seed(123)
    py_b = random.random()
    np_b = float(np.random.rand())
    torch_b = torch.rand(1)

    assert py_a == py_b
    assert np_a == np_b
    assert torch.equal(torch_a, torch_b)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_get_device_respects_env_and_prefer_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROGUARD_DEVICE", "cpu")
    assert utils.get_device(prefer_gpu=True) == torch.device("cpu")

    monkeypatch.delenv("AEROGUARD_DEVICE", raising=False)
    assert utils.get_device(prefer_gpu=False) == torch.device("cpu")
    expected = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert utils.get_device(prefer_gpu=True) == expected


def test_round_floats_recursive() -> None:
    data = {
        "a": 1.23456,
        "b": [np.float32(2.34567), {"c": (np.float64(3.14159), True, 5, "x")}],
        "arr": np.array([0.11111, 0.99999]),
        "nan_val": float("nan"),
    }
    rounded = utils.round_floats(data, ndigits=3)
    assert rounded["a"] == 1.235
    assert rounded["b"][0] == pytest.approx(2.346, abs=1e-3)
    assert rounded["b"][1]["c"] == (3.142, True, 5, "x")
    assert rounded["arr"] == [0.111, 1.0]
    assert math.isnan(rounded["nan_val"])


def test_timestamp_and_ensure_dir(tmp_path: Path) -> None:
    ts = utils.timestamp()
    parsed = datetime.fromisoformat(ts)
    assert parsed.tzinfo is not None

    nested = tmp_path / "a" / "b"
    returned = utils.ensure_dir(nested)
    assert returned == nested
    assert nested.is_dir()
