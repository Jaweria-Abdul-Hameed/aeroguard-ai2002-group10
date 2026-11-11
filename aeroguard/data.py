"""Dataset loading, RUL targets, and engine-level splitting for NASA C-MAPSS.

This module implements the raw file readers, piecewise-linear RUL target builders,
and engine-level train/val/calib split utilities specified in ``docs/SPEC.md``
§5, §6, and §13, feeding into preprocessing and windowing downstream.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from aeroguard.config import (
    DATA_PROCESSED,
    DATA_RAW,
    RAW_COLUMNS,
    RUL_CAP,
    SEED,
    SPLIT_FRACTIONS,
    SUBSETS,
)
from aeroguard.utils import load_json, save_json

logger = logging.getLogger(__name__)

_SPLIT_KEYS: tuple[str, ...] = ("train", "val", "calib")

__all__ = [
    "add_test_targets",
    "add_train_targets",
    "filter_engines",
    "get_splits",
    "load_raw",
    "load_splits",
    "load_test_rul",
    "save_splits",
    "split_engines",
]


def _validate_subset(subset: str) -> None:
    """Validate that ``subset`` is one of the configured C-MAPSS subsets."""
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset {subset!r}; expected one of {SUBSETS}.")


def _validate_target_inputs(df: pd.DataFrame, cap: int) -> None:
    """Validate required columns and target cap before computing RUL columns."""
    required = {"engine_id", "cycle"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"DataFrame is missing required columns: {sorted(missing)}")
    if cap < 0:
        raise ValueError(f"cap must be non-negative, got {cap}.")


def load_raw(subset: str, split: str) -> pd.DataFrame:
    """Load a raw C-MAPSS train or test text file into a sorted DataFrame.

    Args:
        subset: Dataset subset identifier (``"FD001"`` .. ``"FD004"``).
        split: Dataset split to load (``"train"`` or ``"test"``).

    Returns:
        DataFrame with ``RAW_COLUMNS``, integer ``engine_id`` and ``cycle``,
        sorted by ``(engine_id, cycle)`` with a clean 0-based RangeIndex.

    Raises:
        ValueError: If ``subset`` or ``split`` is invalid, or column count mismatches.
        FileNotFoundError: If the expected file is absent in ``DATA_RAW``.
    """
    _validate_subset(subset)
    if split not in ("train", "test"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'test'.")

    path = DATA_RAW / f"{split}_{subset}.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset file not found: {path}. "
            "Run `python scripts/download_data.py` to download and verify the data."
        )

    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(
            f"Expected {len(RAW_COLUMNS)} columns in {path}, got {df.shape[1]}."
        )

    df.columns = RAW_COLUMNS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)
    logger.debug("Loaded %s %s with shape %s", subset, split, df.shape)
    return df


def load_test_rul(subset: str) -> pd.Series:
    """Load true end-of-trajectory RUL values for a C-MAPSS test subset.

    Args:
        subset: Dataset subset identifier (``"FD001"`` .. ``"FD004"``).

    Returns:
        Integer ``pd.Series`` named ``"rul_last"`` indexed by ``engine_id`` ``1..N``.

    Raises:
        ValueError: If ``subset`` is invalid or the file does not have exactly 1 column.
        FileNotFoundError: If ``RUL_<subset>.txt`` is absent in ``DATA_RAW``.
    """
    _validate_subset(subset)

    path = DATA_RAW / f"RUL_{subset}.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Test RUL file not found: {path}. "
            "Run `python scripts/download_data.py` to download and verify the data."
        )

    raw = pd.read_csv(path, sep=r"\s+", header=None)
    if raw.shape[1] != 1:
        raise ValueError(f"Expected 1 column in {path}, got {raw.shape[1]}.")

    engine_index = pd.Index(range(1, len(raw) + 1), name="engine_id")
    rul_last = pd.Series(
        raw.iloc[:, 0].astype(int).to_numpy(),
        index=engine_index,
        name="rul_last",
        dtype=int,
    )
    logger.debug("Loaded test RUL for %s (%d engines)", subset, len(rul_last))
    return rul_last


def add_train_targets(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Add ``rul_raw`` and piecewise-linear capped ``rul`` columns for training engines.

    For each engine, ``rul_raw = max_cycle(engine) - cycle`` and
    ``rul = min(rul_raw, cap)``.

    Args:
        df: Input DataFrame containing ``engine_id`` and ``cycle`` columns.
        cap: Maximum capped RUL value (defaults to ``RUL_CAP``).

    Returns:
        Copy of ``df`` with integer ``rul_raw`` and ``rul`` columns added.

    Raises:
        KeyError: If ``engine_id`` or ``cycle`` is missing from ``df``.
        ValueError: If ``cap`` is negative.
    """
    _validate_target_inputs(df, cap)
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    rul_raw = (max_cycle - out["cycle"]).astype(int)
    out["rul_raw"] = rul_raw
    out["rul"] = rul_raw.clip(upper=cap).astype(int)
    return out


def add_test_targets(
    df: pd.DataFrame,
    rul_last: pd.Series,
    cap: int = RUL_CAP,
) -> pd.DataFrame:
    """Add ``rul_raw`` and capped ``rul`` columns for truncated test engines.

    For each engine, ``rul_raw = rul_last[engine] + (last_cycle(engine) - cycle)``
    and ``rul = min(rul_raw, cap)``.

    Args:
        df: Test DataFrame containing ``engine_id`` and ``cycle`` columns.
        rul_last: Series mapping ``engine_id`` to its true RUL at its last cycle.
        cap: Maximum capped RUL value (defaults to ``RUL_CAP``).

    Returns:
        Copy of ``df`` with integer ``rul_raw`` and ``rul`` columns added.

    Raises:
        KeyError: If required columns are missing or an ``engine_id`` lacks a RUL entry.
        ValueError: If ``cap`` is negative or ``rul_last`` index contains duplicates.
    """
    _validate_target_inputs(df, cap)
    if not rul_last.index.is_unique:
        raise ValueError("rul_last index must contain unique engine_id values.")

    missing_engines = set(df["engine_id"].unique()) - set(rul_last.index)
    if missing_engines:
        raise KeyError(
            f"Missing test RUL entries for engine_id(s): {sorted(missing_engines)}"
        )

    out = df.copy()
    last_cycle = out.groupby("engine_id")["cycle"].transform("max")
    engine_rul_last = out["engine_id"].map(rul_last)
    rul_raw = (engine_rul_last + (last_cycle - out["cycle"])).astype(int)
    out["rul_raw"] = rul_raw
    out["rul"] = rul_raw.clip(upper=cap).astype(int)
    return out


def _validate_splits_dict(splits: Mapping[str, Iterable[int]]) -> dict[str, list[int]]:
    """Validate split mapping schema, uniqueness, disjointness, and integer IDs."""
    if not isinstance(splits, Mapping):
        raise TypeError(f"splits must be a mapping, got {type(splits).__name__}.")
    if set(splits.keys()) != set(_SPLIT_KEYS):
        raise ValueError(
            f"splits keys must be exactly {_SPLIT_KEYS}, got {tuple(splits.keys())}."
        )

    normalized: dict[str, list[int]] = {}
    seen: set[int] = set()
    for key in _SPLIT_KEYS:
        values = splits[key]
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
            raise ValueError(f"splits[{key!r}] must be an iterable of integer engine ids.")
        ids = [int(engine_id) for engine_id in values]
        key_set = set(ids)
        if len(key_set) != len(ids):
            raise ValueError(f"splits[{key!r}] contains duplicate engine ids.")
        overlap = seen & key_set
        if overlap:
            raise ValueError(f"Engine ids overlap across splits: {sorted(overlap)}")
        seen.update(key_set)
        normalized[key] = ids
    return normalized


def split_engines(
    engine_ids: Iterable[int],
    fractions: Sequence[float] = SPLIT_FRACTIONS,
    seed: int = SEED,
) -> dict[str, list[int]]:
    """Split unique engine IDs into disjoint, sorted train/val/calib subsets.

    Args:
        engine_ids: Iterable of engine identifiers to partition.
        fractions: Three-element ``(train, val, calib)`` split proportions
            summing to ``1.0`` (defaults to ``SPLIT_FRACTIONS``).
        seed: Random seed for permuting sorted engine IDs (defaults to ``SEED``).

    Returns:
        Dictionary ``{"train": [...], "val": [...], "calib": [...]}`` where each
        value is a sorted list of unique Python ``int`` engine IDs.

    Raises:
        ValueError: If ``engine_ids`` is empty or ``fractions`` is invalid.
    """
    if len(fractions) != len(_SPLIT_KEYS):
        raise ValueError(
            f"fractions must have {len(_SPLIT_KEYS)} entries, got {len(fractions)}."
        )
    if any(frac < 0 for frac in fractions) or not math.isclose(
        sum(fractions), 1.0, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError(f"fractions must be non-negative and sum to 1.0, got {fractions!r}.")

    unique_ids = sorted({int(engine_id) for engine_id in engine_ids})
    if not unique_ids:
        raise ValueError("engine_ids must contain at least one engine id.")

    n_total = len(unique_ids)
    perm = np.random.default_rng(seed).permutation(unique_ids)
    n_train = round(fractions[0] * n_total)
    n_val = min(round(fractions[1] * n_total), n_total - n_train)

    return {
        "train": sorted(int(engine_id) for engine_id in perm[:n_train]),
        "val": sorted(int(engine_id) for engine_id in perm[n_train : n_train + n_val]),
        "calib": sorted(int(engine_id) for engine_id in perm[n_train + n_val :]),
    }


def save_splits(splits: Mapping[str, Iterable[int]], path: str | Path) -> Path:
    """Persist engine-level splits to a JSON file.

    Args:
        splits: Mapping with ``"train"``, ``"val"``, and ``"calib"`` engine ID lists.
        path: Output JSON file path.

    Returns:
        Path to the saved JSON file.

    Raises:
        TypeError: If ``splits`` is not a mapping.
        ValueError: If ``splits`` keys are invalid, contain duplicates, or overlap.
    """
    normalized = _validate_splits_dict(splits)
    return save_json(normalized, path)


def load_splits(path: str | Path) -> dict[str, list[int]]:
    """Load engine-level splits from a JSON file.

    Args:
        path: Path to an existing JSON splits file.

    Returns:
        Dictionary ``{"train": [...], "val": [...], "calib": [...]}`` of ``int`` lists.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TypeError: If the JSON root value is not a mapping.
        ValueError: If the loaded split schema or engine IDs are invalid.
    """
    loaded = load_json(path)
    return _validate_splits_dict(loaded)


def filter_engines(df: pd.DataFrame, ids: Iterable[int]) -> pd.DataFrame:
    """Filter a trajectory DataFrame to rows belonging to the specified engines.

    Args:
        df: Input DataFrame containing an ``engine_id`` column.
        ids: Iterable of integer engine IDs to retain.

    Returns:
        Copy of matching rows with a clean 0-based RangeIndex.

    Raises:
        KeyError: If ``engine_id`` is missing from ``df``.
    """
    if "engine_id" not in df.columns:
        raise KeyError("DataFrame is missing required column: 'engine_id'")
    id_set = {int(engine_id) for engine_id in ids}
    return df.loc[df["engine_id"].isin(id_set)].copy().reset_index(drop=True)


def get_splits(subset: str) -> dict[str, list[int]]:
    """Load persisted engine splits for a subset, or create and save them if absent.

    Args:
        subset: Dataset subset identifier (``"FD001"`` .. ``"FD004"``).

    Returns:
        Dictionary ``{"train": [...], "val": [...], "calib": [...]}`` with sorted
        integer training engine IDs.

    Raises:
        ValueError: If ``subset`` is invalid or an existing splits file is malformed.
        FileNotFoundError: If creating splits is required and the raw file is missing.
    """
    _validate_subset(subset)
    path = DATA_PROCESSED / f"splits_{subset.lower()}.json"
    if path.is_file():
        splits = load_splits(path)
        logger.debug("Loaded %s splits from %s", subset, path)
        return splits

    df_train = load_raw(subset, "train")
    splits = split_engines(df_train["engine_id"].unique(), fractions=SPLIT_FRACTIONS, seed=SEED)
    save_splits(splits, path)
    logger.info("Generated and saved %s splits to %s", subset, path)
    return splits
