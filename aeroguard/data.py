"""Dataset loading and Remaining Useful Life (RUL) target computation for NASA C-MAPSS.

This module implements the raw file readers and piecewise-linear RUL target builders
specified in ``docs/SPEC.md`` §5 and §13, feeding into engine-level splitting,
preprocessing, and windowing downstream.
"""

from __future__ import annotations

import logging

import pandas as pd

from aeroguard.config import DATA_RAW, RAW_COLUMNS, RUL_CAP, SUBSETS

logger = logging.getLogger(__name__)

__all__ = [
    "add_test_targets",
    "add_train_targets",
    "load_raw",
    "load_test_rul",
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
