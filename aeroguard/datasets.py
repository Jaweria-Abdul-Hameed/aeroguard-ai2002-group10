"""Prepared dataset assembly for AeroGuard sequence and tabular modeling.

This module builds standardized, windowed, and split-aligned datasets matching
``docs/SPEC.md`` §6, §7, and §13 so all baseline, LightGBM, CNN, calibration,
and evaluation workflows consume an identical ``PreparedData`` contract.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aeroguard.config import FEATURES_14, RUL_CAP, SUBSETS, WINDOW
from aeroguard.data import (
    add_test_targets,
    add_train_targets,
    filter_engines,
    get_splits,
    load_raw,
    load_test_rul,
)
from aeroguard.features import window_features
from aeroguard.preprocessing import apply_scaler, fit_scaler, make_windows

logger = logging.getLogger(__name__)

_SPLIT_KEYS: tuple[str, ...] = ("X", "y", "y_uncapped", "meta")

__all__ = [
    "PreparedData",
    "build_standard_dataset",
]


@dataclass
class PreparedData:
    """Container for prepared train/val/calib/test sequence splits and tabular caches.

    Attributes:
        subset: Target C-MAPSS subset represented by ``test`` and ``test_all``.
        fit_on: Training C-MAPSS subset providing ``train``, ``val``, and ``calib``
            splits and used to fit preprocessing scalers.
        features: Ordered list of feature names along the last axis of ``X``.
        scaler: Fitted preprocessing scaler (``StandardScaler`` on the standard track)
            or regime scaler bundle on the regime track.
        splits: Dictionary mapping split names (``"train"``, ``"val"``, ``"calib"``,
            ``"test"``, ``"test_all"``) to dictionaries with ``"X"``, ``"y"``,
            ``"y_uncapped"``, and ``"meta"``.
    """

    subset: str
    fit_on: str
    features: list[str]
    scaler: Any
    splits: dict[str, dict[str, Any]]
    _tabular_cache: dict[str, pd.DataFrame] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def tabular(self, split: str) -> pd.DataFrame:
        """Return cached tabular summary features for a prepared split.

        Args:
            split: Split name in ``self.splits`` (or ``"holdout"`` for ``val`` and
                ``calib`` concatenated).

        Returns:
            DataFrame of shape ``(N, 4 * len(self.features))`` produced by
            :func:`aeroguard.features.window_features`.

        Raises:
            KeyError: If ``split`` is not present in ``self.splits`` (and is not
                ``"holdout"``).
        """
        if split in self._tabular_cache:
            return self._tabular_cache[split]

        if split in self.splits:
            windows = self.splits[split]["X"]
        elif split == "holdout":
            windows = self.holdout()["X"]
        else:
            available = ", ".join(sorted(self.splits))
            raise KeyError(
                f"Unknown split {split!r}; expected one of {{{available}}} or 'holdout'."
            )

        tab_df = window_features(windows, self.features)
        self._tabular_cache[split] = tab_df
        return tab_df

    def holdout(self) -> dict[str, Any]:
        """Return ``val`` and ``calib`` splits concatenated in order.

        Returns:
            Dictionary with keys ``"X"``, ``"y"``, ``"y_uncapped"``, and ``"meta"``
            formed by concatenating ``self.splits["val"]`` followed by
            ``self.splits["calib"]`` with a clean 0-based ``RangeIndex`` on ``meta``.

        Raises:
            KeyError: If ``"val"`` or ``"calib"`` is missing from ``self.splits``.
        """
        missing = [name for name in ("val", "calib") if name not in self.splits]
        if missing:
            raise KeyError(f"Cannot build holdout split; missing {missing} in splits.")

        val_split = self.splits["val"]
        calib_split = self.splits["calib"]
        return {
            key: (
                pd.concat([val_split[key], calib_split[key]], ignore_index=True)
                if key == "meta"
                else np.concatenate([val_split[key], calib_split[key]], axis=0)
            )
            for key in _SPLIT_KEYS
        }


def _validate_subset_name(subset: str) -> None:
    """Validate that ``subset`` is one of the configured C-MAPSS subsets."""
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset {subset!r}; expected one of {SUBSETS}.")


def _build_split_dict(
    df: pd.DataFrame,
    features: list[str],
    last_only: bool = False,
) -> dict[str, Any]:
    """Build sequence windows, capped/uncapped targets, and metadata for one split."""
    ordered = df.sort_values(["engine_id", "cycle"], kind="mergesort").reset_index(drop=True)
    windows, y_capped, meta = make_windows(
        ordered,
        features,
        window=WINDOW,
        label_col="rul",
        last_only=last_only,
    )
    if ordered.empty:
        y_uncapped = np.empty((0,), dtype=np.float32)
    elif last_only:
        y_uncapped = (
            ordered.groupby("engine_id", sort=True)["rul_raw"]
            .last()
            .to_numpy(dtype=np.float32)
        )
    else:
        y_uncapped = ordered["rul_raw"].to_numpy(dtype=np.float32)

    return {
        "X": windows,
        "y": y_capped,
        "y_uncapped": y_uncapped,
        "meta": meta,
    }


def build_standard_dataset(
    subset: str = "FD001",
    fit_on: str = "FD001",
) -> PreparedData:
    """Build standardized, windowed splits for the single-scaler standard track.

    Training, validation, and calibration windows come from ``fit_on``'s training
    file using the persisted engine-level splits from :func:`aeroguard.data.get_splits`,
    while ``test`` (final cycle per engine) and ``test_all`` (all cycles) come
    from ``subset``'s test file and test RUL file. The ``StandardScaler`` is fitted
    strictly on ``fit_on`` train-split rows of ``FEATURES_14``.

    Args:
        subset: Target C-MAPSS subset for ``test`` and ``test_all`` splits
            (defaults to ``"FD001"``).
        fit_on: Training C-MAPSS subset for ``train``, ``val``, ``calib``, and
            scaler fitting (defaults to ``"FD001"``).

    Returns:
        :class:`PreparedData` containing ``subset``, ``fit_on``, ``features``,
        ``scaler``, and ``splits`` (``"train"``, ``"val"``, ``"calib"``,
        ``"test"``, ``"test_all"``).

    Raises:
        ValueError: If ``subset`` or ``fit_on`` is not a valid C-MAPSS subset.
        FileNotFoundError: If required raw dataset files are missing.
    """
    _validate_subset_name(subset)
    _validate_subset_name(fit_on)
    features = list(FEATURES_14)

    train_full_df = add_train_targets(load_raw(fit_on, "train"), cap=RUL_CAP)
    engine_splits = get_splits(fit_on)
    train_only_df = filter_engines(train_full_df, engine_splits["train"])
    scaler = fit_scaler(train_only_df, features)

    scaled_train_full = apply_scaler(train_full_df, scaler, features)
    splits: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "calib"):
        split_df = filter_engines(scaled_train_full, engine_splits[split_name])
        splits[split_name] = _build_split_dict(split_df, features, last_only=False)

    test_rul = load_test_rul(subset)
    test_full_df = add_test_targets(load_raw(subset, "test"), test_rul, cap=RUL_CAP)
    scaled_test_full = apply_scaler(test_full_df, scaler, features)
    splits["test"] = _build_split_dict(scaled_test_full, features, last_only=True)
    splits["test_all"] = _build_split_dict(scaled_test_full, features, last_only=False)

    logger.info(
        "Built standard dataset (subset=%s, fit_on=%s): %s",
        subset,
        fit_on,
        {name: split["X"].shape for name, split in splits.items()},
    )
    return PreparedData(
        subset=subset,
        fit_on=fit_on,
        features=features,
        scaler=scaler,
        splits=splits,
    )
