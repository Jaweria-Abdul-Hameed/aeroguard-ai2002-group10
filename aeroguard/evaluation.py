"""Evaluation record construction, metrics JSON I/O, and Markdown table helpers.

Provides uniform SPEC §12 metric record generation (rounded to 4 decimal places),
timestamped JSON persistence under ``reports/metrics/``, and GitHub-flavored
Markdown table formatting/saving under ``reports/tables/`` for all models and
summary pipelines.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from aeroguard.config import METRICS_DIR, QUANTILES, TABLES_DIR
from aeroguard.metrics import interval_metrics, pinball, point_metrics
from aeroguard.utils import ensure_dir, load_json, round_floats, save_json, timestamp

logger = logging.getLogger(__name__)

__all__ = [
    "load_metrics",
    "make_record",
    "records_to_markdown",
    "save_metrics",
    "save_table",
]


def _metrics_path(name: str) -> Path:
    """Resolve a metrics stem or filename to ``METRICS_DIR/<name>.json``."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Metrics name must not be empty.")
    stem = cleaned.removesuffix(".json")
    if not stem or "/" in stem or "\\" in stem or stem in {".", ".."}:
        raise ValueError(f"Invalid metrics name: {name!r}.")
    return METRICS_DIR / f"{stem}.json"


def _table_path(name: str) -> Path:
    """Resolve a table stem or filename to ``TABLES_DIR/<name>.md``."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Table name must not be empty.")
    stem = cleaned.removesuffix(".md")
    if not stem or "/" in stem or "\\" in stem or stem in {".", ".."}:
        raise ValueError(f"Invalid table name: {name!r}.")
    return TABLES_DIR / f"{stem}.md"


def _format_cell(value: Any, is_pct: bool) -> str:
    """Format a single Markdown table cell value."""
    if value is None:
        return "-"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        num = int(value)
        if is_pct:
            return f"{num * 100.0:.1f} %"
        return str(num)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return "-"
        if not math.isfinite(fval):
            return str(fval)
        if is_pct:
            pct = fval * 100.0
            if round(pct, 1) == 0.0:
                pct = 0.0
            return f"{pct:.1f} %"
        rounded = round_floats(fval)
        if rounded == 0.0:
            rounded = 0.0
        return str(rounded)
    text = str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")
    return text


def make_record(
    model: str,
    subset: str,
    split: str,
    y: ArrayLike,
    yhat: ArrayLike,
    lo: ArrayLike | None = None,
    hi: ArrayLike | None = None,
    Q: ArrayLike | None = None,  # noqa: N803
    y_uncapped: ArrayLike | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a uniform SPEC §12 metric record with floats rounded to 4 decimal places.

    Rates and coverages (such as ``late_rate`` and ``coverage``) are kept as
    fractions in ``[0, 1]`` and only formatted as percentages when displayed.

    Args:
        model: Model identifier (e.g., ``"cnn_quantile"``, ``"lgbm"``, ``"ridge"``).
        subset: Dataset subset name (e.g., ``"FD001"``, ``"FD002"``).
        split: Evaluation split name (e.g., ``"val"``, ``"test_last"``, ``"test_all"``).
        y: Primary ground-truth RUL values (capped RUL) of shape ``(N,)``.
        yhat: Point predictions (or median predictions) of shape ``(N,)``.
        lo: Optional lower prediction interval bounds of shape ``(N,)``.
        hi: Optional upper prediction interval bounds of shape ``(N,)``.
        Q: Optional predicted quantile matrix of shape ``(N, len(QUANTILES))`` for
            mean pinball loss computation.
        y_uncapped: Optional uncapped ground-truth RUL values of shape ``(N,)`` for
            computing ``rmse_uncapped``.
        **extra: Additional metadata or metric fields to attach to the record
            (e.g., ``variant="calibrated"``, ``seed=42``).

    Returns:
        Dictionary adhering to the SPEC §12 metric record schema, with all
        floating-point values rounded to 4 decimal places.

    Raises:
        ValueError: If only one of ``lo`` or ``hi`` is provided, or if metric
            inputs fail shape/non-empty validation.
    """
    if (lo is None) != (hi is None):
        raise ValueError("Both 'lo' and 'hi' must be provided together.")

    record: dict[str, Any] = {
        "model": str(model),
        "subset": str(subset),
        "split": str(split),
    }
    record.update(point_metrics(y, yhat, y_uncapped=y_uncapped))

    if lo is not None and hi is not None:
        record.update(interval_metrics(y, lo, hi))

    if Q is not None:
        record["pinball"] = pinball(y, Q, quantiles=QUANTILES)

    if extra:
        record.update(extra)

    rounded_record: dict[str, Any] = round_floats(record)
    logger.debug(
        "Built evaluation record for model=%s subset=%s split=%s (n=%s).",
        rounded_record["model"],
        rounded_record["subset"],
        rounded_record["split"],
        rounded_record["n"],
    )
    return rounded_record


def save_metrics(name: str, payload: Mapping[str, Any]) -> Path:
    """Persist a metrics payload to ``reports/metrics/<name>.json`` with timestamp.

    Args:
        name: Output filename stem (or ``<stem>.json``) under ``METRICS_DIR``.
        payload: Mapping containing metric records and metadata to serialize.

    Returns:
        Path to the saved JSON file.

    Raises:
        TypeError: If ``payload`` is not a mapping.
        ValueError: If ``name`` is empty or invalid.
    """
    if not isinstance(payload, Mapping):
        raise TypeError(f"payload must be a mapping, got {type(payload).__name__}.")

    out_path = _metrics_path(name)
    data = {**dict(payload), "created": timestamp()}
    save_json(data, out_path)
    logger.info("Saved metrics JSON to %s", out_path)
    return out_path


def load_metrics(name: str) -> dict[str, Any]:
    """Load a metrics JSON file from ``reports/metrics/<name>.json``.

    Args:
        name: Filename stem (or ``<stem>.json``) under ``METRICS_DIR``.

    Returns:
        Parsed JSON dictionary.

    Raises:
        FileNotFoundError: If the metrics JSON file does not exist.
        TypeError: If the JSON file does not contain a JSON object.
        ValueError: If ``name`` is empty or invalid.
    """
    in_path = _metrics_path(name)
    loaded = load_json(in_path)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object in {in_path}, got {type(loaded).__name__}.")
    return loaded


def records_to_markdown(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    headers: Sequence[str] | None = None,
    pct_columns: Collection[str] = (),
) -> str:
    """Format a sequence of metric records as a GitHub-flavored Markdown table.

    Fractional columns listed in ``pct_columns`` are multiplied by 100 and
    formatted as ``xx.x %``. Missing values (``None`` or ``NaN``) render as ``-``.

    Args:
        records: Sequence of row mappings to render.
        columns: Ordered column keys to extract from each record.
        headers: Optional display header names matching ``len(columns)``. Defaults
            to ``columns`` when ``None``.
        pct_columns: Column keys whose fractional values in ``[0, 1]`` should be
            formatted as percentages (``xx.x %``).

    Returns:
        GitHub-flavored Markdown table string with header row, separator row, and
        one data row per record.

    Raises:
        ValueError: If ``columns`` is empty or ``headers`` length differs from
            ``columns``.
    """
    col_list = list(columns)
    if not col_list:
        raise ValueError("columns must not be empty.")

    header_list = list(col_list) if headers is None else list(headers)
    if len(header_list) != len(col_list):
        raise ValueError(
            f"headers length ({len(header_list)}) must match columns length ({len(col_list)})."
        )

    pct_set = set(pct_columns)
    lines = [
        "| " + " | ".join(str(h) for h in header_list) + " |",
        "|" + "|".join("---" for _ in col_list) + "|",
    ]
    for record in records:
        cells = [_format_cell(record.get(col), col in pct_set) for col in col_list]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(name: str, markdown: str) -> Path:
    """Write a Markdown table string to ``reports/tables/<name>.md``.

    Args:
        name: Output filename stem (or ``<stem>.md``) under ``TABLES_DIR``.
        markdown: Rendered Markdown table content.

    Returns:
        Path to the saved Markdown file.

    Raises:
        ValueError: If ``name`` is empty or invalid.
    """
    out_path = _table_path(name)
    ensure_dir(out_path.parent)
    content = markdown.rstrip("\n") + "\n"
    out_path.write_text(content, encoding="utf-8")
    logger.info("Saved Markdown table to %s", out_path)
    return out_path
