"""Shared utility helpers for seeding, compute device selection, JSON I/O, and formatting.

Used across data preparation, training, evaluation, and artifact generation scripts
to ensure deterministic runs and consistent JSON serialization.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution.

    Args:
        seed: Integer random seed to apply across all generators.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.debug("Global random seed set to %d", seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return the PyTorch compute device while respecting ``AEROGUARD_DEVICE=cpu``.

    Args:
        prefer_gpu: Whether to select CUDA when available and not overridden.

    Returns:
        Selected ``torch.device`` (``cuda`` or ``cpu``).
    """
    if os.environ.get("AEROGUARD_DEVICE", "").strip().lower() == "cpu":
        logger.debug("AEROGUARD_DEVICE=cpu override active; using CPU.")
        return torch.device("cpu")
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and missing parents) if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        Resolved ``Path`` object for the directory.
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy types, tuples, and Paths into JSON-safe objects."""
    if isinstance(obj, dict):
        converted: dict[Any, Any] = {}
        for key, value in obj.items():
            if isinstance(key, np.integer):
                clean_key: Any = int(key)
            elif isinstance(key, np.floating):
                clean_key = float(key)
            elif isinstance(key, (np.bool_, Path)):
                clean_key = str(key) if isinstance(key, Path) else bool(key)
            else:
                clean_key = key
            converted[clean_key] = _to_jsonable(value)
        return converted
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj: Any, path: str | Path) -> Path:
    """Serialize an object to formatted JSON, converting NumPy and Path values.

    Args:
        obj: Python object (dict, list, scalar, or NumPy/Path container) to write.
        path: Destination JSON file path; missing parent directories are created.

    Returns:
        Destination ``Path`` written to disk.
    """
    target = Path(path)
    ensure_dir(target.parent)
    payload = _to_jsonable(obj)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return target


def load_json(path: str | Path) -> Any:
    """Load and parse a UTF-8 JSON file.

    Args:
        path: Path to an existing JSON file.

    Returns:
        Parsed Python object from the JSON file.
    """
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def update_json(path: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Load an existing JSON object (or start empty), merge updates, and save.

    Args:
        path: Target JSON file path. Created if it does not yet exist.
        updates: Key-value mapping to merge into the top-level JSON object.

    Returns:
        Merged dictionary written to ``path``.

    Raises:
        TypeError: If an existing file at ``path`` does not contain a JSON object.
    """
    target = Path(path)
    if target.exists():
        existing = load_json(target)
        if not isinstance(existing, dict):
            raise TypeError(
                f"Expected a JSON object in {target}, got {type(existing).__name__}."
            )
    else:
        existing = {}
    merged = _to_jsonable({**existing, **updates})
    save_json(merged, target)
    return merged


def round_floats(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floating-point values inside nested containers.

    Args:
        obj: Value or nested container (dict, list, tuple, NumPy array/scalar).
        ndigits: Number of decimal places to round finite floats to.

    Returns:
        Copy of ``obj`` with finite floating-point numbers rounded to ``ndigits``.
    """
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return round(val, ndigits) if math.isfinite(val) else val
    if isinstance(obj, dict):
        return {key: round_floats(val, ndigits) for key, val in obj.items()}
    if isinstance(obj, list):
        return [round_floats(item, ndigits) for item in obj]
    if isinstance(obj, tuple):
        return tuple(round_floats(item, ndigits) for item in obj)
    if isinstance(obj, np.ndarray):
        return round_floats(obj.tolist(), ndigits)
    return obj


def timestamp() -> str:
    """Return the current UTC timestamp formatted as an ISO 8601 string.

    Returns:
        ISO 8601 UTC timestamp string with second precision.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")
