"""CLI pipeline to train and evaluate Mean and Ridge RUL baselines on FD001.

Builds the prepared dataset via :func:`aeroguard.datasets.build_standard_dataset`,
persists the train-fitted ``StandardScaler``, Ridge model, and model-bundle
``metadata.json`` under ``models/<subset>/``, evaluates both baselines on ``val``,
``test_last``, and ``test_all``, and writes ``reports/metrics/baselines_<subset>.json``.
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import logging
import platform
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib

from aeroguard.config import MODELS_DIR, RUL_CAP, SEED, SUBSETS, WINDOW
from aeroguard.datasets import build_standard_dataset
from aeroguard.evaluation import make_record, records_to_markdown, save_metrics
from aeroguard.models.baselines import MeanBaseline, fit_ridge
from aeroguard.utils import ensure_dir, set_seed, timestamp, update_json

logger = logging.getLogger(__name__)

_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "lightgbm",
    "torch",
)

__all__ = [
    "main",
    "parse_args",
    "run_baselines",
]


def _collect_library_versions() -> dict[str, str]:
    """Collect Python and key dependency versions from the active environment."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in _TRACKED_PACKAGES:
        key = pkg.replace("-", "_")
        try:
            versions[key] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[key] = "not-installed"
    return versions


def _evaluate_baselines(
    models: Sequence[tuple[str, Any, dict[str, Any]]],
    prepared: Any,
) -> list[dict[str, Any]]:
    """Evaluate baseline models on ``val``, ``test_last``, and ``test_all``."""
    eval_specs = (
        ("val", "val", False),
        ("test", "test_last", True),
        ("test_all", "test_all", True),
    )
    records: list[dict[str, Any]] = []
    for model_id, model, extra in models:
        for prepared_key, split_label, include_uncapped in eval_specs:
            split_data = prepared.splits[prepared_key]
            x_tab = prepared.tabular(prepared_key)
            y_true = split_data["y"]
            y_uncapped = split_data["y_uncapped"] if include_uncapped else None
            yhat = model.predict(x_tab)
            records.append(
                make_record(
                    model=model_id,
                    subset=prepared.subset,
                    split=split_label,
                    y=y_true,
                    yhat=yhat,
                    y_uncapped=y_uncapped,
                    **extra,
                )
            )
    return records


def run_baselines(
    subset: str = SUBSETS[0],
    model_dir: Path | None = None,
    metrics_name: str | None = None,
) -> dict[str, Any]:
    """Fit Mean and Ridge baselines, persist artifacts, and save evaluation metrics.

    Args:
        subset: C-MAPSS subset name (defaults to ``"FD001"``).
        model_dir: Optional directory for ``scaler.joblib``, ``ridge.joblib``, and
            ``metadata.json``. Defaults to ``MODELS_DIR / subset.lower()``.
        metrics_name: Optional stem for the metrics JSON under ``METRICS_DIR``.
            Defaults to ``f"baselines_{subset.lower()}"``.

    Returns:
        Dictionary containing the persisted metrics payload (``subset``,
        ``best_alpha``, ``records``, ``ridge_grid``) plus ``model_dir`` and
        ``metrics_path`` strings.
    """
    set_seed(SEED)
    prepared = build_standard_dataset(subset=subset, fit_on=subset)

    target_dir = ensure_dir(model_dir if model_dir is not None else MODELS_DIR / subset.lower())
    scaler_path = target_dir / "scaler.joblib"
    joblib.dump(prepared.scaler, scaler_path)
    logger.info("Saved scaler to %s", scaler_path)

    x_tab_train = prepared.tabular("train")
    y_train = prepared.splits["train"]["y"]
    x_tab_val = prepared.tabular("val")
    y_val = prepared.splits["val"]["y"]

    mean_model = MeanBaseline().fit(x_tab_train, y_train)
    ridge_model, ridge_grid = fit_ridge(x_tab_train, y_train, x_tab_val, y_val)

    ridge_path = target_dir / "ridge.joblib"
    joblib.dump(ridge_model, ridge_path)
    logger.info("Saved Ridge model to %s", ridge_path)

    metadata_path = target_dir / "metadata.json"
    split_sizes = {
        "train": int(len(prepared.splits["train"]["y"])),
        "val": int(len(prepared.splits["val"]["y"])),
        "calib": int(len(prepared.splits["calib"]["y"])),
        "test_last": int(len(prepared.splits["test"]["y"])),
        "test_all": int(len(prepared.splits["test_all"]["y"])),
    }
    engine_split_sizes = {
        "train": int(prepared.splits["train"]["meta"]["engine_id"].nunique()),
        "val": int(prepared.splits["val"]["meta"]["engine_id"].nunique()),
        "calib": int(prepared.splits["calib"]["meta"]["engine_id"].nunique()),
        "test": int(prepared.splits["test"]["meta"]["engine_id"].nunique()),
    }
    update_json(
        metadata_path,
        {
            "subset": subset,
            "features": list(prepared.features),
            "tabular_features": list(x_tab_train.columns),
            "window": WINDOW,
            "cap": RUL_CAP,
            "split_sizes": split_sizes,
            "engine_split_sizes": engine_split_sizes,
            "library_versions": _collect_library_versions(),
            "ridge_best_alpha": float(ridge_model.alpha),
            "timestamp": timestamp(),
        },
    )
    logger.info("Updated metadata at %s", metadata_path)

    records = _evaluate_baselines(
        models=(
            ("mean_baseline", mean_model, {}),
            ("ridge", ridge_model, {"alpha": float(ridge_model.alpha)}),
        ),
        prepared=prepared,
    )
    payload: dict[str, Any] = {
        "subset": subset,
        "best_alpha": float(ridge_model.alpha),
        "records": records,
        "ridge_grid": ridge_grid,
    }
    out_name = metrics_name if metrics_name is not None else f"baselines_{subset.lower()}"
    metrics_path = save_metrics(out_name, payload)

    return {
        **payload,
        "model_dir": str(target_dir),
        "metrics_path": str(metrics_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for baseline training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate Mean and Ridge RUL baselines (M0 and M1)."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to train and evaluate on (default: {SUBSETS[0]}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for baseline training, artifact persistence, and reporting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_baselines(subset=args.subset)

    table_md = records_to_markdown(
        result["records"],
        columns=[
            "model",
            "split",
            "n",
            "rmse",
            "mae",
            "rmse_uncapped",
            "nasa_score_sum",
            "nasa_score_mean",
            "late_rate",
        ],
        headers=[
            "Model",
            "Split",
            "N",
            "RMSE",
            "MAE",
            "RMSE (uncapped)",
            "NASA Sum",
            "NASA Mean",
            "Late Rate",
        ],
        pct_columns=("late_rate",),
    )
    grid_md = records_to_markdown(
        result["ridge_grid"],
        columns=["alpha", "train_rmse", "val_rmse", "val_mae"],
        headers=["Alpha", "Train RMSE", "Val RMSE", "Val MAE"],
    )

    print(f"Baselines results ({result['subset']}, Ridge best alpha={result['best_alpha']}):")
    print(table_md)
    print("\nRidge validation grid:")
    print(grid_md)
    print(f"\nSaved artifacts in: {result['model_dir']}")
    print(f"Saved metrics JSON: {result['metrics_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
