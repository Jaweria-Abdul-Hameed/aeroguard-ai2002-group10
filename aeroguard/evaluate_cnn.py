"""CLI pipeline to evaluate the deployed quantile 1D-CNN and generate figures.

Loads the selected ``QuantileCNN`` checkpoint (``models/<subset>/cnn.pt``),
evaluates uncalibrated point and interval performance on ``val``, ``calib``,
``test`` (``test_last``), and ``test_all`` via :mod:`aeroguard.evaluation`,
persists ``reports/metrics/cnn_<subset>.json`` and per-window ``test_last``
predictions ``reports/metrics/cnn_test_predictions_<subset>.csv``, and renders
the three evaluation figures under ``reports/figures/``.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import aeroguard.evaluation as evaluation  # noqa: E402
from aeroguard.config import (  # noqa: E402
    FIG_DPI,
    FIGURES_DIR,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    MODELS_DIR,
    QUANTILES,
    SUBSETS,
)
from aeroguard.datasets import build_standard_dataset  # noqa: E402
from aeroguard.evaluation import make_record, records_to_markdown, save_metrics  # noqa: E402
from aeroguard.models.cnn import QuantileCNN, load_cnn, predict_quantiles  # noqa: E402
from aeroguard.plotting import (  # noqa: E402
    plot_engine_trajectory,
    plot_error_hist,
    plot_pred_vs_true,
)
from aeroguard.utils import ensure_dir, round_floats, save_json, timestamp  # noqa: E402

logger = logging.getLogger(__name__)

_EVAL_SPLITS: tuple[tuple[str, str, bool], ...] = (
    ("val", "val", False),
    ("calib", "calib", False),
    ("test", "test_last", True),
    ("test_all", "test_all", True),
)
_N_TRAJECTORY_ENGINES: int = 4

__all__ = [
    "main",
    "parse_args",
    "plot_holdout_trajectories",
    "run_evaluate_cnn",
]


def _quantile_col(q: float) -> str:
    """Format a quantile level (e.g. ``0.05``) as a CSV column name (``q05``)."""
    return f"q{round(float(q) * 100):02d}"


def _validate_quantile_checkpoint(
    model: Any,
    config: dict[str, Any],
    n_features: int,
    checkpoint_path: Path,
) -> None:
    """Validate that a loaded CNN checkpoint matches the quantile evaluation setup."""
    if not isinstance(model, QuantileCNN):
        raise ValueError(
            f"Expected a QuantileCNN checkpoint at {checkpoint_path}, got {type(model).__name__}."
        )
    if model.n_features != n_features:
        raise ValueError(
            f"Checkpoint n_features ({model.n_features}) does not match dataset ({n_features})."
        )
    if model.n_quantiles != len(QUANTILES):
        raise ValueError(
            f"Checkpoint n_quantiles ({model.n_quantiles}) does not match "
            f"len(QUANTILES) ({len(QUANTILES)})."
        )
    cfg_quantiles = config.get("quantiles")
    if cfg_quantiles is not None:
        if len(cfg_quantiles) != len(QUANTILES) or not np.allclose(
            np.asarray(cfg_quantiles, dtype=float),
            np.asarray(QUANTILES, dtype=float),
            atol=1e-6,
        ):
            raise ValueError(
                f"Checkpoint quantiles {cfg_quantiles} do not match "
                f"configured QUANTILES {QUANTILES}."
            )


def _build_test_predictions_frame(
    test_split: dict[str, Any],
    q_preds: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
) -> pd.DataFrame:
    """Assemble per-window ``test_last`` predictions for CSV export."""
    meta = test_split["meta"]
    y_capped = np.asarray(test_split["y"], dtype=float)
    y_uncapped = np.asarray(test_split["y_uncapped"], dtype=float)
    expected_shape = (len(meta), len(quantiles))
    if q_preds.shape != expected_shape:
        raise ValueError(
            f"Quantile predictions shape {q_preds.shape} does not match expected {expected_shape}."
        )

    data: dict[str, Any] = {
        "engine_id": meta["engine_id"].to_numpy(dtype=int),
        "cycle": meta["cycle"].to_numpy(dtype=int),
        "y": y_capped,
        "y_uncapped": y_uncapped,
    }
    for col_idx, q in enumerate(quantiles):
        data[_quantile_col(q)] = np.asarray(q_preds[:, col_idx], dtype=float)
    return pd.DataFrame(data)


def _build_holdout_trajectory_frame(
    prepared: Any,
    split_predictions: dict[str, np.ndarray],
    lo_idx: int,
    hi_idx: int,
) -> pd.DataFrame:
    """Combine ``val`` and ``calib`` predictions into one per-cycle holdout DataFrame."""
    frames: list[pd.DataFrame] = []
    for split_name in ("val", "calib"):
        split_data = prepared.splits[split_name]
        q_preds = split_predictions[split_name]
        meta_df = split_data["meta"][["engine_id", "cycle"]].copy()
        meta_df["engine_id"] = meta_df["engine_id"].astype(int)
        meta_df["cycle"] = meta_df["cycle"].astype(int)
        meta_df["split"] = split_name
        meta_df["y"] = np.asarray(split_data["y"], dtype=float)
        meta_df["q50"] = np.asarray(q_preds[:, MEDIAN_INDEX], dtype=float)
        meta_df["q10"] = np.asarray(q_preds[:, lo_idx], dtype=float)
        meta_df["q90"] = np.asarray(q_preds[:, hi_idx], dtype=float)
        frames.append(meta_df)
    return pd.concat(frames, ignore_index=True)


def plot_holdout_trajectories(
    holdout_df: pd.DataFrame,
    path: str | Path,
    subset: str = SUBSETS[0],
) -> tuple[Path, list[int]]:
    """Plot a 2x2 grid of full-life RUL trajectories for four holdout engines.

    Selects up to four holdout engines deterministically across the sorted
    engine lifetime distribution so short-, medium-, and long-lived engines are
    represented. Each panel shows true capped RUL, median ``q50``, raw
    ``[q10, q90]`` band, and maintenance action thresholds via
    :func:`aeroguard.plotting.plot_engine_trajectory`.

    Args:
        holdout_df: Per-cycle holdout DataFrame containing ``engine_id``,
            ``cycle``, ``split``, ``y``, ``q50``, ``q10``, and ``q90``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.

    Returns:
        Tuple ``(saved_path, selected_engine_ids)``.

    Raises:
        ValueError: If ``holdout_df`` is empty.
    """
    if holdout_df.empty:
        raise ValueError("holdout_df must not be empty.")

    engine_summary = (
        holdout_df.groupby(["engine_id", "split"], sort=True)["cycle"]
        .max()
        .reset_index(name="lifetime")
        .sort_values(["lifetime", "engine_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    n_select = min(_N_TRAJECTORY_ENGINES, len(engine_summary))
    indices = np.linspace(0, len(engine_summary) - 1, n_select, dtype=int)
    selected = engine_summary.iloc[indices]
    selected_ids = [int(eid) for eid in selected["engine_id"].tolist()]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    flat_axes = list(axes.ravel())

    for ax, row in zip(flat_axes, selected.itertuples(index=False), strict=False):
        eid = int(row.engine_id)
        eng_df = holdout_df[holdout_df["engine_id"] == eid].sort_values("cycle", kind="mergesort")
        plot_engine_trajectory(
            ax,
            cycles=eng_df["cycle"].to_numpy(dtype=float),
            true_rul=eng_df["y"].to_numpy(dtype=float),
            q50=eng_df["q50"].to_numpy(dtype=float),
            lo=eng_df["q10"].to_numpy(dtype=float),
            hi=eng_df["q90"].to_numpy(dtype=float),
        )
        ax.set_title(
            f"Holdout Engine {eid} ({row.split}, {int(row.lifetime)} cycles)",
            fontsize=10.5,
        )

    for ax in flat_axes[len(selected_ids) :]:
        ax.set_visible(False)

    fig.suptitle(
        f"Quantile 1D-CNN Full-Life Trajectories on Holdout Engines "
        f"({subset}, raw [q10, q90])",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    target = Path(path)
    ensure_dir(target.parent)
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.info("Saved CNN holdout trajectories figure to %s", target)
    return target, selected_ids


def run_evaluate_cnn(
    subset: str = SUBSETS[0],
    checkpoint_path: str | Path | None = None,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the trained quantile 1D-CNN on val, calib, test_last, and test_all.

    Args:
        subset: C-MAPSS subset name (defaults to ``SUBSETS[0]`` / ``"FD001"``).
        checkpoint_path: Optional path to ``cnn.pt``. Defaults to
            ``MODELS_DIR / subset.lower() / "cnn.pt"``.
        metrics_dir: Optional output directory for ``cnn_<subset>.json`` and
            ``cnn_test_predictions_<subset>.csv``. Defaults to ``METRICS_DIR``.
        figures_dir: Optional output directory for the three evaluation PNGs.
            Defaults to ``FIGURES_DIR``.

    Returns:
        Dictionary containing evaluation metadata, metric ``records``,
        ``selected_holdout_engines``, output artifact paths, and
        ``elapsed_seconds``.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If the checkpoint structure or quantile grid does not match
            ``QuantileCNN`` and ``QUANTILES``.
    """
    t0 = time.perf_counter()
    sub_lower = subset.lower()
    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else MODELS_DIR / sub_lower / "cnn.pt"
    )
    model, ckpt_config = load_cnn(ckpt_path)

    prepared = build_standard_dataset(subset=subset, fit_on=subset)
    _validate_quantile_checkpoint(
        model=model,
        config=ckpt_config,
        n_features=len(prepared.features),
        checkpoint_path=ckpt_path,
    )

    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)

    records: list[dict[str, Any]] = []
    split_predictions: dict[str, np.ndarray] = {}

    for prepared_key, split_label, include_uncapped in _EVAL_SPLITS:
        split_data = prepared.splits[prepared_key]
        q_preds = predict_quantiles(model, split_data["X"])
        split_predictions[prepared_key] = q_preds

        yhat = q_preds[:, MEDIAN_INDEX]
        lo = q_preds[:, lo_idx]
        hi = q_preds[:, hi_idx]
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None

        records.append(
            make_record(
                model="cnn_quantile",
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=yhat,
                lo=lo,
                hi=hi,
                Q=q_preds,
                y_uncapped=y_uncapped,
            )
        )

    payload: dict[str, Any] = {
        "subset": subset,
        "model": "cnn_quantile",
        "quantiles": [float(q) for q in QUANTILES],
        "records": records,
    }
    if "seed" in ckpt_config:
        payload["seed"] = int(ckpt_config["seed"])
    if "best_epoch" in ckpt_config:
        payload["best_epoch"] = int(ckpt_config["best_epoch"])
    if "val_loss" in ckpt_config:
        payload["val_loss"] = round_floats(float(ckpt_config["val_loss"]))

    metrics_stem = f"cnn_{sub_lower}"
    if metrics_dir is None:
        target_metrics_dir = ensure_dir(evaluation.METRICS_DIR)
        metrics_path = save_metrics(metrics_stem, payload)
    else:
        target_metrics_dir = ensure_dir(metrics_dir)
        metrics_path = save_json(
            {**payload, "created": timestamp()},
            target_metrics_dir / f"{metrics_stem}.json",
        )
        logger.info("Saved metrics JSON to %s", metrics_path)

    test_split = prepared.splits["test"]
    test_q_preds = split_predictions["test"]
    test_preds_df = _build_test_predictions_frame(test_split, test_q_preds, QUANTILES)
    csv_path = target_metrics_dir / f"cnn_test_predictions_{sub_lower}.csv"
    test_preds_df.to_csv(csv_path, index=False)
    logger.info("Saved test_last predictions CSV (%d rows) to %s", len(test_preds_df), csv_path)

    target_figures_dir = ensure_dir(figures_dir if figures_dir is not None else FIGURES_DIR)
    test_last_rec = next(rec for rec in records if rec["split"] == "test_last")
    y_test_last = np.asarray(test_split["y"], dtype=float)
    q50_test_last = np.asarray(test_q_preds[:, MEDIAN_INDEX], dtype=float)
    q10_test_last = np.asarray(test_q_preds[:, lo_idx], dtype=float)
    q90_test_last = np.asarray(test_q_preds[:, hi_idx], dtype=float)

    pred_fig_path = plot_pred_vs_true(
        y_test_last,
        q50_test_last,
        title=(
            f"Quantile 1D-CNN Pred vs. True RUL ({subset} test_last)\n"
            f"RMSE={test_last_rec['rmse']:.2f}, "
            f"Raw [q10, q90] Cov={test_last_rec['coverage'] * 100:.1f}%"
        ),
        path=target_figures_dir / f"cnn_pred_vs_true_{sub_lower}.png",
        lo=q10_test_last,
        hi=q90_test_last,
    )
    logger.info("Saved CNN pred-vs-true figure to %s", pred_fig_path)

    hist_fig_path = plot_error_hist(
        q50_test_last - y_test_last,
        title=(
            f"Quantile 1D-CNN Error Distribution ({subset} test_last, "
            f"Late={test_last_rec['late_rate'] * 100:.1f}%)"
        ),
        path=target_figures_dir / f"cnn_error_hist_{sub_lower}.png",
    )
    logger.info("Saved CNN error histogram figure to %s", hist_fig_path)

    holdout_df = _build_holdout_trajectory_frame(prepared, split_predictions, lo_idx, hi_idx)
    traj_fig_path, selected_engines = plot_holdout_trajectories(
        holdout_df,
        path=target_figures_dir / f"cnn_engine_trajectories_{sub_lower}.png",
        subset=subset,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed CNN evaluation on %s in %.2f s (test_last RMSE=%.4f, coverage=%.4f)",
        subset,
        elapsed,
        test_last_rec["rmse"],
        test_last_rec["coverage"],
    )
    return {
        **payload,
        "selected_holdout_engines": selected_engines,
        "metrics_path": str(metrics_path),
        "predictions_csv_path": str(csv_path),
        "figure_paths": [
            str(pred_fig_path),
            str(hist_fig_path),
            str(traj_fig_path),
        ],
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for quantile CNN evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate the deployed Quantile 1D-CNN on val, calib, and test splits."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to evaluate on (default: {SUBSETS[0]}).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional override path to cnn.pt (default: models/<subset>/cnn.pt).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for quantile 1D-CNN evaluation and figure generation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_evaluate_cnn(subset=args.subset, checkpoint_path=args.checkpoint)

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
            "coverage",
            "mean_width",
            "pinball",
        ],
        headers=[
            "Model",
            "Split",
            "N",
            "RMSE (q50)",
            "MAE (q50)",
            "RMSE (uncapped)",
            "NASA Sum",
            "NASA Mean",
            "Late Rate",
            "Raw Coverage",
            "Mean Width",
            "Pinball",
        ],
        pct_columns=("late_rate", "coverage"),
    )

    seed_info = f", seed={result['seed']}" if "seed" in result else ""
    print(
        f"CNN evaluation results ({result['subset']}{seed_info}, "
        f"runtime={result['elapsed_seconds']:.2f} s):"
    )
    print(table_md)
    print(f"\nHoldout trajectory engines plotted: {result['selected_holdout_engines']}")
    print(f"Saved metrics JSON: {result['metrics_path']}")
    print(f"Saved test_last predictions CSV: {result['predictions_csv_path']}")
    for fig_path in result["figure_paths"]:
        print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
