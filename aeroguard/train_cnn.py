"""CLI pipeline to train quantile (M3) and MSE ablation (M3m) 1D-CNN models.

Builds the standardized sequence splits via
:func:`aeroguard.datasets.build_standard_dataset`, trains one CNN per requested
seed using :func:`aeroguard.models.cnn.train_cnn` with per-epoch logging,
selects the checkpoint with the lowest validation loss (never using the test
set for selection), persists the selected model checkpoint, ``metadata.json``
entry, per-seed training histories, per-seed ``test_last`` + aggregate metrics,
and the training-curve figure. Passing ``--no-save`` skips all disk writes.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import aeroguard.evaluation as evaluation  # noqa: E402
from aeroguard.config import (  # noqa: E402
    CNN_SEEDS,
    FIG_DPI,
    FIGURES_DIR,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    MODELS_DIR,
    QUANTILES,
    RUL_CAP,
    SUBSETS,
    WINDOW,
)
from aeroguard.datasets import build_standard_dataset  # noqa: E402
from aeroguard.evaluation import (  # noqa: E402
    make_record,
    records_to_markdown,
    save_metrics,
)
from aeroguard.metrics import coverage as compute_coverage  # noqa: E402
from aeroguard.metrics import point_metrics  # noqa: E402
from aeroguard.models.cnn import (  # noqa: E402
    PointCNN,
    load_cnn,
    predict_point,
    predict_quantiles,
    save_cnn,
    train_cnn,
)
from aeroguard.utils import (  # noqa: E402
    ensure_dir,
    load_json,
    round_floats,
    save_json,
    timestamp,
    update_json,
)

logger = logging.getLogger(__name__)

_QUANTILE_AGG_METRICS: tuple[str, ...] = (
    "rmse",
    "mae",
    "nasa_score_sum",
    "late_rate",
    "coverage",
)
_MSE_AGG_METRICS: tuple[str, ...] = (
    "rmse",
    "mae",
    "nasa_score_sum",
    "late_rate",
)
_STD_DDOF: int = 1
_COLOR_TRAIN = "#1976D2"
_COLOR_VAL = "#EF6C00"
_COLOR_BEST = "#2E7D32"

__all__ = [
    "main",
    "parse_args",
    "plot_training_curves",
    "run_train_cnn",
]


def _artifact_layout(
    subset: str,
    kind: str,
    model_dir: Path | None,
    metrics_dir: Path | None,
    figures_dir: Path | None,
) -> dict[str, Any]:
    """Resolve model, metrics, and figure paths for quantile vs. MSE CNN runs."""
    sub_lower = subset.lower()
    target_model_dir = ensure_dir(model_dir if model_dir is not None else MODELS_DIR / sub_lower)
    target_metrics_dir = ensure_dir(
        metrics_dir if metrics_dir is not None else evaluation.METRICS_DIR
    )
    target_figures_dir = ensure_dir(figures_dir if figures_dir is not None else FIGURES_DIR)

    if kind == "quantile":
        return {
            "model_dir": target_model_dir,
            "metrics_dir": target_metrics_dir,
            "figures_dir": target_figures_dir,
            "checkpoint_path": target_model_dir / "cnn.pt",
            "history_path": target_metrics_dir / f"cnn_history_{sub_lower}.json",
            "seeds_metrics_name": f"cnn_seeds_{sub_lower}",
            "figure_path": target_figures_dir / f"cnn_training_curves_{sub_lower}.png",
            "model_id": "cnn_quantile",
            "metadata_seed_key": "cnn_selected_seed",
        }
    return {
        "model_dir": target_model_dir,
        "metrics_dir": target_metrics_dir,
        "figures_dir": target_figures_dir,
        "checkpoint_path": target_model_dir / "cnn_mse.pt",
        "history_path": target_metrics_dir / f"cnn_mse_history_{sub_lower}.json",
        "seeds_metrics_name": f"cnn_mse_seeds_{sub_lower}",
        "eval_metrics_name": f"cnn_mse_{sub_lower}",
        "figure_path": target_figures_dir / f"cnn_mse_training_curves_{sub_lower}.png",
        "model_id": "cnn_mse",
        "metadata_seed_key": "cnn_mse_selected_seed",
    }


def _evaluate_mse_splits(
    model: PointCNN,
    prepared: Any,
    subset: str,
    model_id: str,
) -> list[dict[str, Any]]:
    """Evaluate the selected MSE CNN checkpoint on ``val``, ``test_last``, and ``test_all``."""
    eval_specs = (
        ("val", "val", False),
        ("test", "test_last", True),
        ("test_all", "test_all", True),
    )
    records: list[dict[str, Any]] = []
    for prepared_key, split_label, include_uncapped in eval_specs:
        split_data = prepared.splits[prepared_key]
        yhat = predict_point(model, split_data["X"])
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None
        records.append(
            make_record(
                model=model_id,
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=yhat,
                y_uncapped=y_uncapped,
            )
        )
    return records


def _aggregate_seed_metrics(
    raw_metrics: Sequence[Mapping[str, float]],
    metric_keys: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute mean and sample std (ddof=1 when n > 1) across per-seed metrics."""
    aggregate: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        vals = np.asarray([float(item[key]) for item in raw_metrics], dtype=float)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=_STD_DDOF)) if vals.size > 1 else 0.0
        aggregate[key] = {
            "mean": round_floats(mean_val),
            "std": round_floats(std_val),
        }
    return aggregate


def _evaluate_seed_test_last(
    seed_runs: Mapping[int, Mapping[str, Any]],
    seed_list: Sequence[int],
    prepared: Any,
    subset: str,
    kind: str,
    model_id: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Evaluate each trained seed on ``test_last`` (reported only, never for selection)."""
    test_split = prepared.splits["test"]
    x_test = test_split["X"]
    y_test = test_split["y"]
    y_test_uncapped = test_split["y_uncapped"]

    records: list[dict[str, Any]] = []
    raw_seed_metrics: list[dict[str, float]] = []

    if kind == "quantile":
        lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
        hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)
        for seed in seed_list:
            run = seed_runs[seed]
            q_preds = predict_quantiles(run["model"], x_test)
            yhat = q_preds[:, MEDIAN_INDEX]
            lo = q_preds[:, lo_idx]
            hi = q_preds[:, hi_idx]

            raw_pt = point_metrics(y_test, yhat, y_uncapped=y_test_uncapped)
            raw_cov = compute_coverage(y_test, lo, hi)
            raw_seed_metrics.append(
                {
                    "rmse": float(raw_pt["rmse"]),
                    "mae": float(raw_pt["mae"]),
                    "nasa_score_sum": float(raw_pt["nasa_score_sum"]),
                    "late_rate": float(raw_pt["late_rate"]),
                    "coverage": float(raw_cov),
                }
            )
            records.append(
                make_record(
                    model=model_id,
                    subset=subset,
                    split="test_last",
                    y=y_test,
                    yhat=yhat,
                    lo=lo,
                    hi=hi,
                    Q=q_preds,
                    y_uncapped=y_test_uncapped,
                    seed=int(seed),
                    best_epoch=int(run["best_epoch"]),
                    epochs_ran=int(run["epochs_ran"]),
                    val_loss=float(run["best_val_loss"]),
                    final_val_loss=float(run["final_val_loss"]),
                    device=str(run["device"]),
                )
            )
        aggregate = _aggregate_seed_metrics(raw_seed_metrics, _QUANTILE_AGG_METRICS)
    else:
        for seed in seed_list:
            run = seed_runs[seed]
            yhat = predict_point(run["model"], x_test)
            raw_pt = point_metrics(y_test, yhat, y_uncapped=y_test_uncapped)
            raw_seed_metrics.append(
                {
                    "rmse": float(raw_pt["rmse"]),
                    "mae": float(raw_pt["mae"]),
                    "nasa_score_sum": float(raw_pt["nasa_score_sum"]),
                    "late_rate": float(raw_pt["late_rate"]),
                }
            )
            records.append(
                make_record(
                    model=model_id,
                    subset=subset,
                    split="test_last",
                    y=y_test,
                    yhat=yhat,
                    y_uncapped=y_test_uncapped,
                    seed=int(seed),
                    best_epoch=int(run["best_epoch"]),
                    epochs_ran=int(run["epochs_ran"]),
                    val_loss=float(run["best_val_loss"]),
                    final_val_loss=float(run["final_val_loss"]),
                    device=str(run["device"]),
                )
            )
        aggregate = _aggregate_seed_metrics(raw_seed_metrics, _MSE_AGG_METRICS)

    return records, aggregate


def plot_training_curves(
    seed_runs: Mapping[int, Mapping[str, Any]],
    best_seed: int,
    path: str | Path,
    subset: str = SUBSETS[0],
    kind: str = "quantile",
) -> Path:
    """Plot train and validation loss vs. epoch for each trained CNN seed.

    Args:
        seed_runs: Mapping ``seed -> run_dict`` containing ``history`` with
            ``train_loss``, ``val_loss``, ``best_epoch``, and ``best_val_loss``.
        best_seed: Seed selected by lowest validation loss (highlighted in panel
            title).
        path: Destination PNG file path.
        subset: C-MAPSS subset name shown in the figure title.
        kind: CNN objective (``"quantile"`` or ``"mse"``) for axis labels.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.

    Raises:
        ValueError: If ``seed_runs`` is empty.
    """
    if not seed_runs:
        raise ValueError("seed_runs must not be empty.")

    seed_order = list(seed_runs.keys())
    n_seeds = len(seed_order)
    fig, axes = plt.subplots(
        1,
        n_seeds,
        figsize=(max(6.4, 4.7 * n_seeds), 4.8),
        sharey=True,
        squeeze=False,
    )
    axes_row = axes[0]

    kind_norm = str(kind).strip().lower()
    loss_name = "Pinball Loss" if kind_norm == "quantile" else "MSE Loss"
    kind_title = "Quantile" if kind_norm == "quantile" else "MSE"

    for idx, seed in enumerate(seed_order):
        ax = axes_row[idx]
        hist = seed_runs[seed]["history"]
        train_loss = np.asarray(hist["train_loss"], dtype=float)
        val_loss = np.asarray(hist["val_loss"], dtype=float)
        epochs = np.arange(1, train_loss.size + 1)
        best_ep = int(hist["best_epoch"])
        best_val = float(hist["best_val_loss"])

        ax.plot(
            epochs,
            train_loss,
            color=_COLOR_TRAIN,
            linestyle="--",
            linewidth=1.7,
            label="Train loss",
        )
        ax.plot(
            epochs,
            val_loss,
            color=_COLOR_VAL,
            linestyle="-",
            linewidth=2.0,
            label="Val loss",
        )
        ax.axvline(best_ep, color=_COLOR_BEST, linestyle=":", linewidth=1.4)
        ax.scatter(
            [best_ep],
            [best_val],
            color=_COLOR_BEST,
            s=45,
            zorder=5,
            label=f"Best val={best_val:.4f} (ep {best_ep})",
        )

        selected_suffix = " (Selected)" if seed == best_seed else ""
        ax.set_title(f"Seed {seed}{selected_suffix}", fontsize=10.5)
        ax.set_xlabel("Training Epoch (count)")
        if idx == 0:
            ax.set_ylabel(f"{loss_name} (scaled RUL / {RUL_CAP})")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle(
        f"1D-CNN ({kind_title}) Training & Validation Loss by Seed ({subset})",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    target = Path(path)
    ensure_dir(target.parent)
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.info("Saved CNN training curves figure to %s", target)
    return target


def run_train_cnn(
    subset: str = SUBSETS[0],
    kind: str = "quantile",
    seeds: Sequence[int] = CNN_SEEDS,
    max_epochs: int = 80,
    no_save: bool = False,
    device: str | torch.device | None = None,
    model_dir: Path | None = None,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Train CNN models across ``seeds`` on ``subset`` train/val splits.

    When ``no_save`` is ``False``, selects the seed with the lowest validation
    loss, saves its CPU checkpoint, updates ``metadata.json``, evaluates every
    seed on ``test_last`` for reporting (never used for selection), saves
    per-seed histories and aggregate seed metrics, and plots the training
    curves figure.

    Args:
        subset: C-MAPSS subset name (defaults to ``SUBSETS[0]`` / ``"FD001"``).
        kind: CNN objective, ``"quantile"`` (M3) or ``"mse"`` (M3m).
        seeds: Sequence of distinct integer random seeds to train.
        max_epochs: Maximum training epochs per seed (defaults to ``80``).
        no_save: When ``True``, skip writing checkpoints, figures, or metrics.
        device: Optional device override passed to :func:`train_cnn`.
        model_dir: Optional directory for saved checkpoints and ``metadata.json``.
        metrics_dir: Optional directory for saved history and seed metrics JSONs.
        figures_dir: Optional directory for the training-curves PNG figure.

    Returns:
        Dictionary containing training configuration, per-seed models and
        histories (``seed_runs``), ``best_seed``, ``elapsed_seconds``, and
        (when ``no_save=False``) ``records``, ``aggregate``, ``eval_records``
        (for ``kind="mse"``), and saved paths.

    Raises:
        ValueError: If ``seeds`` is empty, contains duplicates, ``kind`` is
            invalid, or ``max_epochs < 1``.
    """
    kind_norm = str(kind).strip().lower()
    if kind_norm not in ("quantile", "mse"):
        raise ValueError(f"Unsupported CNN kind {kind!r}; expected 'quantile' or 'mse'.")

    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError(f"seeds must not contain duplicates, got {seed_list}.")
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}.")

    t0 = time.perf_counter()
    prepared = build_standard_dataset(subset=subset, fit_on=subset)
    x_train = prepared.splits["train"]["X"]
    y_train = prepared.splits["train"]["y"]
    x_val = prepared.splits["val"]["X"]
    y_val = prepared.splits["val"]["y"]

    seed_runs: dict[int, dict[str, Any]] = {}
    for seed in seed_list:
        model, history = train_cnn(
            x_train,
            y_train,
            x_val,
            y_val,
            seed=seed,
            kind=kind_norm,
            max_epochs=max_epochs,
            device=device,
        )
        seed_runs[seed] = {
            "model": model,
            "history": history,
            "final_val_loss": float(history["val_loss"][-1]),
            "best_val_loss": float(history["best_val_loss"]),
            "best_epoch": int(history["best_epoch"]),
            "epochs_ran": int(history["epochs_ran"]),
            "device": str(history["device"]),
        }

    # Select solely by validation loss; never inspect test splits for model selection.
    best_seed = min(seed_list, key=lambda seed: seed_runs[seed]["best_val_loss"])

    records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []
    aggregate: dict[str, dict[str, float]] = {}
    artifact_paths: dict[str, str] = {}

    if no_save:
        logger.info("--no-save enabled: skipping model, figure, and metric artifact writes.")
    else:
        layout = _artifact_layout(subset, kind_norm, model_dir, metrics_dir, figures_dir)
        best_run = seed_runs[best_seed]
        n_features = int(len(getattr(prepared, "features", ()))) or int(x_train.shape[2])

        ckpt_config: dict[str, Any] = {
            "kind": kind_norm,
            "seed": int(best_seed),
            "best_epoch": int(best_run["best_epoch"]),
            "val_loss": float(best_run["best_val_loss"]),
            "n_features": n_features,
            "window": int(WINDOW),
            "rul_cap": int(RUL_CAP),
        }
        if kind_norm == "quantile":
            ckpt_config["quantiles"] = [float(q) for q in QUANTILES]

        checkpoint_path = save_cnn(best_run["model"], layout["checkpoint_path"], ckpt_config)
        metadata_path = layout["model_dir"] / "metadata.json"
        update_json(metadata_path, {layout["metadata_seed_key"]: int(best_seed)})
        logger.info(
            "Updated %s (%s=%d)",
            metadata_path,
            layout["metadata_seed_key"],
            best_seed,
        )

        history_payload = {str(seed): seed_runs[seed]["history"] for seed in seed_list}
        history_path = save_json(history_payload, layout["history_path"])
        logger.info("Saved CNN training histories to %s", history_path)

        records, aggregate = _evaluate_seed_test_last(
            seed_runs=seed_runs,
            seed_list=seed_list,
            prepared=prepared,
            subset=subset,
            kind=kind_norm,
            model_id=layout["model_id"],
        )

        seeds_payload: dict[str, Any] = {
            "subset": subset,
            "kind": kind_norm,
            "seeds": seed_list,
            "selected_seed": int(best_seed),
            "selection_criterion": "min_best_val_loss",
            "selected_val_loss": round(float(best_run["best_val_loss"]), 6),
            "std_ddof": _STD_DDOF,
            "records": records,
            "aggregate": aggregate,
        }
        if metrics_dir is None:
            seeds_metrics_path = save_metrics(layout["seeds_metrics_name"], seeds_payload)
        else:
            seeds_metrics_path = save_json(
                {**seeds_payload, "created": timestamp()},
                layout["metrics_dir"] / f"{layout['seeds_metrics_name']}.json",
            )
            logger.info("Saved metrics JSON to %s", seeds_metrics_path)

        eval_metrics_path: Path | None = None
        if kind_norm == "mse":
            eval_model, _ = load_cnn(checkpoint_path)
            if not isinstance(eval_model, PointCNN):
                raise ValueError(
                    f"Expected a PointCNN checkpoint at {checkpoint_path}, "
                    f"got {type(eval_model).__name__}."
                )
            eval_records = _evaluate_mse_splits(
                model=eval_model,
                prepared=prepared,
                subset=subset,
                model_id=layout["model_id"],
            )
            eval_payload: dict[str, Any] = {
                "subset": subset,
                "model": layout["model_id"],
                "seed": int(best_seed),
                "best_epoch": int(best_run["best_epoch"]),
                "val_loss": round_floats(float(best_run["best_val_loss"])),
                "records": eval_records,
            }
            if metrics_dir is None:
                eval_metrics_path = save_metrics(layout["eval_metrics_name"], eval_payload)
            else:
                eval_metrics_path = save_json(
                    {**eval_payload, "created": timestamp()},
                    layout["metrics_dir"] / f"{layout['eval_metrics_name']}.json",
                )
                logger.info("Saved metrics JSON to %s", eval_metrics_path)

        figure_path = plot_training_curves(
            seed_runs,
            best_seed=best_seed,
            path=layout["figure_path"],
            subset=subset,
            kind=kind_norm,
        )
        artifact_paths = {
            "checkpoint_path": str(checkpoint_path),
            "metadata_path": str(metadata_path),
            "history_path": str(history_path),
            "seeds_metrics_path": str(seeds_metrics_path),
            "figure_path": str(figure_path),
        }
        if eval_metrics_path is not None:
            artifact_paths["eval_metrics_path"] = str(eval_metrics_path)

    elapsed = round(time.perf_counter() - t0, 4)
    return {
        "subset": subset,
        "kind": kind_norm,
        "seeds": seed_list,
        "max_epochs": int(max_epochs),
        "no_save": bool(no_save),
        "best_seed": best_seed,
        "seed_runs": seed_runs,
        "records": records,
        "eval_records": eval_records,
        "aggregate": aggregate,
        "elapsed_seconds": elapsed,
        **artifact_paths,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for CNN training."""
    parser = argparse.ArgumentParser(
        description="Train quantile (M3) or MSE (M3m) 1D-CNN RUL models."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to train on (default: {SUBSETS[0]}).",
    )
    parser.add_argument(
        "--kind",
        default="quantile",
        choices=("quantile", "mse"),
        help="CNN objective: 'quantile' (M3) or 'mse' (M3m) (default: quantile).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(CNN_SEEDS),
        help=f"Random seeds to train (default: {' '.join(map(str, CNN_SEEDS))}).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=80,
        help="Maximum training epochs per seed (default: 80).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Train without writing checkpoints or metrics to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CNN training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_train_cnn(
        subset=args.subset,
        kind=args.kind,
        seeds=args.seeds,
        max_epochs=args.max_epochs,
        no_save=args.no_save,
    )

    print(
        f"CNN training complete (subset={result['subset']}, kind={result['kind']}, "
        f"max_epochs={result['max_epochs']}, no_save={result['no_save']}, "
        f"runtime={result['elapsed_seconds']:.2f}s):"
    )
    for seed in result["seeds"]:
        run = result["seed_runs"][seed]
        print(
            f"  seed={seed}: final_val_loss={run['final_val_loss']:.6f}, "
            f"best_val_loss={run['best_val_loss']:.6f} "
            f"(best_epoch={run['best_epoch']}/{run['epochs_ran']}, device={run['device']})"
        )
    best_seed = result["best_seed"]
    print(
        f"Selected seed by best_val_loss: {best_seed} "
        f"({result['seed_runs'][best_seed]['best_val_loss']:.6f})"
    )

    if result["records"]:
        if result["kind"] == "quantile":
            cols = [
                "seed",
                "best_epoch",
                "val_loss",
                "rmse",
                "mae",
                "rmse_uncapped",
                "nasa_score_sum",
                "late_rate",
                "coverage",
                "mean_width",
                "pinball",
            ]
            headers = [
                "Seed",
                "Best Epoch",
                "Val Loss",
                "RMSE",
                "MAE",
                "RMSE (uncapped)",
                "NASA Sum",
                "Late Rate",
                "Raw Coverage",
                "Mean Width",
                "Pinball",
            ]
            pct_cols: tuple[str, ...] = ("late_rate", "coverage")
        else:
            cols = [
                "seed",
                "best_epoch",
                "val_loss",
                "rmse",
                "mae",
                "rmse_uncapped",
                "nasa_score_sum",
                "late_rate",
            ]
            headers = [
                "Seed",
                "Best Epoch",
                "Val Loss",
                "RMSE",
                "MAE",
                "RMSE (uncapped)",
                "NASA Sum",
                "Late Rate",
            ]
            pct_cols = ("late_rate",)

        print(f"\nPer-seed test_last metrics ({result['subset']}):")
        print(
            records_to_markdown(
                result["records"],
                columns=cols,
                headers=headers,
                pct_columns=pct_cols,
            )
        )

    if result["aggregate"]:
        print("\nAggregate across seeds (mean +/- std on test_last):")
        for metric_name, stats in result["aggregate"].items():
            print(f"  {metric_name}: {stats['mean']:.4f} +/- {stats['std']:.4f}")

    if result.get("eval_records"):
        eval_md = records_to_markdown(
            result["eval_records"],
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
        print(f"\nSelected MSE CNN evaluation ({result['subset']}, seed={best_seed}):")
        print(eval_md)

    if "checkpoint_path" in result:
        print(f"\nSaved checkpoint: {result['checkpoint_path']}")
        print(f"Updated metadata: {result['metadata_path']}")
        print(f"Saved histories: {result['history_path']}")
        print(f"Saved seed metrics: {result['seeds_metrics_path']}")
        if "eval_metrics_path" in result:
            print(f"Saved evaluation metrics: {result['eval_metrics_path']}")
            q_eval_path = (
                Path(result["eval_metrics_path"]).parent
                / f"cnn_{result['subset'].lower()}.json"
            )
            if q_eval_path.is_file() and result.get("eval_records"):
                try:
                    q_payload = load_json(q_eval_path)
                    q_rec = next(
                        rec
                        for rec in q_payload.get("records", [])
                        if rec.get("split") == "test_last"
                    )
                    m_rec = next(
                        rec for rec in result["eval_records"] if rec.get("split") == "test_last"
                    )
                    q_rmse = float(q_rec["rmse"])
                    m_rmse = float(m_rec["rmse"])
                    diff = m_rmse - q_rmse
                    print(
                        f"\nComparison on test_last ({result['subset']}): "
                        f"cnn_quantile q50 RMSE={q_rmse:.4f} vs cnn_mse RMSE={m_rmse:.4f} "
                        f"(delta={diff:+.4f})"
                    )
                except (OSError, KeyError, TypeError, ValueError, StopIteration):
                    pass
        print(f"Saved figure: {result['figure_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
