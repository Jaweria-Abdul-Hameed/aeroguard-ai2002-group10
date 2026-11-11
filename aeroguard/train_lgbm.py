"""CLI pipeline to train and evaluate the LightGBM point (M2) and quantile (M2q) benchmarks.

Builds the prepared dataset via :func:`aeroguard.datasets.build_standard_dataset`,
performs the SPEC §8 validation-RMSE grid search over ``num_leaves`` and
``min_child_samples`` on the 56 tabular window features, persists
``models/<subset>/lgbm_point.txt`` (plus ``lgbm_q10.txt``, ``lgbm_q50.txt``,
``lgbm_q90.txt`` when ``--quantile`` is enabled), writes
``reports/metrics/lgbm_<subset>.json``, and generates the predicted-vs-true and
top-20 gain feature-importance figures.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from aeroguard.config import FIGURES_DIR, MODELS_DIR, SEED, SUBSETS
from aeroguard.datasets import build_standard_dataset
from aeroguard.evaluation import make_record, records_to_markdown, save_metrics
from aeroguard.models.lgbm import (
    DEFAULT_LGBM_QUANTILES,
    fit_lgbm_quantiles,
    grid_search_lgbm,
    load_booster,
    predict_lgbm_quantiles,
    save_booster,
)
from aeroguard.plotting import plot_pred_vs_true, savefig
from aeroguard.utils import ensure_dir, set_seed

logger = logging.getLogger(__name__)

TOP_IMPORTANCE_FEATURES: int = 20
_STAT_ORDER: tuple[str, ...] = ("last", "mean", "slope", "std")
_STAT_COLORS: dict[str, str] = {
    "last": "#1976D2",
    "mean": "#2E7D32",
    "slope": "#EF6C00",
    "std": "#6A1B9A",
}
_DEFAULT_BAR_COLOR = "#455A64"

__all__ = [
    "TOP_IMPORTANCE_FEATURES",
    "main",
    "parse_args",
    "plot_feature_importance",
    "run_lgbm",
]


def _feature_stat(feature_name: str) -> str:
    """Extract the window summary statistic suffix from a tabular feature name."""
    suffix = feature_name.rsplit("_", 1)[-1]
    return suffix if suffix in _STAT_COLORS else "other"


def plot_feature_importance(
    booster: lgb.Booster,
    path: str | Path,
    subset: str = SUBSETS[0],
    top_n: int = TOP_IMPORTANCE_FEATURES,
) -> Path:
    """Plot the top ``top_n`` LightGBM features ranked by total split gain.

    Args:
        booster: Fitted :class:`lightgbm.Booster` with stored feature names.
        path: Destination PNG figure path.
        subset: C-MAPSS subset name displayed in the figure title.
        top_n: Maximum number of top features to show (defaults to ``20``).

    Returns:
        Path to the saved PNG figure.

    Raises:
        ValueError: If ``top_n < 1`` or booster has no features.
    """
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}.")

    names = list(booster.feature_name())
    gains = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    if not names or gains.size == 0:
        raise ValueError("Booster must expose at least one feature and gain importance value.")
    if len(names) != gains.size:
        raise ValueError(
            f"Mismatch between feature names ({len(names)}) and gains ({gains.size})."
        )

    k = min(top_n, len(names))
    top_idx = np.argsort(gains)[::-1][:k]
    top_names = [names[i] for i in top_idx][::-1]
    top_gains = gains[top_idx][::-1]
    stats = [_feature_stat(name) for name in top_names]
    colors = [_STAT_COLORS.get(stat, _DEFAULT_BAR_COLOR) for stat in stats]

    y_pos = np.arange(k)
    fig, ax = plt.subplots(figsize=(9.6, max(5.6, 0.32 * k + 1.6)))
    ax.barh(y_pos, top_gains, color=colors, edgecolor="white", alpha=0.90)

    max_gain = float(np.max(top_gains)) if top_gains.size else 1.0
    x_upper = max(1.0, max_gain * 1.18)
    ax.set_xlim(0.0, x_upper)

    for pos, val in zip(y_pos, top_gains, strict=True):
        ax.text(
            val + 0.012 * x_upper,
            pos,
            f"{val:,.1f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#212121",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=8.8)
    ax.set_title(f"LightGBM Top {k} Features by Total Split Gain ({subset})")
    ax.set_xlabel("Total Split Gain (L2 loss reduction units)")
    ax.set_ylabel("Tabular Window Feature (sensor_stat)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    present_stats = [stat for stat in _STAT_ORDER if stat in stats]
    if "other" in stats:
        present_stats.append("other")
    legend_handles = [
        Patch(
            facecolor=_STAT_COLORS.get(stat, _DEFAULT_BAR_COLOR),
            label=f"Window {stat}",
        )
        for stat in present_stats
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right", frameon=True, title="Statistic")

    return savefig(fig, path)


def _quantile_tag(alpha: float) -> str:
    """Format a quantile level (e.g. ``0.10``) as a filename stem token (``q10``)."""
    return f"q{round(float(alpha) * 100):02d}"


def _model_best_iteration(model: lgb.LGBMRegressor) -> int:
    """Extract the effective fitted tree count after early stopping."""
    raw_best_iter = getattr(model, "best_iteration_", 0) or 0
    return int(raw_best_iter) if raw_best_iter > 0 else int(model.booster_.current_iteration())


def _evaluate_point_model(booster: lgb.Booster, prepared: Any) -> list[dict[str, Any]]:
    """Evaluate the saved LightGBM point booster on ``val``, ``test_last``, and ``test_all``."""
    eval_specs = (
        ("val", "val", False),
        ("test", "test_last", True),
        ("test_all", "test_all", True),
    )
    records: list[dict[str, Any]] = []
    for prepared_key, split_label, include_uncapped in eval_specs:
        split_data = prepared.splits[prepared_key]
        x_tab = prepared.tabular(prepared_key)
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None
        yhat = np.asarray(booster.predict(x_tab), dtype=np.float64)
        records.append(
            make_record(
                model="lgbm",
                subset=prepared.subset,
                split=split_label,
                y=y_true,
                yhat=yhat,
                y_uncapped=y_uncapped,
            )
        )
    return records


def _evaluate_quantile_model(
    quantile_boosters: dict[float, lgb.Booster],
    prepared: Any,
) -> list[dict[str, Any]]:
    """Evaluate saved q10/q50/q90 LightGBM boosters on ``val``, ``test_last``, and ``test_all``."""
    eval_specs = (
        ("val", "val", False),
        ("test", "test_last", True),
        ("test_all", "test_all", True),
    )
    records: list[dict[str, Any]] = []
    for prepared_key, split_label, include_uncapped in eval_specs:
        split_data = prepared.splits[prepared_key]
        x_tab = prepared.tabular(prepared_key)
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None
        q_preds = predict_lgbm_quantiles(quantile_boosters, x_tab)
        if q_preds.shape[1] != 3:
            raise ValueError(
                f"Expected 3 quantile columns (q10, q50, q90), got shape {q_preds.shape}."
            )
        records.append(
            make_record(
                model="lgbm_quantile",
                subset=prepared.subset,
                split=split_label,
                y=y_true,
                yhat=q_preds[:, 1],
                lo=q_preds[:, 0],
                hi=q_preds[:, 2],
                y_uncapped=y_uncapped,
            )
        )
    return records


def run_lgbm(
    subset: str = SUBSETS[0],
    model_dir: Path | None = None,
    metrics_name: str | None = None,
    figures_dir: Path | None = None,
    quantile: bool = True,
) -> dict[str, Any]:
    """Train LightGBM point and optional quantile regressors on ``subset``.

    Args:
        subset: C-MAPSS subset name (defaults to ``"FD001"``).
        model_dir: Optional directory for ``lgbm_point.txt`` and quantile
            boosters. Defaults to ``MODELS_DIR / subset.lower()``.
        metrics_name: Optional stem for metrics JSON under ``METRICS_DIR``.
            Defaults to ``f"lgbm_{subset.lower()}"``.
        figures_dir: Optional output directory for the two diagnostic PNGs.
            Defaults to ``FIGURES_DIR``.
        quantile: Whether to also fit, save, and evaluate the q10/q50/q90
            quantile LightGBM models (``M2q``, defaults to ``True``).

    Returns:
        Dictionary containing the persisted metrics payload (``subset``,
        ``best_params``, ``best_iteration``, ``grid``, ``records``, and
        ``quantile_best_iterations`` when ``quantile=True``) plus artifact
        paths and ``elapsed_seconds``.
    """
    t0 = time.perf_counter()
    set_seed(SEED)
    prepared = build_standard_dataset(subset=subset, fit_on=subset)

    x_tab_train = prepared.tabular("train")
    y_train = prepared.splits["train"]["y"]
    x_tab_val = prepared.tabular("val")
    y_val = prepared.splits["val"]["y"]

    best_model, best_params, grid_results = grid_search_lgbm(
        x_tab_train,
        y_train,
        x_tab_val,
        y_val,
    )
    best_iteration = _model_best_iteration(best_model)

    target_dir = ensure_dir(model_dir if model_dir is not None else MODELS_DIR / subset.lower())
    booster_path = save_booster(best_model, target_dir / "lgbm_point.txt")
    booster = load_booster(booster_path)

    records = _evaluate_point_model(booster, prepared)
    quantile_paths: dict[str, str] = {}
    quantile_best_iterations: dict[str, int] = {}

    if quantile:
        q_models = fit_lgbm_quantiles(
            x_tab_train,
            y_train,
            x_tab_val,
            y_val,
            params=best_params,
            alphas=DEFAULT_LGBM_QUANTILES,
        )
        quantile_boosters: dict[float, lgb.Booster] = {}
        for alpha in sorted(q_models):
            tag = _quantile_tag(alpha)
            q_model = q_models[alpha]
            q_path = save_booster(q_model, target_dir / f"lgbm_{tag}.txt")
            quantile_paths[tag] = str(q_path)
            quantile_boosters[alpha] = load_booster(q_path)
            quantile_best_iterations[tag] = _model_best_iteration(q_model)
        records.extend(_evaluate_quantile_model(quantile_boosters, prepared))

    payload: dict[str, Any] = {
        "subset": subset,
        "best_params": best_params,
        "best_iteration": best_iteration,
        "grid": grid_results,
        "records": records,
    }
    if quantile:
        payload["quantile_best_iterations"] = quantile_best_iterations

    out_name = metrics_name if metrics_name is not None else f"lgbm_{subset.lower()}"
    metrics_path = save_metrics(out_name, payload)

    fig_root = ensure_dir(figures_dir if figures_dir is not None else FIGURES_DIR)
    test_last_y = prepared.splits["test"]["y"]
    test_last_yhat = np.asarray(booster.predict(prepared.tabular("test")), dtype=np.float64)
    test_last_rec = next(
        rec for rec in records if rec["model"] == "lgbm" and rec["split"] == "test_last"
    )

    pred_fig_path = plot_pred_vs_true(
        test_last_y,
        test_last_yhat,
        title=f"LightGBM Pred vs. True RUL ({subset} test_last, RMSE={test_last_rec['rmse']:.2f})",
        path=fig_root / f"lgbm_pred_vs_true_{subset.lower()}.png",
    )
    imp_fig_path = plot_feature_importance(
        booster,
        path=fig_root / f"lgbm_feature_importance_{subset.lower()}.png",
        subset=subset,
        top_n=TOP_IMPORTANCE_FEATURES,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed LightGBM training on %s in %.2f s (test_last RMSE=%.4f)",
        subset,
        elapsed,
        test_last_rec["rmse"],
    )
    return {
        **payload,
        "model_dir": str(target_dir),
        "booster_path": str(booster_path),
        "quantile_paths": quantile_paths,
        "metrics_path": str(metrics_path),
        "figure_paths": [str(pred_fig_path), str(imp_fig_path)],
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for LightGBM training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the LightGBM point (M2) and quantile (M2q) benchmarks."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to train and evaluate on (default: {SUBSETS[0]}).",
    )
    parser.add_argument(
        "--quantile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train and evaluate q10/q50/q90 LightGBM quantile models (default: enabled).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for LightGBM training, artifact persistence, and reporting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_lgbm(subset=args.subset, quantile=args.quantile)

    point_records = [rec for rec in result["records"] if rec["model"] == "lgbm"]
    quantile_records = [rec for rec in result["records"] if rec["model"] == "lgbm_quantile"]

    table_md = records_to_markdown(
        point_records,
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
        result["grid"],
        columns=[
            "num_leaves",
            "min_child_samples",
            "best_iteration",
            "train_rmse",
            "val_rmse",
            "val_mae",
        ],
        headers=[
            "num_leaves",
            "min_child_samples",
            "Best Iter",
            "Train RMSE",
            "Val RMSE",
            "Val MAE",
        ],
    )

    best_p = result["best_params"]
    print(
        f"LightGBM point results ({result['subset']}, "
        f"num_leaves={best_p['num_leaves']}, "
        f"min_child_samples={best_p['min_child_samples']}, "
        f"best_iteration={result['best_iteration']}, "
        f"runtime={result['elapsed_seconds']:.2f} s):"
    )
    print(table_md)

    if quantile_records:
        q_table_md = records_to_markdown(
            quantile_records,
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
            ],
            pct_columns=("late_rate", "coverage"),
        )
        print(
            f"\nLightGBM quantile results ({result['subset']}, "
            f"best_iterations={result['quantile_best_iterations']}):"
        )
        print(q_table_md)

    print("\nLightGBM validation grid:")
    print(grid_md)
    print(f"\nSaved booster: {result['booster_path']}")
    for tag, q_path in result["quantile_paths"].items():
        print(f"Saved quantile booster ({tag}): {q_path}")
    print(f"Saved metrics JSON: {result['metrics_path']}")
    for fig_path in result["figure_paths"]:
        print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
