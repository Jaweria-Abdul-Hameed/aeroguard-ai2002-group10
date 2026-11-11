"""CLI pipeline to calibrate CNN and LightGBM quantile prediction intervals via CQR.

Fits two-sided Conformalized Quantile Regression (CQR) interval shifts and
one-sided lower-quantile shifts on the dedicated calibration split (never
touching the test set), persists ``models/<subset>/calibration.json`` and
``models/<subset>/lgbm_calibration.json``, evaluates raw vs. calibrated
coverage and mean width on ``val``, ``test_last``, and ``test_all`` into
``reports/metrics/calibration_<subset>.json`` (including CNN lower-quantile
reliability), and saves the coverage and reliability diagnostic figures.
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

import aeroguard.evaluation as evaluation  # noqa: E402
from aeroguard.calibration import (  # noqa: E402
    apply_cqr_interval,
    apply_lower_quantile_shifts,
    fit_cqr_interval,
    fit_lower_quantile_shifts,
)
from aeroguard.config import (  # noqa: E402
    CQR_ALPHA,
    FIG_DPI,
    FIGURES_DIR,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    MODELS_DIR,
    QUANTILES,
    SUBSETS,
    TARGET_COVERAGE,
)
from aeroguard.datasets import build_standard_dataset  # noqa: E402
from aeroguard.evaluation import make_record, records_to_markdown, save_metrics  # noqa: E402
from aeroguard.metrics import coverage as compute_coverage  # noqa: E402
from aeroguard.models.cnn import QuantileCNN, load_cnn, predict_quantiles  # noqa: E402
from aeroguard.models.lgbm import (  # noqa: E402
    DEFAULT_LGBM_QUANTILES,
    load_booster,
    predict_lgbm_quantiles,
)
from aeroguard.plotting import savefig  # noqa: E402
from aeroguard.utils import ensure_dir, round_floats, save_json, timestamp  # noqa: E402

logger = logging.getLogger(__name__)

_EVAL_SPLITS: tuple[tuple[str, str, bool], ...] = (
    ("val", "val", False),
    ("test", "test_last", True),
    ("test_all", "test_all", True),
)
_RELIABILITY_SPLITS: tuple[tuple[str, str], ...] = (
    ("test", "test_last"),
    ("test_all", "test_all"),
)
_LOWER_CURVE_TAUS: tuple[float, ...] = tuple(
    float(q) for q in QUANTILES[: MEDIAN_INDEX + 1]
)

_COLOR_RAW = "#78909C"
_COLOR_CAL = "#1976D2"
_COLOR_TARGET = "#C62828"
_COLOR_TEST_LAST = "#1976D2"
_COLOR_TEST_LAST_RAW = "#64B5F6"
_COLOR_TEST_ALL = "#EF6C00"
_COLOR_TEST_ALL_RAW = "#FFB74D"
_COLOR_IDEAL = "#212121"

__all__ = [
    "main",
    "parse_args",
    "plot_calibration_coverage",
    "plot_quantile_reliability",
    "run_calibrate",
]


def _quantile_tag(alpha: float) -> str:
    """Format a quantile level (e.g. ``0.10``) as a booster filename token (``q10``)."""
    return f"q{round(float(alpha) * 100):02d}"


def _format_tau_key(tau: float) -> str:
    """Format a lower-quantile level as a two-decimal JSON key (e.g. ``'0.05'``)."""
    return f"{float(tau):.2f}"


def _validate_cnn_checkpoint(
    model: Any,
    config: Mapping[str, Any],
    n_features: int,
    checkpoint_path: Path,
) -> None:
    """Validate that the loaded CNN checkpoint matches ``QuantileCNN`` and ``QUANTILES``."""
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
                f"Checkpoint quantiles {cfg_quantiles} do not match configured "
                f"QUANTILES {QUANTILES}."
            )


def _compute_reliability_rows(
    subset: str,
    split_predictions: Mapping[str, np.ndarray],
    prepared: Any,
    s_lower: Mapping[float, float],
) -> list[dict[str, Any]]:
    """Compute nominal vs. empirical ``P(y < q~_tau)`` rows for CNN lower quantiles."""
    rows: list[dict[str, Any]] = []
    for prepared_key, split_label in _RELIABILITY_SPLITS:
        split_data = prepared.splits[prepared_key]
        y_true = np.asarray(split_data["y"], dtype=np.float64)
        q_preds = split_predictions[prepared_key]
        cal_curve = apply_lower_quantile_shifts(q_preds, s_lower, quantiles=QUANTILES)

        for tau in _LOWER_CURVE_TAUS:
            tau_idx = QUANTILES.index(tau)
            raw_q = np.asarray(q_preds[:, tau_idx], dtype=np.float64)
            cal_q = np.asarray(cal_curve[tau], dtype=np.float64)
            emp_cal = float(np.mean(y_true < cal_q))
            emp_raw = float(np.mean(y_true < raw_q))
            rows.append(
                round_floats(
                    {
                        "model": "cnn_quantile",
                        "subset": subset,
                        "split": split_label,
                        "tau": float(tau),
                        "n": int(y_true.size),
                        "empirical": emp_cal,
                        "empirical_raw": emp_raw,
                        "shift": float(s_lower.get(tau, 0.0)),
                    }
                )
            )
    return rows


def plot_calibration_coverage(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
    subset: str = SUBSETS[0],
) -> Path:
    """Plot grouped raw vs. calibrated 80% interval coverage for CNN and LightGBM.

    Renders side-by-side panels for ``test_last`` and ``test_all`` with a
    horizontal dashed reference line at ``TARGET_COVERAGE`` (0.80).

    Args:
        records: Evaluation records containing ``model``, ``split``, ``variant``,
            ``coverage``, and ``n``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.

    Raises:
        ValueError: If required coverage records are missing.
    """
    lookup: dict[tuple[str, str, str], Mapping[str, Any]] = {
        (str(rec["model"]), str(rec["split"]), str(rec["variant"])): rec
        for rec in records
    }
    models = (
        ("cnn_quantile", "Quantile 1D-CNN"),
        ("lgbm_quantile", "LightGBM Quantile"),
    )
    splits = ("test_last", "test_all")

    for model_id, _ in models:
        for split_name in splits:
            for variant in ("raw", "calibrated"):
                if (model_id, split_name, variant) not in lookup:
                    raise ValueError(
                        f"Missing coverage record for model={model_id!r}, "
                        f"split={split_name!r}, variant={variant!r}."
                    )

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.1), sharey=True)
    x_pos = np.arange(len(models), dtype=float)
    bar_width = 0.34

    for ax_idx, (ax, split_name) in enumerate(zip(axes, splits, strict=True)):
        raw_vals = [float(lookup[(m_id, split_name, "raw")]["coverage"]) for m_id, _ in models]
        cal_vals = [
            float(lookup[(m_id, split_name, "calibrated")]["coverage"]) for m_id, _ in models
        ]
        n_samples = int(lookup[(models[0][0], split_name, "raw")]["n"])

        bars_raw = ax.bar(
            x_pos - bar_width / 2.0,
            raw_vals,
            width=bar_width,
            color=_COLOR_RAW,
            edgecolor="white",
            label="Raw [q10, q90]",
        )
        bars_cal = ax.bar(
            x_pos + bar_width / 2.0,
            cal_vals,
            width=bar_width,
            color=_COLOR_CAL,
            edgecolor="white",
            label="Calibrated (CQR)",
        )
        target_line = ax.axhline(
            TARGET_COVERAGE,
            color=_COLOR_TARGET,
            linestyle="--",
            linewidth=1.6,
            label=f"Target coverage ({TARGET_COVERAGE:.2f})",
        )

        for bar in (*bars_raw, *bars_cal):
            height = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.015,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                color="#212121",
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([label for _, label in models], fontsize=9.8)
        ax.set_xlabel("Model")
        ax.set_title(f"{split_name} (n = {n_samples})", fontsize=10.5)
        ax.set_ylim(0.0, 1.03)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if ax_idx == 0:
            ax.set_ylabel("Empirical Coverage (fraction, PICP)")
            handles = [bars_raw, bars_cal, target_line]
            labels = [
                "Raw [q10, q90]",
                "Calibrated (CQR)",
                f"Target ({TARGET_COVERAGE:.2f})",
            ]

    fig.suptitle(
        f"Prediction Interval Coverage: Raw vs. CQR Calibrated ({subset})",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))

    target = Path(path)
    ensure_dir(target.parent)
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.info("Saved calibration coverage figure to %s", target)
    return target


def plot_quantile_reliability(
    reliability: Sequence[Mapping[str, Any]],
    path: str | Path,
    subset: str = SUBSETS[0],
) -> Path:
    """Plot CNN lower-quantile reliability (empirical ``P(y < q~_tau)`` vs. nominal ``tau``).

    Draws the calibrated reliability curves for ``test_last`` and ``test_all``
    alongside raw uncalibrated curves and the ideal ``P = tau`` diagonal.

    Args:
        reliability: List of reliability dicts containing ``split``, ``tau``,
            ``empirical``, and optional ``empirical_raw``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.

    Raises:
        ValueError: If ``reliability`` is empty or lacks ``test_last`` / ``test_all``.
    """
    if not reliability:
        raise ValueError("reliability list must not be empty.")

    by_split: dict[str, list[Mapping[str, Any]]] = {}
    for row in reliability:
        by_split.setdefault(str(row["split"]), []).append(row)

    for required_split in ("test_last", "test_all"):
        if required_split not in by_split:
            raise ValueError(f"reliability list is missing split {required_split!r}.")

    all_taus = [float(row["tau"]) for row in reliability]
    max_tau = max(all_taus)
    axis_min = -0.02
    axis_max = max_tau + 0.06

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.plot(
        [0.0, axis_max],
        [0.0, axis_max],
        color=_COLOR_IDEAL,
        linestyle="--",
        linewidth=1.5,
        label="Ideal (P = τ)",
    )

    style_map = {
        "test_last": (
            _COLOR_TEST_LAST,
            _COLOR_TEST_LAST_RAW,
            "o",
            "test_last (Calibrated q̃_τ)",
            "test_last (Raw q_τ)",
        ),
        "test_all": (
            _COLOR_TEST_ALL,
            _COLOR_TEST_ALL_RAW,
            "s",
            "test_all (Calibrated q̃_τ)",
            "test_all (Raw q_τ)",
        ),
    }

    for split_name in ("test_last", "test_all"):
        rows = sorted(by_split[split_name], key=lambda item: float(item["tau"]))
        taus = np.asarray([float(item["tau"]) for item in rows], dtype=float)
        emp_cal = np.asarray([float(item["empirical"]) for item in rows], dtype=float)
        c_cal, c_raw, marker, lbl_cal, lbl_raw = style_map[split_name]

        if all("empirical_raw" in item for item in rows):
            emp_raw = np.asarray([float(item["empirical_raw"]) for item in rows], dtype=float)
            ax.plot(
                taus,
                emp_raw,
                color=c_raw,
                linestyle=":",
                linewidth=1.6,
                marker=marker,
                markersize=5.5,
                markerfacecolor="white",
                label=lbl_raw,
            )

        ax.plot(
            taus,
            emp_cal,
            color=c_cal,
            linestyle="-",
            linewidth=2.1,
            marker=marker,
            markersize=6.5,
            label=lbl_cal,
        )

    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"CNN Lower-Quantile Reliability ({subset})")
    ax.set_xlabel("Nominal Quantile Level, τ (probability)")
    ax.set_ylabel("Empirical P(y < q) (fraction)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    return savefig(fig, path)


def run_calibrate(
    subset: str = SUBSETS[0],
    model_dir: Path | None = None,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit CQR calibration on ``calib`` and evaluate raw vs. calibrated intervals.

    Args:
        subset: C-MAPSS subset name (defaults to ``SUBSETS[0]`` / ``"FD001"``).
        model_dir: Optional directory containing trained CNN and LightGBM
            quantile artifacts and where ``calibration.json`` and
            ``lgbm_calibration.json`` are written. Defaults to
            ``MODELS_DIR / subset.lower()``.
        metrics_dir: Optional output directory for ``calibration_<subset>.json``.
            Defaults to ``METRICS_DIR``.
        figures_dir: Optional output directory for the two diagnostic PNGs.
            Defaults to ``FIGURES_DIR``.

    Returns:
        Dictionary with calibration parameters, evaluation ``records``,
        CNN ``reliability`` rows, saved artifact paths, and ``elapsed_seconds``.

    Raises:
        FileNotFoundError: If required CNN or LightGBM quantile model files are missing.
        ValueError: If model artifacts do not match the dataset configuration.
    """
    t0 = time.perf_counter()
    sub_lower = subset.lower()
    target_model_dir = ensure_dir(model_dir if model_dir is not None else MODELS_DIR / sub_lower)

    prepared = build_standard_dataset(subset=subset, fit_on=subset)
    cnn_ckpt_path = target_model_dir / "cnn.pt"
    cnn_model, cnn_config = load_cnn(cnn_ckpt_path)
    _validate_cnn_checkpoint(
        model=cnn_model,
        config=cnn_config,
        n_features=len(prepared.features),
        checkpoint_path=cnn_ckpt_path,
    )

    lgbm_boosters = {
        float(alpha): load_booster(target_model_dir / f"lgbm_{_quantile_tag(alpha)}.txt")
        for alpha in sorted(DEFAULT_LGBM_QUANTILES)
    }

    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)

    # Fit conformal parameters strictly on the dedicated calibration split (never test/test_all).
    calib_split = prepared.splits["calib"]
    y_calib = np.asarray(calib_split["y"], dtype=np.float64)
    n_calib = int(y_calib.size)

    cnn_q_calib = predict_quantiles(cnn_model, calib_split["X"])
    cnn_s_interval = fit_cqr_interval(
        y_calib,
        cnn_q_calib[:, lo_idx],
        cnn_q_calib[:, hi_idx],
        alpha=CQR_ALPHA,
    )
    cnn_s_lower = fit_lower_quantile_shifts(y_calib, cnn_q_calib, quantiles=QUANTILES)

    lgbm_q_calib = predict_lgbm_quantiles(lgbm_boosters, prepared.tabular("calib"))
    lgbm_s_interval = fit_cqr_interval(
        y_calib,
        lgbm_q_calib[:, 0],
        lgbm_q_calib[:, 2],
        alpha=CQR_ALPHA,
    )

    # Predict on val, test_last, and test_all for before/after evaluation.
    cnn_preds: dict[str, np.ndarray] = {}
    lgbm_preds: dict[str, np.ndarray] = {}
    for prepared_key, _, _ in _EVAL_SPLITS:
        split_data = prepared.splits[prepared_key]
        cnn_preds[prepared_key] = predict_quantiles(cnn_model, split_data["X"])
        lgbm_preds[prepared_key] = predict_lgbm_quantiles(
            lgbm_boosters, prepared.tabular(prepared_key)
        )

    y_val = np.asarray(prepared.splits["val"]["y"], dtype=np.float64)
    cnn_val_q = cnn_preds["val"]
    cnn_val_lo_cal, cnn_val_hi_cal = apply_cqr_interval(
        cnn_val_q[:, lo_idx],
        cnn_val_q[:, MEDIAN_INDEX],
        cnn_val_q[:, hi_idx],
        cnn_s_interval,
    )
    cnn_cov_val_raw = compute_coverage(y_val, cnn_val_q[:, lo_idx], cnn_val_q[:, hi_idx])
    cnn_cov_val_cal = compute_coverage(y_val, cnn_val_lo_cal, cnn_val_hi_cal)

    lgbm_val_q = lgbm_preds["val"]
    lgbm_val_lo_cal, lgbm_val_hi_cal = apply_cqr_interval(
        lgbm_val_q[:, 0],
        lgbm_val_q[:, 1],
        lgbm_val_q[:, 2],
        lgbm_s_interval,
    )
    lgbm_cov_val_raw = compute_coverage(y_val, lgbm_val_q[:, 0], lgbm_val_q[:, 2])
    lgbm_cov_val_cal = compute_coverage(y_val, lgbm_val_lo_cal, lgbm_val_hi_cal)

    cnn_cal_payload: dict[str, Any] = {
        "subset": subset,
        "alpha": float(CQR_ALPHA),
        "target_coverage": float(TARGET_COVERAGE),
        "s_interval": float(cnn_s_interval),
        "s_lower": {
            _format_tau_key(tau): float(shift) for tau, shift in sorted(cnn_s_lower.items())
        },
        "n_calib": n_calib,
        "coverage_val_raw": round_floats(cnn_cov_val_raw),
        "coverage_val_cal": round_floats(cnn_cov_val_cal),
        "created": timestamp(),
    }
    cnn_cal_path = save_json(cnn_cal_payload, target_model_dir / "calibration.json")
    logger.info("Saved CNN calibration artifact to %s", cnn_cal_path)

    lgbm_cal_payload: dict[str, Any] = {
        "subset": subset,
        "alpha": float(CQR_ALPHA),
        "target_coverage": float(TARGET_COVERAGE),
        "s_interval": float(lgbm_s_interval),
        "n_calib": n_calib,
        "coverage_val_raw": round_floats(lgbm_cov_val_raw),
        "coverage_val_cal": round_floats(lgbm_cov_val_cal),
        "created": timestamp(),
    }
    lgbm_cal_path = save_json(lgbm_cal_payload, target_model_dir / "lgbm_calibration.json")
    logger.info("Saved LightGBM calibration artifact to %s", lgbm_cal_path)

    records: list[dict[str, Any]] = []
    for prepared_key, split_label, include_uncapped in _EVAL_SPLITS:
        split_data = prepared.splits[prepared_key]
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None

        q_cnn = cnn_preds[prepared_key]
        cnn_med = q_cnn[:, MEDIAN_INDEX]
        cnn_lo_raw = q_cnn[:, lo_idx]
        cnn_hi_raw = q_cnn[:, hi_idx]
        cnn_lo_cal, cnn_hi_cal = apply_cqr_interval(cnn_lo_raw, cnn_med, cnn_hi_raw, cnn_s_interval)

        records.append(
            make_record(
                model="cnn_quantile",
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=cnn_med,
                lo=cnn_lo_raw,
                hi=cnn_hi_raw,
                Q=q_cnn,
                y_uncapped=y_uncapped,
                variant="raw",
            )
        )
        records.append(
            make_record(
                model="cnn_quantile",
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=cnn_med,
                lo=cnn_lo_cal,
                hi=cnn_hi_cal,
                y_uncapped=y_uncapped,
                variant="calibrated",
            )
        )

    for prepared_key, split_label, include_uncapped in _EVAL_SPLITS:
        split_data = prepared.splits[prepared_key]
        y_true = split_data["y"]
        y_uncapped = split_data["y_uncapped"] if include_uncapped else None

        q_lgbm = lgbm_preds[prepared_key]
        lgbm_med = q_lgbm[:, 1]
        lgbm_lo_raw = q_lgbm[:, 0]
        lgbm_hi_raw = q_lgbm[:, 2]
        lgbm_lo_cal, lgbm_hi_cal = apply_cqr_interval(
            lgbm_lo_raw, lgbm_med, lgbm_hi_raw, lgbm_s_interval
        )

        records.append(
            make_record(
                model="lgbm_quantile",
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=lgbm_med,
                lo=lgbm_lo_raw,
                hi=lgbm_hi_raw,
                y_uncapped=y_uncapped,
                variant="raw",
            )
        )
        records.append(
            make_record(
                model="lgbm_quantile",
                subset=subset,
                split=split_label,
                y=y_true,
                yhat=lgbm_med,
                lo=lgbm_lo_cal,
                hi=lgbm_hi_cal,
                y_uncapped=y_uncapped,
                variant="calibrated",
            )
        )

    reliability = _compute_reliability_rows(
        subset=subset,
        split_predictions=cnn_preds,
        prepared=prepared,
        s_lower=cnn_s_lower,
    )

    metrics_payload: dict[str, Any] = {
        "subset": subset,
        "alpha": float(CQR_ALPHA),
        "target_coverage": float(TARGET_COVERAGE),
        "cnn_calibration": round_floats(
            {k: v for k, v in cnn_cal_payload.items() if k not in ("subset", "alpha", "created")}
        ),
        "lgbm_calibration": round_floats(
            {k: v for k, v in lgbm_cal_payload.items() if k not in ("subset", "alpha", "created")}
        ),
        "records": records,
        "reliability": reliability,
    }

    metrics_stem = f"calibration_{sub_lower}"
    if metrics_dir is None:
        ensure_dir(evaluation.METRICS_DIR)
        metrics_path = save_metrics(metrics_stem, metrics_payload)
    else:
        target_metrics_dir = ensure_dir(metrics_dir)
        metrics_path = save_json(
            {**metrics_payload, "created": timestamp()},
            target_metrics_dir / f"{metrics_stem}.json",
        )
        logger.info("Saved metrics JSON to %s", metrics_path)

    target_figures_dir = ensure_dir(figures_dir if figures_dir is not None else FIGURES_DIR)
    cov_fig_path = plot_calibration_coverage(
        records,
        path=target_figures_dir / f"calibration_coverage_{sub_lower}.png",
        subset=subset,
    )
    rel_fig_path = plot_quantile_reliability(
        reliability,
        path=target_figures_dir / f"quantile_reliability_{sub_lower}.png",
        subset=subset,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    cnn_test_cal = next(
        rec
        for rec in records
        if rec["model"] == "cnn_quantile"
        and rec["split"] == "test_last"
        and rec["variant"] == "calibrated"
    )
    lgbm_test_cal = next(
        rec
        for rec in records
        if rec["model"] == "lgbm_quantile"
        and rec["split"] == "test_last"
        and rec["variant"] == "calibrated"
    )
    logger.info(
        "Completed CQR calibration on %s in %.2f s (CNN test_last cal cov=%.4f, "
        "LGBM test_last cal cov=%.4f)",
        subset,
        elapsed,
        cnn_test_cal["coverage"],
        lgbm_test_cal["coverage"],
    )
    return {
        **metrics_payload,
        "cnn_calibration_path": str(cnn_cal_path),
        "lgbm_calibration_path": str(lgbm_cal_path),
        "metrics_path": str(metrics_path),
        "figure_paths": [str(cov_fig_path), str(rel_fig_path)],
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for interval and lower-quantile calibration."""
    parser = argparse.ArgumentParser(
        description="Fit CQR interval and lower-quantile calibration for CNN and LightGBM."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to calibrate on (default: {SUBSETS[0]}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CQR calibration and evaluation reporting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_calibrate(subset=args.subset)

    table_md = records_to_markdown(
        result["records"],
        columns=[
            "model",
            "split",
            "variant",
            "n",
            "rmse",
            "coverage",
            "mean_width",
        ],
        headers=[
            "Model",
            "Split",
            "Variant",
            "N",
            "RMSE (q50)",
            "Coverage",
            "Mean Width",
        ],
        pct_columns=("coverage",),
    )
    rel_md = records_to_markdown(
        result["reliability"],
        columns=["split", "tau", "n", "empirical_raw", "empirical", "shift"],
        headers=["Split", "Nominal tau", "N", "Raw P(y < q)", "Cal P(y < q~)", "Shift s_tau"],
        pct_columns=("empirical_raw", "empirical"),
    )

    cnn_cal = result["cnn_calibration"]
    lgbm_cal = result["lgbm_calibration"]
    print(
        f"CQR calibration complete ({result['subset']}, n_calib={cnn_cal['n_calib']}, "
        f"runtime={result['elapsed_seconds']:.2f} s):"
    )
    print(
        f"  CNN: s_interval={cnn_cal['s_interval']:.4f}, s_lower={cnn_cal['s_lower']}"
    )
    print(f"  LightGBM: s_interval={lgbm_cal['s_interval']:.4f}")
    print("\nInterval coverage & mean width (raw vs calibrated):")
    print(table_md)
    print("\nCNN lower-quantile reliability:")
    print(rel_md)
    print(f"\nSaved CNN calibration: {result['cnn_calibration_path']}")
    print(f"Saved LightGBM calibration: {result['lgbm_calibration_path']}")
    print(f"Saved metrics JSON: {result['metrics_path']}")
    for fig_path in result["figure_paths"]:
        print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
