"""CLI pipeline to evaluate cost-aware maintenance decisions across cost ratios.

Loads the deployed quantile 1D-CNN, its CQR lower-quantile calibration shifts,
and the LightGBM point benchmark; evaluates operational action metrics (3x3
confusion matrix, accuracy, macro-F1, ``PULL NOW`` recall, critical-miss rate,
decision-RUL late rate, and mean decision RUL) on ``test_last`` and ``holdout``
(``val`` U ``calib``, all cycles) for ``R`` in ``{1, 5, 20}`` and LightGBM
point; sweeps ``R`` from ``1`` to ``20`` (step ``0.5``) while asserting that
``late_rate`` is non-increasing in ``R``; and writes
``reports/metrics/decision_<subset>.json`` plus two diagnostic PNG figures.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

import aeroguard.evaluation as evaluation  # noqa: E402
from aeroguard.calibration import apply_lower_quantile_shifts  # noqa: E402
from aeroguard.config import (  # noqa: E402
    ACTION_COLORS,
    ACTIONS,
    FIG_DPI,
    FIGURES_DIR,
    MODELS_DIR,
    QUANTILES,
    R_DEFAULT,
    R_MAX,
    R_MIN,
    SUBSETS,
)
from aeroguard.datasets import build_standard_dataset  # noqa: E402
from aeroguard.decision import (  # noqa: E402
    action_from_rul,
    decision_quantile,
    decision_rul,
    true_action,
)
from aeroguard.evaluation import records_to_markdown, save_metrics  # noqa: E402
from aeroguard.metrics import late_rate as compute_late_rate  # noqa: E402
from aeroguard.models.cnn import QuantileCNN, load_cnn, predict_quantiles  # noqa: E402
from aeroguard.models.lgbm import load_booster  # noqa: E402
from aeroguard.utils import ensure_dir, load_json, round_floats, save_json, timestamp  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_EVAL_COST_RATIOS: tuple[float, ...] = (
    float(R_MIN),
    float(R_DEFAULT),
    float(R_MAX),
)
DEFAULT_SWEEP_STEP: float = 0.5

_PULL_ACTION, _PLAN_ACTION, _SAFE_ACTION = ACTIONS
_PULL_INDEX: int = ACTIONS.index(_PULL_ACTION)
_SAFE_INDEX: int = ACTIONS.index(_SAFE_ACTION)

_COLOR_LATE = "#1976D2"
_COLOR_CRIT_MISS = ACTION_COLORS[_PULL_ACTION]
_COLOR_PULL_SHARE = "#EF6C00"
_COLOR_DEFAULT_R = "#455A64"

__all__ = [
    "DEFAULT_EVAL_COST_RATIOS",
    "DEFAULT_SWEEP_STEP",
    "build_cost_ratio_grid",
    "compute_decision_metrics",
    "main",
    "parse_args",
    "plot_decision_confusion",
    "plot_decision_vs_r",
    "run_evaluate_decisions",
]


def _to_1d_finite(values: ArrayLike, name: str) -> np.ndarray:
    """Validate and convert an array-like input to a non-empty 1D finite float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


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


def build_cost_ratio_grid(
    r_min: float = float(R_MIN),
    r_max: float = float(R_MAX),
    step: float = DEFAULT_SWEEP_STEP,
) -> list[float]:
    """Construct the inclusive cost-ratio sweep grid from ``r_min`` to ``r_max``.

    Args:
        r_min: Starting cost ratio (must be finite and ``>= R_MIN``).
        r_max: Ending cost ratio (must be finite and ``>= r_min``).
        step: Positive increment between consecutive sweep values.

    Returns:
        Ordered list of rounded float cost-ratio values spanning ``[r_min, r_max]``.

    Raises:
        ValueError: If bounds or step are non-finite, ``r_min < R_MIN``,
            ``r_max < r_min``, or ``step <= 0``.
    """
    if not (math.isfinite(r_min) and math.isfinite(r_max) and math.isfinite(step)):
        raise ValueError("r_min, r_max, and step must be finite.")
    if r_min < float(R_MIN):
        raise ValueError(f"r_min must be >= {R_MIN}, got {r_min}.")
    if r_max < r_min:
        raise ValueError(f"r_max ({r_max}) must be >= r_min ({r_min}).")
    if step <= 0.0:
        raise ValueError(f"step must be positive, got {step}.")

    n_intervals = int(round((r_max - r_min) / step))
    grid = [round(r_min + idx * step, 6) for idx in range(n_intervals + 1)]
    if grid[-1] < r_max - 1e-9:
        grid.append(round(r_max, 6))
    elif math.isclose(grid[-1], r_max, rel_tol=0.0, abs_tol=1e-9):
        grid[-1] = round(r_max, 6)
    return grid


def compute_decision_metrics(
    y_true: ArrayLike,
    y_pred_rul: ArrayLike,
) -> dict[str, Any]:
    """Compute operational decision metrics from true RUL and decision/predicted RUL.

    Uses ``ACTIONS`` order ``("PULL NOW", "PLAN SOON", "SAFE TO FLY")`` for the
    3x3 confusion matrix (rows = true action, columns = predicted action).
    ``critical_miss_rate`` is the fraction of true ``PULL NOW`` windows
    predicted as ``SAFE TO FLY``, matching ``docs/SPEC.md`` §11.

    Args:
        y_true: Ground-truth capped RUL values of shape ``(N,)``.
        y_pred_rul: Predicted or cost-aware decision RUL values of shape ``(N,)``.

    Returns:
        Dictionary with ``n``, ``confusion_matrix``, ``accuracy``, ``macro_f1``,
        ``pull_now_recall``, ``critical_miss_rate``, ``late_rate``,
        ``mean_decision_rul``, ``pull_now_share``, ``n_true_pull_now``, and
        ``n_pred_pull_now``.

    Raises:
        ValueError: If inputs are empty, non-1D, non-finite, or shape-mismatched.
    """
    y_arr = _to_1d_finite(y_true, "y_true")
    pred_arr = _to_1d_finite(y_pred_rul, "y_pred_rul")
    if y_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {y_arr.shape}, y_pred_rul has {pred_arr.shape}."
        )

    y_true_act = np.asarray(true_action(y_arr))
    y_pred_act = np.asarray(action_from_rul(pred_arr))

    labels = list(ACTIONS)
    cm = confusion_matrix(y_true_act, y_pred_act, labels=labels)
    acc = float(accuracy_score(y_true_act, y_pred_act))
    macro_f1 = float(
        f1_score(y_true_act, y_pred_act, labels=labels, average="macro", zero_division=0.0)
    )

    n_total = int(y_arr.size)
    n_true_pull = int(np.sum(cm[_PULL_INDEX, :]))
    n_pred_pull = int(np.sum(cm[:, _PULL_INDEX]))
    pull_now_recall = float(cm[_PULL_INDEX, _PULL_INDEX] / n_true_pull) if n_true_pull > 0 else 0.0
    critical_miss_rate = (
        float(cm[_PULL_INDEX, _SAFE_INDEX] / n_true_pull) if n_true_pull > 0 else 0.0
    )
    pull_now_share = float(n_pred_pull / n_total)
    late = compute_late_rate(y_arr, pred_arr)
    mean_rul = float(np.mean(pred_arr))

    return {
        "n": n_total,
        "confusion_matrix": [[int(val) for val in row] for row in cm.tolist()],
        "accuracy": acc,
        "macro_f1": macro_f1,
        "pull_now_recall": pull_now_recall,
        "critical_miss_rate": critical_miss_rate,
        "late_rate": late,
        "mean_decision_rul": mean_rul,
        "pull_now_share": pull_now_share,
        "n_true_pull_now": n_true_pull,
        "n_pred_pull_now": n_pred_pull,
    }


def _select_confusion_records(
    records: Sequence[Mapping[str, Any]],
    split: str,
    cost_ratios: Sequence[float],
) -> list[Mapping[str, Any]]:
    """Select ordered CNN decision records on ``split`` matching ``cost_ratios``."""
    selected: list[Mapping[str, Any]] = []
    for r_val in cost_ratios:
        match = next(
            (
                rec
                for rec in records
                if rec.get("model") == "cnn_quantile"
                and rec.get("split") == split
                and rec.get("R") is not None
                and math.isclose(float(rec["R"]), float(r_val), rel_tol=0.0, abs_tol=1e-6)
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"Missing CNN decision record for split={split!r} and R={r_val}."
            )
        selected.append(match)
    return selected


def plot_decision_confusion(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
    subset: str = SUBSETS[0],
    split: str = "holdout",
    cost_ratios: Sequence[float] = DEFAULT_EVAL_COST_RATIOS,
) -> Path:
    """Plot 1x3 row-normalized confusion matrix heatmaps for ``R in {1, 5, 20}``.

    Each cell shows both the integer window count and its row-normalized percentage
    (fraction of the true action class), so ``PULL NOW`` recall and critical-miss
    rates remain clearly legible under class imbalance.

    Args:
        records: Decision evaluation records containing ``model``, ``split``,
            ``R``, ``tau``, ``n``, ``confusion_matrix``, ``accuracy``,
            ``pull_now_recall``, and ``critical_miss_rate``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.
        split: Evaluation split to visualize (defaults to ``"holdout"``).
        cost_ratios: Three cost ratios to plot left-to-right (defaults to
            ``(1.0, 5.0, 20.0)``).

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.

    Raises:
        ValueError: If required records are missing or any matrix is not 3x3.
    """
    selected = _select_confusion_records(records, split=split, cost_ratios=cost_ratios)
    n_panels = len(selected)
    n_samples = int(selected[0]["n"])
    n_classes = len(ACTIONS)

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(4.9 * n_panels + 0.9, 5.4),
        sharey=True,
        constrained_layout=False,
    )
    if n_panels == 1:
        axes = np.asarray([axes])

    last_im = None
    for idx, (ax, rec) in enumerate(zip(axes, selected, strict=True)):
        cm = np.asarray(rec["confusion_matrix"], dtype=np.int64)
        if cm.shape != (n_classes, n_classes):
            raise ValueError(
                f"Expected ({n_classes}, {n_classes}) confusion_matrix, got {cm.shape}."
            )
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums > 0,
        )

        last_im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        for r_idx in range(n_classes):
            for c_idx in range(n_classes):
                count = int(cm[r_idx, c_idx])
                frac = float(norm[r_idx, c_idx])
                text_color = "white" if frac > 0.55 else "#212121"
                ax.text(
                    c_idx,
                    r_idx,
                    f"{count:,}\n({frac:.1%})",
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold" if r_idx == c_idx else "normal",
                    color=text_color,
                )

        r_val = float(rec["R"])
        tau_val = float(rec["tau"])
        acc = float(rec["accuracy"])
        pull_rec = float(rec["pull_now_recall"])
        crit_miss = float(rec["critical_miss_rate"])

        ax.set_xticks(np.arange(n_classes))
        ax.set_xticklabels(list(ACTIONS), fontsize=8.8, rotation=15, ha="right")
        ax.set_yticks(np.arange(n_classes))
        ax.set_yticklabels(list(ACTIONS), fontsize=9.0)
        ax.set_xlabel("Predicted Action", fontsize=9.8)
        if idx == 0:
            ax.set_ylabel("True Action", fontsize=9.8)
        ax.set_title(
            f"R = {r_val:g} (τ* = {tau_val:.2f})\n"
            f"Acc={acc:.1%} · PULL Rec={pull_rec:.1%} · Crit Miss={crit_miss:.1%}",
            fontsize=9.8,
            pad=8,
        )

    assert last_im is not None
    fig.suptitle(
        f"CNN Decision Confusion Matrices on {split} ({subset}, n = {n_samples:,})",
        fontsize=12.2,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.10, right=0.88, top=0.79, bottom=0.19, wspace=0.14)
    cbar_ax = fig.add_axes((0.90, 0.19, 0.02, 0.60))
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Row Share (fraction of true class)", fontsize=9.5)

    target = Path(path)
    ensure_dir(target.parent)
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.info("Saved decision confusion figure to %s", target)
    return target


def plot_decision_vs_r(
    sweep: Mapping[str, Sequence[Mapping[str, Any]]],
    path: str | Path,
    subset: str = SUBSETS[0],
    split_counts: Mapping[str, int] | None = None,
) -> Path:
    """Plot decision late rate, critical-miss rate, and ``PULL NOW`` share vs. ``R``.

    Renders side-by-side panels for ``test_last`` and ``holdout`` across the full
    cost-ratio sweep ``[R_MIN, R_MAX]`` with a vertical reference at ``R_DEFAULT``.

    Args:
        sweep: Mapping with keys ``"test_last"`` and ``"holdout"``, each holding
            ordered sweep dictionaries with ``R``, ``late_rate``,
            ``critical_miss_rate``, and ``pull_now_share``.
        path: Destination PNG file path.
        subset: C-MAPSS subset name displayed in the figure title.
        split_counts: Optional mapping from split name to sample count ``n`` for
            subplot titles.

    Returns:
        Resolved ``Path`` to the saved 150-dpi PNG figure.

    Raises:
        ValueError: If ``"test_last"`` or ``"holdout"`` is missing or empty.
    """
    required_splits = ("test_last", "holdout")
    for split_name in required_splits:
        if split_name not in sweep or not sweep[split_name]:
            raise ValueError(f"sweep must contain non-empty sequence for split {split_name!r}.")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2), sharey=True)
    max_rate = 0.0
    legend_handles: list[Any] = []
    legend_labels: list[str] = []

    for idx, (ax, split_name) in enumerate(zip(axes, required_splits, strict=True)):
        rows = sorted(sweep[split_name], key=lambda item: float(item["R"]))
        r_vals = np.asarray([float(row["R"]) for row in rows], dtype=float)
        late_vals = np.asarray([float(row["late_rate"]) for row in rows], dtype=float)
        crit_vals = np.asarray([float(row["critical_miss_rate"]) for row in rows], dtype=float)
        pull_vals = np.asarray([float(row["pull_now_share"]) for row in rows], dtype=float)
        max_rate = max(
            max_rate,
            float(np.max(late_vals)),
            float(np.max(crit_vals)),
            float(np.max(pull_vals)),
        )

        line_late = ax.plot(
            r_vals,
            late_vals,
            color=_COLOR_LATE,
            linestyle="-",
            linewidth=2.1,
            marker="o",
            markersize=4.5,
            markevery=4,
            label="Late rate (decision RUL > y)",
        )[0]
        line_crit = ax.plot(
            r_vals,
            crit_vals,
            color=_COLOR_CRIT_MISS,
            linestyle="--",
            linewidth=2.1,
            marker="^",
            markersize=5.0,
            markevery=4,
            label="Critical-miss rate (true PULL → pred SAFE)",
        )[0]
        line_pull = ax.plot(
            r_vals,
            pull_vals,
            color=_COLOR_PULL_SHARE,
            linestyle="-.",
            linewidth=2.1,
            marker="s",
            markersize=4.5,
            markevery=4,
            label="PULL NOW share (pred = PULL NOW)",
        )[0]
        vline = ax.axvline(
            float(R_DEFAULT),
            color=_COLOR_DEFAULT_R,
            linestyle=":",
            linewidth=1.5,
            label=f"Default R = {R_DEFAULT:g}",
        )

        if idx == 0:
            legend_handles = [line_late, line_crit, line_pull, vline]
            legend_labels = [h.get_label() for h in legend_handles]

        title_suffix = (
            f" (n = {int(split_counts[split_name]):,})"
            if split_counts and split_name in split_counts
            else ""
        )
        ax.set_title(f"{split_name}{title_suffix}", fontsize=10.6)
        ax.set_xlabel("Cost Ratio, R (late / early cost per cycle)", fontsize=9.8)
        ax.set_xlim(float(R_MIN) - 0.3, float(R_MAX) + 0.3)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.set_ylabel("Rate / Prediction Share (fraction)", fontsize=9.8)

    y_upper = min(1.03, max(0.35, max_rate * 1.15))
    axes[0].set_ylim(-0.02, y_upper)

    fig.suptitle(
        f"Effect of Cost Ratio R on Decision Risk and Action Share ({subset})",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=True,
        fontsize=9.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.81))

    target = Path(path)
    ensure_dir(target.parent)
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.info("Saved decision-vs-R figure to %s", target)
    return target


def run_evaluate_decisions(
    subset: str = SUBSETS[0],
    model_dir: Path | None = None,
    metrics_dir: Path | None = None,
    figures_dir: Path | None = None,
    cost_ratios: Sequence[float] = DEFAULT_EVAL_COST_RATIOS,
    sweep_step: float = DEFAULT_SWEEP_STEP,
) -> dict[str, Any]:
    """Evaluate cost-aware decision quality for CNN (across ``R``) and LightGBM point.

    Args:
        subset: C-MAPSS subset name (defaults to ``SUBSETS[0]`` / ``"FD001"``).
        model_dir: Directory containing ``cnn.pt``, ``calibration.json``, and
            ``lgbm_point.txt``. Defaults to ``MODELS_DIR / subset.lower()``.
        metrics_dir: Optional directory for ``decision_<subset>.json``. Defaults
            to ``METRICS_DIR``.
        figures_dir: Optional directory for the two diagnostic PNG figures.
            Defaults to ``FIGURES_DIR``.
        cost_ratios: Discrete cost ratios for full 3x3 confusion evaluation
            (defaults to ``(1.0, 5.0, 20.0)``).
        sweep_step: Cost-ratio increment for the ``[R_MIN, R_MAX]`` sweep
            (defaults to ``0.5``).

    Returns:
        Dictionary containing persisted decision evaluation ``records``,
        ``sweep``, artifact paths, and ``elapsed_seconds``.

    Raises:
        FileNotFoundError: If required model or calibration artifacts are missing.
        ValueError: If loaded artifacts or configuration parameters are invalid.
        AssertionError: If ``late_rate`` increases as ``R`` increases on either split.
    """
    t0 = time.perf_counter()
    if subset not in SUBSETS:
        raise ValueError(f"Invalid subset {subset!r}; expected one of {SUBSETS}.")

    eval_ratios = [float(r) for r in cost_ratios]
    if not eval_ratios:
        raise ValueError("cost_ratios must not be empty.")
    sweep_grid = build_cost_ratio_grid(r_min=float(R_MIN), r_max=float(R_MAX), step=sweep_step)

    sub_lower = subset.lower()
    target_model_dir = model_dir if model_dir is not None else MODELS_DIR / sub_lower

    prepared = build_standard_dataset(subset=subset, fit_on=subset)

    cnn_ckpt_path = target_model_dir / "cnn.pt"
    cnn_model, cnn_config = load_cnn(cnn_ckpt_path)
    _validate_cnn_checkpoint(
        model=cnn_model,
        config=cnn_config,
        n_features=len(prepared.features),
        checkpoint_path=cnn_ckpt_path,
    )

    cal_path = target_model_dir / "calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"CNN calibration file not found: {cal_path}")
    cal_data = load_json(cal_path)
    if not isinstance(cal_data, Mapping) or not isinstance(cal_data.get("s_lower"), Mapping):
        raise ValueError(f"Calibration file {cal_path} must contain a mapping 's_lower'.")
    s_lower = cal_data["s_lower"]

    lgbm_path = target_model_dir / "lgbm_point.txt"
    lgbm_booster = load_booster(lgbm_path)

    eval_sets: list[tuple[str, dict[str, Any], Any]] = [
        ("test_last", prepared.splits["test"], prepared.tabular("test")),
        ("holdout", prepared.holdout(), prepared.tabular("holdout")),
    ]

    records: list[dict[str, Any]] = []
    sweep_payload: dict[str, list[dict[str, Any]]] = {}
    split_counts: dict[str, int] = {}

    for split_label, split_data, x_tab in eval_sets:
        y_true = np.asarray(split_data["y"], dtype=np.float64)
        split_counts[split_label] = int(y_true.size)

        q_preds = predict_quantiles(cnn_model, split_data["X"])
        lower_curve = apply_lower_quantile_shifts(q_preds, s_lower, quantiles=QUANTILES)

        for r_val in eval_ratios:
            dec_rul = decision_rul(lower_curve, r_val)
            metrics = compute_decision_metrics(y_true, dec_rul)
            records.append(
                round_floats(
                    {
                        "model": "cnn_quantile",
                        "subset": subset,
                        "split": split_label,
                        "R": r_val,
                        "tau": decision_quantile(r_val),
                        **metrics,
                    }
                )
            )

        lgbm_yhat = np.asarray(lgbm_booster.predict(x_tab), dtype=np.float64)
        lgbm_metrics = compute_decision_metrics(y_true, lgbm_yhat)
        records.append(
            round_floats(
                {
                    "model": "lgbm",
                    "subset": subset,
                    "split": split_label,
                    "R": None,
                    "tau": None,
                    **lgbm_metrics,
                }
            )
        )

        raw_sweep_rows: list[dict[str, Any]] = []
        for r_val in sweep_grid:
            dec_rul = decision_rul(lower_curve, r_val)
            metrics = compute_decision_metrics(y_true, dec_rul)
            raw_sweep_rows.append(
                {
                    "R": float(r_val),
                    "tau": decision_quantile(r_val),
                    "critical_miss_rate": metrics["critical_miss_rate"],
                    "late_rate": metrics["late_rate"],
                    "pull_now_share": metrics["pull_now_share"],
                    "pull_now_recall": metrics["pull_now_recall"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "mean_decision_rul": metrics["mean_decision_rul"],
                }
            )

        # Invariant from SPEC §10: lower_curve is monotone non-decreasing in tau and
        # tau*(R) is non-increasing in R, so decision RUL and late_rate cannot increase with R.
        late_rates = [float(row["late_rate"]) for row in raw_sweep_rows]
        assert all(
            curr <= prev for prev, curr in zip(late_rates, late_rates[1:], strict=False)
        ), f"late_rate increased with R on {split_label}: {late_rates}"

        sweep_payload[split_label] = [round_floats(row) for row in raw_sweep_rows]

    metrics_payload: dict[str, Any] = {
        "subset": subset,
        "actions": list(ACTIONS),
        "eval_cost_ratios": [float(r) for r in eval_ratios],
        "sweep_step": float(sweep_step),
        "records": records,
        "sweep": sweep_payload,
    }

    metrics_stem = f"decision_{sub_lower}"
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
    cm_fig_path = plot_decision_confusion(
        records,
        path=target_figures_dir / f"decision_confusion_{sub_lower}.png",
        subset=subset,
        split="holdout",
        cost_ratios=eval_ratios,
    )
    vs_r_fig_path = plot_decision_vs_r(
        sweep_payload,
        path=target_figures_dir / f"decision_vs_R_{sub_lower}.png",
        subset=subset,
        split_counts=split_counts,
    )

    elapsed = round(time.perf_counter() - t0, 4)
    logger.info(
        "Completed decision evaluation on %s in %.2f s (%d records, %d sweep points/split)",
        subset,
        elapsed,
        len(records),
        len(sweep_grid),
    )
    return {
        **metrics_payload,
        "metrics_path": str(metrics_path),
        "figure_paths": [str(cm_fig_path), str(vs_r_fig_path)],
        "elapsed_seconds": elapsed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for cost-aware decision-level evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate AeroGuard maintenance decisions across cost ratios R."
    )
    parser.add_argument(
        "--subset",
        default=SUBSETS[0],
        choices=SUBSETS,
        help=f"C-MAPSS subset to evaluate on (default: {SUBSETS[0]}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for decision-level evaluation and plotting."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    result = run_evaluate_decisions(subset=args.subset)

    table_md = records_to_markdown(
        result["records"],
        columns=[
            "split",
            "model",
            "R",
            "tau",
            "n",
            "accuracy",
            "macro_f1",
            "pull_now_recall",
            "critical_miss_rate",
            "late_rate",
            "mean_decision_rul",
        ],
        headers=[
            "Split",
            "Model",
            "R",
            "tau*",
            "N",
            "Accuracy",
            "Macro-F1",
            "PULL Rec",
            "Crit Miss",
            "Late Rate",
            "Mean Dec RUL",
        ],
        pct_columns=("accuracy", "pull_now_recall", "critical_miss_rate", "late_rate"),
    )

    print(
        f"Decision evaluation complete ({result['subset']}, "
        f"runtime={result['elapsed_seconds']:.2f} s):"
    )
    print(table_md)
    print(f"\nSaved metrics JSON: {result['metrics_path']}")
    for fig_path in result["figure_paths"]:
        print(f"Saved figure: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
