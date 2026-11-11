"""Reusable Matplotlib plotting helpers for AeroGuard evaluation figures.

Configures the non-interactive ``Agg`` backend before importing ``pyplot`` so
all training, evaluation, and reporting pipelines can safely generate figures
at ``FIG_DPI`` on headless machines without leaving open figure handles.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402

from aeroguard.config import ACTION_COLORS, FIG_DPI, PLAN_THRESHOLD, PULL_THRESHOLD  # noqa: E402
from aeroguard.utils import ensure_dir  # noqa: E402

logger = logging.getLogger(__name__)

__all__ = [
    "plot_engine_trajectory",
    "plot_error_hist",
    "plot_pred_vs_true",
    "savefig",
]

_COLOR_PRIMARY = "#1976D2"
_COLOR_DECISION = "#EF6C00"
_COLOR_TRUE = "#212121"
_AXIS_PAD_FRAC = 0.06
_HIST_MIN_BINS = 10
_HIST_MAX_BINS = 32
_HIST_RIGHT_PAD_FRAC = 0.25


def _as_1d_float(values: ArrayLike, name: str) -> np.ndarray:
    """Convert an array-like input to a non-empty 1D float64 array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def savefig(fig: Figure, path: str | Path) -> Path:
    """Apply tight layout, save a Matplotlib figure at ``FIG_DPI``, and close it.

    Args:
        fig: Matplotlib ``Figure`` instance to save and close.
        path: Destination image path (missing parent directories are created).

    Returns:
        Resolved ``Path`` written to disk.
    """
    target = Path(path)
    ensure_dir(target.parent)
    fig.tight_layout()
    fig.savefig(target, dpi=FIG_DPI)
    plt.close(fig)
    logger.debug("Saved figure to %s (dpi=%d)", target, FIG_DPI)
    return target


def plot_pred_vs_true(
    y: ArrayLike,
    yhat: ArrayLike,
    title: str,
    path: str | Path,
    lo: ArrayLike | None = None,
    hi: ArrayLike | None = None,
) -> Path:
    """Plot predicted RUL against true RUL with a diagonal ``y = x`` reference line.

    Optionally displays vertical interval bars ``[lo, hi]`` around each point.

    Args:
        y: Ground-truth RUL values in cycles of shape ``(N,)``.
        yhat: Predicted RUL values in cycles of shape ``(N,)``.
        title: Figure title string.
        path: Destination PNG path.
        lo: Optional lower prediction interval bounds of shape ``(N,)``.
        hi: Optional upper prediction interval bounds of shape ``(N,)``.

    Returns:
        Path to the saved PNG figure.

    Raises:
        ValueError: If inputs are empty, non-1D, have mismatched shapes, or only
            one of ``lo`` / ``hi`` is supplied.
    """
    if (lo is None) != (hi is None):
        raise ValueError("Both 'lo' and 'hi' must be provided together.")

    y_arr = _as_1d_float(y, "y")
    yhat_arr = _as_1d_float(yhat, "yhat")
    if y_arr.shape != yhat_arr.shape:
        raise ValueError(f"Shape mismatch: y {y_arr.shape} vs yhat {yhat_arr.shape}.")

    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    bound_arrays = [y_arr, yhat_arr]

    if lo is not None and hi is not None:
        lo_arr = _as_1d_float(lo, "lo")
        hi_arr = _as_1d_float(hi, "hi")
        if lo_arr.shape != y_arr.shape or hi_arr.shape != y_arr.shape:
            raise ValueError(
                f"Shape mismatch: expected {y_arr.shape}, got lo {lo_arr.shape}, hi {hi_arr.shape}."
            )
        yerr_low = np.maximum(0.0, yhat_arr - lo_arr)
        yerr_high = np.maximum(0.0, hi_arr - yhat_arr)
        ax.errorbar(
            y_arr,
            yhat_arr,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            markersize=4.5,
            color=_COLOR_PRIMARY,
            ecolor=_COLOR_PRIMARY,
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.75,
            label="Predictions (with interval)",
        )
        bound_arrays.extend([lo_arr, hi_arr])
    else:
        ax.scatter(
            y_arr,
            yhat_arr,
            s=28,
            color=_COLOR_PRIMARY,
            edgecolors="white",
            linewidth=0.4,
            alpha=0.78,
            label="Predictions",
        )

    all_vals = np.concatenate(bound_arrays)
    vmin = float(np.min(all_vals))
    vmax = float(np.max(all_vals))
    pad = max(2.0, _AXIS_PAD_FRAC * (vmax - vmin))
    lim_low = min(0.0, vmin) - pad
    lim_high = vmax + pad

    ax.plot(
        [lim_low, lim_high],
        [lim_low, lim_high],
        color=_COLOR_TRUE,
        linestyle="--",
        linewidth=1.5,
        label="Ideal (y = x)",
    )
    ax.set_xlim(lim_low, lim_high)
    ax.set_ylim(lim_low, lim_high)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)
    return savefig(fig, path)


def plot_error_hist(
    errors: ArrayLike,
    title: str,
    path: str | Path,
) -> Path:
    """Plot a histogram of prediction errors ``d = yhat - y`` with zero line.

    Draws a dashed vertical line at ``0`` and annotates the positive side with
    ``"late →"`` (over-predicted RUL, indicating late removal risk).

    Args:
        errors: Prediction error array ``yhat - y`` in cycles of shape ``(N,)``.
        title: Figure title string.
        path: Destination PNG path.

    Returns:
        Path to the saved PNG figure.

    Raises:
        ValueError: If ``errors`` is empty or not 1D.
    """
    err_arr = _as_1d_float(errors, "errors")
    n_bins = min(_HIST_MAX_BINS, max(_HIST_MIN_BINS, int(np.ceil(np.sqrt(err_arr.size) * 1.5))))

    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    counts, _, _ = ax.hist(
        err_arr,
        bins=n_bins,
        color=_COLOR_PRIMARY,
        edgecolor="white",
        alpha=0.85,
        label=f"Errors (n={err_arr.size})",
    )
    ax.axvline(
        0.0,
        color=_COLOR_TRUE,
        linestyle="--",
        linewidth=1.6,
        label="Zero error (d = 0)",
    )

    x_min, x_max = ax.get_xlim()
    x_min = min(float(x_min), -2.0)
    x_max = max(float(x_max), max(2.0, _HIST_RIGHT_PAD_FRAC * abs(x_min)))
    ax.set_xlim(x_min, x_max)

    max_count = float(np.max(counts)) if counts.size > 0 else 1.0
    ax.set_ylim(0.0, max(1.0, max_count * 1.22))

    x_span = x_max - x_min
    ax.text(
        0.02 * x_span,
        0.94,
        "late →",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        color=ACTION_COLORS["PULL NOW"],
        fontsize=10,
        fontweight="bold",
    )

    legend_loc = "upper left" if abs(x_min) >= 0.35 * x_span else "upper right"
    ax.set_title(title)
    ax.set_xlabel("Prediction Error, d = ŷ − y (cycles)")
    ax.set_ylabel("Count (windows)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc=legend_loc, frameon=True)
    return savefig(fig, path)


def plot_engine_trajectory(
    ax: Axes,
    cycles: ArrayLike,
    true_rul: ArrayLike,
    q50: ArrayLike,
    lo: ArrayLike | None = None,
    hi: ArrayLike | None = None,
    decision: ArrayLike | None = None,
) -> Axes:
    """Plot a single engine's RUL trajectory, interval, and decision thresholds.

    Draws true RUL, predicted median ``q50``, optional ``[lo, hi]`` shaded band,
    optional cost-aware decision RUL curve, and horizontal action thresholds at
    ``PULL_THRESHOLD`` and ``PLAN_THRESHOLD`` colored with ``ACTION_COLORS``.

    Args:
        ax: Target Matplotlib ``Axes`` to draw onto.
        cycles: Flight cycle indices of shape ``(T,)``.
        true_rul: True RUL values in cycles of shape ``(T,)``.
        q50: Predicted median RUL values in cycles of shape ``(T,)``.
        lo: Optional lower interval bounds of shape ``(T,)``.
        hi: Optional upper interval bounds of shape ``(T,)``.
        decision: Optional cost-aware decision RUL curve of shape ``(T,)``.

    Returns:
        The populated Matplotlib ``Axes`` instance.

    Raises:
        ValueError: If array inputs are empty, non-1D, have mismatched shapes,
            or only one of ``lo`` / ``hi`` is provided.
    """
    if (lo is None) != (hi is None):
        raise ValueError("Both 'lo' and 'hi' must be provided together.")

    cyc_arr = _as_1d_float(cycles, "cycles")
    true_arr = _as_1d_float(true_rul, "true_rul")
    q50_arr = _as_1d_float(q50, "q50")
    if true_arr.shape != cyc_arr.shape or q50_arr.shape != cyc_arr.shape:
        raise ValueError(
            f"Shape mismatch: cycles {cyc_arr.shape}, true_rul {true_arr.shape}, "
            f"q50 {q50_arr.shape}."
        )

    y_arrays = [true_arr, q50_arr]

    if lo is not None and hi is not None:
        lo_arr = _as_1d_float(lo, "lo")
        hi_arr = _as_1d_float(hi, "hi")
        if lo_arr.shape != cyc_arr.shape or hi_arr.shape != cyc_arr.shape:
            raise ValueError(
                f"Shape mismatch: expected {cyc_arr.shape}, "
                f"got lo {lo_arr.shape}, hi {hi_arr.shape}."
            )
        ax.fill_between(
            cyc_arr,
            lo_arr,
            hi_arr,
            color=_COLOR_PRIMARY,
            alpha=0.22,
            label="Prediction interval",
        )
        y_arrays.extend([lo_arr, hi_arr])

    ax.plot(
        cyc_arr,
        true_arr,
        color=_COLOR_TRUE,
        linestyle="--",
        linewidth=1.8,
        label="True RUL",
    )
    ax.plot(
        cyc_arr,
        q50_arr,
        color=_COLOR_PRIMARY,
        linewidth=2.0,
        label="Median RUL (q50)",
    )

    if decision is not None:
        dec_arr = _as_1d_float(decision, "decision")
        if dec_arr.shape != cyc_arr.shape:
            raise ValueError(
                f"Shape mismatch: cycles {cyc_arr.shape} vs decision {dec_arr.shape}."
            )
        ax.plot(
            cyc_arr,
            dec_arr,
            color=_COLOR_DECISION,
            linestyle="-.",
            linewidth=1.8,
            label="Decision RUL",
        )
        y_arrays.append(dec_arr)

    ax.axhline(
        PULL_THRESHOLD,
        color=ACTION_COLORS["PULL NOW"],
        linestyle=":",
        linewidth=1.5,
        label=f"PULL NOW (<= {PULL_THRESHOLD} cyc)",
    )
    ax.axhline(
        PLAN_THRESHOLD,
        color=ACTION_COLORS["PLAN SOON"],
        linestyle=":",
        linewidth=1.5,
        label=f"PLAN SOON (<= {PLAN_THRESHOLD} cyc)",
    )

    y_min = min(0.0, float(np.min(np.concatenate(y_arrays))))
    ax.set_ylim(bottom=y_min)
    ax.set_xlabel("Cycle (flight cycles)")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    return ax
