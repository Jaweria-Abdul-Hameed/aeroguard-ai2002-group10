"""Exploratory data analysis (EDA) script for the NASA C-MAPSS dataset.

Generates the six dataset-chapter figures in ``reports/figures/`` and the
machine-readable summary ``reports/metrics/eda_summary.json`` used by
``docs/DATASET.md`` and the final report. All analytical statistics (sensor
standard deviations, low-variance filtering check, RUL correlations, sensor
trends, and operating-setting scatter samples) are computed strictly from
training data and persisted engine splits—never fitted on the official test set.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import (  # noqa: E402
    EXPECTED_ROWS,
    FD001_DROP_SENSORS,
    FEATURES_14,
    FIG_DPI,
    FIGURES_DIR,
    METRICS_DIR,
    RAW_COLUMNS,
    RUL_CAP,
    SEED,
    SENSOR_INFO,
    SETTINGS,
    SUBSETS,
)
from aeroguard.data import (  # noqa: E402
    add_train_targets,
    filter_engines,
    get_splits,
    load_raw,
    load_test_rul,
)
from aeroguard.utils import ensure_dir, round_floats, save_json, set_seed, timestamp  # noqa: E402

logger = logging.getLogger(__name__)

STD_THRESHOLD: float = 0.01
FLOOR_STD: float = 1e-6
N_TREND_ENGINES: int = 5
SETTINGS_SAMPLE_SIZE: int = 5000
HIST_BIN_WIDTH: int = 15

_COLOR_PRIMARY = "#1976D2"
_COLOR_DROPPED = "#C62828"
_COLOR_ACCENT = "#EF6C00"
_COLOR_NEUTRAL = "#455A64"


def _lifetime_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute min, mean, median, max, and std of engine lifetimes in cycles."""
    lifetimes = df.groupby("engine_id")["cycle"].max()
    return {
        "n_engines": int(lifetimes.shape[0]),
        "min": int(lifetimes.min()),
        "mean": float(lifetimes.mean()),
        "median": float(lifetimes.median()),
        "max": int(lifetimes.max()),
        "std": float(lifetimes.std(ddof=1)),
    }


def _compute_eda_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load training data and compute all summary statistics for EDA and JSON output."""
    subset_counts: dict[str, dict[str, int]] = {}
    test_rul_stats: dict[str, dict[str, Any]] = {}

    for subset in SUBSETS:
        df_train = load_raw(subset, "train")
        df_test = load_raw(subset, "test")
        rul_test = load_test_rul(subset)

        counts = {
            "train_rows": int(len(df_train)),
            "test_rows": int(len(df_test)),
            "train_engines": int(df_train["engine_id"].nunique()),
            "test_engines": int(df_test["engine_id"].nunique()),
            "rul_rows": int(len(rul_test)),
        }
        expected = EXPECTED_ROWS[subset]
        if (
            counts["train_rows"] != expected["train"]
            or counts["test_rows"] != expected["test"]
            or counts["train_engines"] != expected["train_engines"]
            or counts["test_engines"] != expected["test_engines"]
        ):
            logger.warning("Row/engine count mismatch for %s: %s vs %s", subset, counts, expected)
        subset_counts[subset] = counts

        test_rul_stats[subset] = {
            "n_engines": int(len(rul_test)),
            "min": int(rul_test.min()),
            "mean": float(rul_test.mean()),
            "median": float(rul_test.median()),
            "max": int(rul_test.max()),
            "std": float(rul_test.std(ddof=1)),
        }

    df_fd001_train = add_train_targets(load_raw("FD001", "train"), cap=RUL_CAP)
    splits_fd001 = get_splits("FD001")
    df_fd001_train_split = filter_engines(df_fd001_train, splits_fd001["train"])

    df_fd002_train = load_raw("FD002", "train")
    splits_fd002 = get_splits("FD002")
    df_fd002_train_split = filter_engines(df_fd002_train, splits_fd002["train"])

    splits_summary: dict[str, dict[str, dict[str, int]]] = {}
    for subset_name, df_all, split_dict in (
        ("FD001", df_fd001_train, splits_fd001),
        ("FD002", df_fd002_train, splits_fd002),
    ):
        splits_summary[subset_name] = {}
        for split_key, engine_ids in split_dict.items():
            sub_df = filter_engines(df_all, engine_ids)
            splits_summary[subset_name][split_key] = {
                "engines": int(len(engine_ids)),
                "rows": int(len(sub_df)),
            }

    lifetimes_all = _lifetime_stats(df_fd001_train)
    lifetimes_train_split = _lifetime_stats(df_fd001_train_split)
    fd001_lifetimes = {
        **lifetimes_all,
        "train_split": lifetimes_train_split,
    }

    sensor_cols_21 = [col for col in RAW_COLUMNS if col.startswith("sensor_")]
    raw_stds = df_fd001_train_split[sensor_cols_21].std(ddof=1)
    # Clamp IEEE-754 cancellation noise on truly constant (single-unique-value) channels.
    sensor_stds = pd.Series(
        {
            col: 0.0 if df_fd001_train_split[col].nunique() <= 1 else float(raw_stds[col])
            for col in sensor_cols_21
        }
    )
    low_variance_sensors = [
        int(col.split("_")[1])
        for col, std_val in sensor_stds.items()
        if float(std_val) < STD_THRESHOLD
    ]
    matches_config = low_variance_sensors == list(FD001_DROP_SENSORS)
    if not matches_config:
        logger.warning(
            "Low-variance sensors %s differ from config FD001_DROP_SENSORS %s; "
            "keeping config list from SPEC.",
            low_variance_sensors,
            list(FD001_DROP_SENSORS),
        )

    rul_correlations = (
        df_fd001_train_split[FEATURES_14]
        .corrwith(df_fd001_train_split["rul"])
        .sort_values()
    )

    summary = {
        "generated_at": timestamp(),
        "subsets": subset_counts,
        "splits": splits_summary,
        "fd001_lifetimes": fd001_lifetimes,
        "std_threshold": STD_THRESHOLD,
        "std_ddof": 1,
        "fd001_sensor_std_train_split": {col: float(val) for col, val in sensor_stds.items()},
        "low_variance_sensors": low_variance_sensors,
        "config_drop_sensors": list(FD001_DROP_SENSORS),
        "drop_sensors_match_config": bool(matches_config),
        "kept_features_14": list(FEATURES_14),
        "fd001_rul_correlations_train_split": {
            col: float(val) for col, val in rul_correlations.items()
        },
        "test_rul_stats": test_rul_stats,
    }

    plot_context = {
        "df_fd001_train": df_fd001_train,
        "df_fd001_train_split": df_fd001_train_split,
        "df_fd002_train_split": df_fd002_train_split,
        "splits_fd001": splits_fd001,
        "sensor_stds": sensor_stds,
        "rul_correlations": rul_correlations,
        "lifetimes_all": lifetimes_all,
    }
    return round_floats(summary, ndigits=4), plot_context


def plot_lifetimes_fd001(
    df_fd001_train: pd.DataFrame,
    lifetime_stats: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plot histogram of FD001 training engine lifetimes and save to ``out_path``."""
    lifetimes = df_fd001_train.groupby("engine_id")["cycle"].max()
    bins = np.arange(
        (int(lifetimes.min()) // HIST_BIN_WIDTH) * HIST_BIN_WIDTH,
        int(lifetimes.max()) + HIST_BIN_WIDTH + 1,
        HIST_BIN_WIDTH,
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    counts, _, _ = ax.hist(
        lifetimes,
        bins=bins,
        color=_COLOR_PRIMARY,
        edgecolor="white",
        alpha=0.85,
        label=(
            f"Engine lifetimes (N={lifetime_stats['n_engines']}, "
            f"min={lifetime_stats['min']}, max={lifetime_stats['max']} cycles)"
        ),
    )
    ax.axvline(
        lifetime_stats["mean"],
        color=_COLOR_DROPPED,
        linestyle="--",
        linewidth=1.8,
        label=f"Mean = {lifetime_stats['mean']:.1f} cycles",
    )
    ax.axvline(
        lifetime_stats["median"],
        color=_COLOR_ACCENT,
        linestyle="-.",
        linewidth=1.8,
        label=f"Median = {lifetime_stats['median']:.1f} cycles",
    )
    ax.set_ylim(0, float(counts.max()) * 1.22)
    ax.set_title("FD001 Training Engine Lifetimes (100 Run-to-Failure Engines)")
    ax.set_xlabel("Engine Lifetime (cycles)")
    ax.set_ylabel("Number of Engines (count)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_sensor_trends_fd001(
    df_fd001_train_split: pd.DataFrame,
    train_engine_ids: list[int],
    out_path: Path,
) -> Path:
    """Plot raw ``FEATURES_14`` trajectories vs. reversed ``rul_raw`` for 5 train engines."""
    selected_ids = sorted(train_engine_ids)[:N_TREND_ENGINES]
    sub_df = df_fd001_train_split[df_fd001_train_split["engine_id"].isin(selected_ids)]
    max_rul = int(sub_df["rul_raw"].max())

    fig, axes = plt.subplots(5, 3, figsize=(15, 16), sharex=True)
    axes_flat = axes.ravel()
    cmap = plt.get_cmap("tab10")

    for idx, sensor in enumerate(FEATURES_14):
        ax = axes_flat[idx]
        symbol, _, unit = SENSOR_INFO[sensor]
        for eng_idx, eng_id in enumerate(selected_ids):
            eng_df = sub_df[sub_df["engine_id"] == eng_id]
            ax.plot(
                eng_df["rul_raw"],
                eng_df[sensor],
                color=cmap(eng_idx),
                linewidth=1.1,
                alpha=0.85,
                label=f"Engine {eng_id} (T={int(eng_df['cycle'].max())} cyc)",
            )
        ax.axvline(
            RUL_CAP,
            color=_COLOR_NEUTRAL,
            linestyle="--",
            linewidth=1.1,
            label=f"RUL cap ({RUL_CAP} cyc)",
        )
        ax.set_title(f"{sensor} — {symbol}", fontsize=10.5)
        ax.set_ylabel(f"{symbol} ({unit})", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)
        # Ensure the bottom-most active subplot above the empty legend cell shows x ticks.
        if idx >= len(FEATURES_14) - 3:
            ax.set_xlabel("Cycles to Failure, rul_raw (cycles)", fontsize=9.5)
            ax.tick_params(labelbottom=True)

    # Invert the shared x-axis exactly once so 0 cycles-to-failure is on the right.
    axes_flat[0].set_xlim(max_rul + 5, -5)

    legend_ax = axes_flat[-1]
    handles, labels = axes_flat[0].get_legend_handles_labels()
    legend_ax.axis("off")
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        frameon=True,
        title=f"FD001 Train-Split Engines (n={N_TREND_ENGINES})",
        fontsize=9.5,
        title_fontsize=10,
    )

    fig.suptitle(
        "FD001 Raw Sensor Trajectories vs. Cycles to Failure (14 Retained Sensors)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_sensor_std_fd001(sensor_stds: pd.Series, out_path: Path) -> Path:
    """Plot log-scale bar chart of all 21 sensor standard deviations on FD001 train split."""
    sensor_names = list(sensor_stds.index)
    sensor_nums = [int(name.split("_")[1]) for name in sensor_names]
    drop_set = set(FD001_DROP_SENSORS)

    raw_vals = sensor_stds.to_numpy(dtype=float)
    plot_vals = np.maximum(raw_vals, FLOOR_STD)
    x_pos = np.arange(len(sensor_names))

    kept_mask = np.array([num not in drop_set for num in sensor_nums])
    drop_mask = ~kept_mask

    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    ax.bar(
        x_pos[kept_mask],
        plot_vals[kept_mask],
        color=_COLOR_PRIMARY,
        edgecolor="white",
        label=f"Retained ({int(kept_mask.sum())} sensors, std ≥ {STD_THRESHOLD})",
    )
    ax.bar(
        x_pos[drop_mask],
        plot_vals[drop_mask],
        color=_COLOR_DROPPED,
        edgecolor="white",
        label=f"Dropped ({int(drop_mask.sum())} sensors, std < {STD_THRESHOLD})",
    )
    ax.axhline(
        STD_THRESHOLD,
        color="#212121",
        linestyle="--",
        linewidth=1.6,
        label=f"Selection threshold (std = {STD_THRESHOLD})",
    )

    ax.set_yscale("log")
    ax.set_ylim(FLOOR_STD * 0.4, max(float(plot_vals.max()) * 25.0, 500.0))

    for pos, raw_val, plot_val in zip(x_pos, raw_vals, plot_vals, strict=True):
        if raw_val <= FLOOR_STD:
            ax.text(
                pos,
                plot_val * 1.35,
                "0.0",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=_COLOR_DROPPED,
                fontweight="bold",
            )
        elif raw_val < STD_THRESHOLD:
            ax.text(
                pos,
                plot_val * 1.35,
                f"{raw_val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=_COLOR_DROPPED,
                fontweight="bold",
            )

    tick_labels = [
        f"S{num} ({SENSOR_INFO[name][0]})"
        for num, name in zip(sensor_nums, sensor_names, strict=True)
    ]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_title("FD001 Sensor Standard Deviation on Train Split (70 Engines, 14,407 Rows)")
    ax.set_xlabel("Sensor Channel (index and physical symbol)")
    ax.set_ylabel("Standard Deviation, raw sensor units (log scale)")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", frameon=True)
    fig.text(
        0.015,
        0.01,
        f"Note: exact zero-variance sensors sit at floor {FLOOR_STD:.0e} and are labeled '0.0'.",
        fontsize=8.5,
        color=_COLOR_NEUTRAL,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_rul_correlation_fd001(rul_correlations: pd.Series, out_path: Path) -> Path:
    """Plot horizontal bar chart of Pearson correlation between ``FEATURES_14`` and capped RUL."""
    sorted_corr = rul_correlations.sort_values(ascending=True)
    y_pos = np.arange(len(sorted_corr))
    values = sorted_corr.to_numpy(dtype=float)

    neg_mask = values < 0
    pos_mask = ~neg_mask

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(
        y_pos[neg_mask],
        values[neg_mask],
        color=_COLOR_DROPPED,
        alpha=0.88,
        label="Negative correlation (sensor rises as RUL falls)",
    )
    ax.barh(
        y_pos[pos_mask],
        values[pos_mask],
        color=_COLOR_PRIMARY,
        alpha=0.88,
        label="Positive correlation (sensor falls as RUL falls)",
    )
    ax.axvline(0.0, color="#212121", linewidth=1.0)

    for pos, val in zip(y_pos, values, strict=True):
        offset = -0.02 if val < 0 else 0.02
        ha = "right" if val < 0 else "left"
        ax.text(pos * 0 + val + offset, pos, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)

    y_labels = [
        f"{sensor} ({SENSOR_INFO[sensor][0]}, {SENSOR_INFO[sensor][2]})"
        for sensor in sorted_corr.index
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlim(-0.98, 0.98)
    ax.set_title(
        f"Pearson Correlation of FEATURES_14 with Capped RUL (FD001 Train Split, cap={RUL_CAP} cyc)"
    )
    ax.set_xlabel("Pearson Correlation Coefficient, r (dimensionless)")
    ax.set_ylabel("Retained Sensor Channel")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_rul_target(
    df_fd001_train_split: pd.DataFrame,
    engine_id: int,
    out_path: Path,
) -> Path:
    """Plot raw vs. piecewise-linear capped RUL over cycles for one FD001 train engine."""
    eng_df = df_fd001_train_split[df_fd001_train_split["engine_id"] == engine_id].sort_values(
        "cycle"
    )
    lifetime = int(eng_df["cycle"].max())
    knee_cycle = max(1, lifetime - RUL_CAP)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(
        eng_df["cycle"],
        eng_df["rul_raw"],
        color=_COLOR_NEUTRAL,
        linestyle="--",
        linewidth=1.8,
        label=f"Raw linear RUL (rul_raw = {lifetime} - cycle)",
    )
    ax.plot(
        eng_df["cycle"],
        eng_df["rul"],
        color=_COLOR_PRIMARY,
        linewidth=2.5,
        label=f"Capped RUL target (min(rul_raw, {RUL_CAP}))",
    )
    ax.axhline(
        RUL_CAP,
        color=_COLOR_DROPPED,
        linestyle=":",
        linewidth=1.4,
        label=f"RUL_CAP = {RUL_CAP} cycles",
    )
    ax.axvline(
        knee_cycle,
        color=_COLOR_ACCENT,
        linestyle="-.",
        linewidth=1.3,
        label=f"Cap plateau knee (cycle {knee_cycle}, RUL={RUL_CAP})",
    )

    ax.set_title(f"Raw vs. Capped RUL Target (FD001 Train Engine {engine_id}, T={lifetime} cycles)")
    ax.set_xlabel("Operating Time (cycles)")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_xlim(1, lifetime)
    ax.set_ylim(0, int(eng_df["rul_raw"].max()) + 12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def plot_settings_fd001_vs_fd002(
    df_fd001_train_split: pd.DataFrame,
    df_fd002_train_split: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot scatter of ``setting_1`` vs. ``setting_2`` comparing FD001 and FD002 train rows."""
    rng = np.random.default_rng(SEED)
    idx1 = rng.choice(len(df_fd001_train_split), size=SETTINGS_SAMPLE_SIZE, replace=False)
    idx2 = rng.choice(len(df_fd002_train_split), size=SETTINGS_SAMPLE_SIZE, replace=False)
    sample1 = df_fd001_train_split.iloc[idx1]
    sample2 = df_fd002_train_split.iloc[idx2]

    s1_col, s2_col = SETTINGS[0], SETTINGS[1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))

    ax1.scatter(
        sample1[s1_col],
        sample1[s2_col],
        s=10,
        alpha=0.45,
        color=_COLOR_DROPPED,
        label=f"FD001 train sample (n={SETTINGS_SAMPLE_SIZE:,})",
    )
    ax1.set_ylim(-0.0007, 0.00085)
    ax1.set_title("FD001: Single Sea-Level Operating Condition")
    ax1.set_xlabel(f"{s1_col} (altitude-related, raw setting units)")
    ax1.set_ylabel(f"{s2_col} (Mach-related, raw setting units)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True)

    ax2.scatter(
        sample2[s1_col],
        sample2[s2_col],
        s=28,
        alpha=0.4,
        color=_COLOR_PRIMARY,
        label=f"FD002 train sample: 6 clusters (n={SETTINGS_SAMPLE_SIZE:,})",
    )
    ax2.scatter(
        sample1[s1_col],
        sample1[s2_col],
        s=20,
        marker="x",
        alpha=0.85,
        color=_COLOR_DROPPED,
        label="FD001 cluster near (0, 0)",
    )
    ax2.set_ylim(-0.08, 1.05)
    ax2.set_title("FD002: Six Operating Regimes vs. FD001 Overlay")
    ax2.set_xlabel(f"{s1_col} (altitude-related, raw setting units)")
    ax2.set_ylabel(f"{s2_col} (Mach-related, raw setting units)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Operating Condition Comparison: FD001 (1 Regime) vs. FD002 (6 Regimes)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return out_path


def run_eda() -> Path:
    """Compute EDA statistics, write ``eda_summary.json``, and save all 6 EDA figures.

    Returns:
        Path to the written ``eda_summary.json`` file.
    """
    set_seed(SEED)
    ensure_dir(FIGURES_DIR)
    ensure_dir(METRICS_DIR)

    summary, ctx = _compute_eda_artifacts()
    summary_path = save_json(summary, METRICS_DIR / "eda_summary.json")

    first_train_engine = sorted(ctx["splits_fd001"]["train"])[0]
    figure_paths = [
        plot_lifetimes_fd001(
            ctx["df_fd001_train"],
            ctx["lifetimes_all"],
            FIGURES_DIR / "eda_lifetimes_fd001.png",
        ),
        plot_sensor_trends_fd001(
            ctx["df_fd001_train_split"],
            ctx["splits_fd001"]["train"],
            FIGURES_DIR / "eda_sensor_trends_fd001.png",
        ),
        plot_sensor_std_fd001(
            ctx["sensor_stds"],
            FIGURES_DIR / "eda_sensor_std_fd001.png",
        ),
        plot_rul_correlation_fd001(
            ctx["rul_correlations"],
            FIGURES_DIR / "eda_rul_correlation_fd001.png",
        ),
        plot_rul_target(
            ctx["df_fd001_train_split"],
            first_train_engine,
            FIGURES_DIR / "eda_rul_target.png",
        ),
        plot_settings_fd001_vs_fd002(
            ctx["df_fd001_train_split"],
            ctx["df_fd002_train_split"],
            FIGURES_DIR / "eda_settings_fd001_vs_fd002.png",
        ),
    ]

    print(f"Saved EDA summary: {summary_path}")
    print(
        f"Dropped-sensor check (std < {STD_THRESHOLD}): "
        f"{summary['low_variance_sensors']} == config {summary['config_drop_sensors']} "
        f"-> match={summary['drop_sensors_match_config']}"
    )
    for fig_path in figure_paths:
        print(f"Saved figure: {fig_path}")
    return summary_path


def main() -> int:
    """Run the AeroGuard exploratory data analysis pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_eda()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
