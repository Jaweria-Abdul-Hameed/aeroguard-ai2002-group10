"""Cross-condition transfer evaluation and domain shift diagnostic pipeline.

Evaluates FD001-trained models zero-shot on unseen C-MAPSS subsets (FD002, FD003,
FD004) under the single-condition FD001 scaler, documenting the breakdown in point
accuracy and interval coverage caused by operating regimes and multiple fault modes
(``docs/SPEC.md`` §11 X1).

Models evaluated:
- Quantile 1D-CNN (M3): median point prediction plus CQR calibrated interval.
- LightGBM (M2): point regression baseline.

Outputs generated:
- ``reports/metrics/cross_condition.json``: Evaluation records with ``track="zero_shot"``.
- ``reports/figures/cross_condition_zero_shot.png``: Grouped bars of RMSE and mean NASA score.
- ``reports/figures/domain_shift_sensor11.png``: Distribution of standardised sensor 11 showing
  the severe operating regime shift between FD001 and FD002.
- ``reports/tables/RESULTS_NOTES.md``: Appends/updates the "Cross-Condition" factual summary.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aeroguard.calibration import apply_cqr_interval  # noqa: E402
from aeroguard.config import (  # noqa: E402
    FEATURES_14,
    FIGURES_DIR,
    INTERVAL_HIGH_Q,
    INTERVAL_LOW_Q,
    MEDIAN_INDEX,
    METRICS_DIR,
    MODELS_DIR,
    QUANTILES,
    SUBSETS,
    TABLES_DIR,
)
from aeroguard.datasets import PreparedData, build_standard_dataset  # noqa: E402
from aeroguard.evaluation import make_record, records_to_markdown, save_metrics  # noqa: E402
from aeroguard.models.cnn import QuantileCNN, load_cnn, predict_quantiles  # noqa: E402
from aeroguard.models.lgbm import load_booster  # noqa: E402
from aeroguard.plotting import savefig  # noqa: E402
from aeroguard.utils import ensure_dir, load_json, round_floats  # noqa: E402

logger = logging.getLogger(__name__)

REFERENCE_FIT_SUBSET: str = "FD001"
ZERO_SHOT_TRACK: str = "zero_shot"
MODEL_CNN: str = "cnn_quantile"
MODEL_LGBM: str = "lgbm"

_COLOR_LGBM: str = "#1976D2"
_COLOR_CNN: str = "#D32F2F"
_COLOR_FD001: str = "#1976D2"
_COLOR_FD002: str = "#E64A19"

__all__ = [
    "evaluate_zero_shot_subsets",
    "load_merge_cross_condition_records",
    "main",
    "parse_args",
    "plot_cross_condition_zero_shot",
    "plot_domain_shift_sensor11",
    "run_cross_condition",
    "update_results_notes",
]


def load_merge_cross_condition_records(
    metrics_path: Path,
    new_records: Sequence[Mapping[str, Any]],
    track: str = ZERO_SHOT_TRACK,
) -> list[dict[str, Any]]:
    """Load existing cross-condition metrics and merge new records for the given track.

    Preserves records from other tracks (e.g., ``regime_aware`` from T032) while
    replacing or appending records for the specified ``track``.

    Args:
        metrics_path: Path to ``reports/metrics/cross_condition.json``.
        new_records: Newly evaluated records to store.
        track: Track label to replace (defaults to ``"zero_shot"``).

    Returns:
        Combined list of metric records ready for serialization.
    """
    retained: list[dict[str, Any]] = []
    if metrics_path.exists():
        try:
            existing_data = load_json(metrics_path)
            if isinstance(existing_data, Mapping) and "records" in existing_data:
                for rec in existing_data["records"]:
                    if isinstance(rec, Mapping) and rec.get("track") != track:
                        retained.append(dict(rec))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read existing %s: %s; starting fresh.", metrics_path, exc)

    merged = list(retained)
    for rec in new_records:
        clean_rec = dict(rec)
        clean_rec["track"] = track
        merged.append(clean_rec)
    return merged


def evaluate_zero_shot_subsets(
    subsets: Sequence[str] = SUBSETS,
    fit_on: str = REFERENCE_FIT_SUBSET,
    model_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, PreparedData]]:
    """Evaluate FD001 CNN and LightGBM zero-shot on test_last of target subsets.

    Args:
        subsets: Target C-MAPSS subset names to evaluate (defaults to all 4).
        fit_on: Training subset used for model weights and scaler (defaults to ``"FD001"``).
        model_dir: Directory containing trained model artifacts. Defaults to
            ``MODELS_DIR / fit_on.lower()``.

    Returns:
        Tuple of ``(records, datasets_map)`` where datasets_map maps each subset
        name to its prepared dataset for reuse in plotting.

    Raises:
        FileNotFoundError: If required model checkpoints or calibration files are missing.
    """
    m_dir = model_dir if model_dir is not None else MODELS_DIR / fit_on.lower()
    cnn_path = m_dir / "cnn.pt"
    calib_path = m_dir / "calibration.json"
    lgbm_path = m_dir / "lgbm_point.txt"

    if not cnn_path.exists():
        raise FileNotFoundError(f"Missing CNN checkpoint at {cnn_path}.")
    if not calib_path.exists():
        raise FileNotFoundError(f"Missing calibration file at {calib_path}.")
    if not lgbm_path.exists():
        raise FileNotFoundError(f"Missing LightGBM booster at {lgbm_path}.")

    cnn_model, _ = load_cnn(cnn_path)
    if not isinstance(cnn_model, QuantileCNN):
        raise TypeError(f"Expected QuantileCNN at {cnn_path}, got {type(cnn_model).__name__}.")

    calib_data = load_json(calib_path)
    s_interval = float(calib_data["s_interval"])
    lgbm_booster = load_booster(lgbm_path)

    lo_idx = QUANTILES.index(INTERVAL_LOW_Q)
    hi_idx = QUANTILES.index(INTERVAL_HIGH_Q)

    records: list[dict[str, Any]] = []
    datasets: dict[str, PreparedData] = {}

    for sub in subsets:
        logger.info("Building dataset for subset %s standardized with %s scaler...", sub, fit_on)
        ds = build_standard_dataset(subset=sub, fit_on=fit_on)
        datasets[sub] = ds

        test_data = ds.splits["test"]
        test_x = test_data["X"]
        test_y = test_data["y"]
        test_uncapped = test_data["y_uncapped"]

        # 1. Evaluate CNN (+ CQR calibrated interval)
        q_preds = predict_quantiles(cnn_model, test_x)
        cnn_med = q_preds[:, MEDIAN_INDEX]
        lo_raw = q_preds[:, lo_idx]
        hi_raw = q_preds[:, hi_idx]
        lo_cal, hi_cal = apply_cqr_interval(lo_raw, cnn_med, hi_raw, s=s_interval, clip_zero=True)

        rec_cnn = make_record(
            model=MODEL_CNN,
            subset=sub,
            split="test_last",
            y=test_y,
            yhat=cnn_med,
            lo=lo_cal,
            hi=hi_cal,
            Q=q_preds,
            y_uncapped=test_uncapped,
            track=ZERO_SHOT_TRACK,
        )
        records.append(rec_cnn)

        # 2. Evaluate LightGBM point
        x_tab = ds.tabular("test")
        lgbm_pred = np.asarray(lgbm_booster.predict(x_tab), dtype=np.float64)

        rec_lgbm = make_record(
            model=MODEL_LGBM,
            subset=sub,
            split="test_last",
            y=test_y,
            yhat=lgbm_pred,
            y_uncapped=test_uncapped,
            track=ZERO_SHOT_TRACK,
        )
        records.append(rec_lgbm)

    return records, datasets


def plot_cross_condition_zero_shot(
    records: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Plot grouped bar charts of RMSE and mean NASA score across subsets.

    Renders a 1-row, 2-column figure comparing Quantile 1D-CNN and LightGBM point
    models on ``test_last`` across FD001, FD002, FD003, and FD004. Uses a log scale
    for wide dynamic ranges and handles infinite / overflowing values explicitly.

    Args:
        records: Evaluation records containing ``model``, ``subset``, ``rmse``,
            and ``nasa_score_mean``.
        path: Destination PNG image path.

    Returns:
        Resolved ``Path`` to the saved figure.
    """
    target_path = Path(path)
    ensure_dir(target_path.parent)

    rec_map: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["model"]), str(r["subset"])): r for r in records if r.get("track") == ZERO_SHOT_TRACK
    }

    subsets = [s for s in SUBSETS if any((m, s) in rec_map for m in (MODEL_LGBM, MODEL_CNN))]
    if not subsets:
        raise ValueError("No matching zero_shot records found for plotting.")

    fig, (ax_rmse, ax_nasa) = plt.subplots(1, 2, figsize=(11.5, 5.0))
    x = np.arange(len(subsets), dtype=float)
    width = 0.35

    # 1. Panel 1: RMSE (flight cycles)
    lgbm_rmse = [float(rec_map.get((MODEL_LGBM, s), {}).get("rmse", float("nan"))) for s in subsets]
    cnn_rmse = [float(rec_map.get((MODEL_CNN, s), {}).get("rmse", float("nan"))) for s in subsets]

    bars_lgbm_rmse = ax_rmse.bar(
        x - width / 2.0,
        lgbm_rmse,
        width,
        label="LightGBM Point",
        color=_COLOR_LGBM,
        edgecolor="white",
    )
    bars_cnn_rmse = ax_rmse.bar(
        x + width / 2.0,
        cnn_rmse,
        width,
        label="Quantile 1D-CNN (CQR)",
        color=_COLOR_CNN,
        edgecolor="white",
    )

    ax_rmse.set_yscale("log")
    ax_rmse.set_ylim(bottom=5.0, top=60000.0)
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(subsets, fontsize=10, fontweight="bold")
    ax_rmse.set_xlabel("C-MAPSS Subset (Test Engines)", fontsize=10)
    ax_rmse.set_ylabel("Test-Last RMSE [cycles] (log scale)", fontsize=10)
    ax_rmse.set_title("Zero-Shot Cross-Condition Transfer: RMSE", fontsize=11, fontweight="bold")
    ax_rmse.grid(axis="y", linestyle="--", alpha=0.5)
    ax_rmse.legend(loc="upper left", framealpha=0.9)

    for bar, val in zip(bars_lgbm_rmse, lgbm_rmse, strict=True):
        if math.isfinite(val):
            y_pos = 10.0 ** (math.log10(max(val, 1e-3)) + 0.12)
            ax_rmse.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#0D47A1",
                fontweight="bold",
            )

    for bar, val in zip(bars_cnn_rmse, cnn_rmse, strict=True):
        if math.isfinite(val):
            y_pos = 10.0 ** (math.log10(max(val, 1e-3)) + 0.12)
            ax_rmse.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#B71C1C",
                fontweight="bold",
            )

    # 2. Panel 2: Mean NASA Score
    lgbm_nasa = [
        float(rec_map.get((MODEL_LGBM, s), {}).get("nasa_score_mean", float("nan")))
        for s in subsets
    ]
    cnn_nasa = [
        float(rec_map.get((MODEL_CNN, s), {}).get("nasa_score_mean", float("nan"))) for s in subsets
    ]

    # For visualization, clamp infinite NASA scores to a visible top level with hatching
    cap_val = 30000.0
    cnn_nasa_plot = [cap_val if not math.isfinite(v) else v for v in cnn_nasa]

    bars_lgbm_nasa = ax_nasa.bar(
        x - width / 2.0,
        lgbm_nasa,
        width,
        label="LightGBM Point",
        color=_COLOR_LGBM,
        edgecolor="white",
    )
    bars_cnn_nasa = ax_nasa.bar(
        x + width / 2.0,
        cnn_nasa_plot,
        width,
        label="Quantile 1D-CNN",
        color=_COLOR_CNN,
        edgecolor="white",
    )

    ax_nasa.set_yscale("log")
    ax_nasa.set_ylim(bottom=1.0, top=300000.0)
    ax_nasa.set_xticks(x)
    ax_nasa.set_xticklabels(subsets, fontsize=10, fontweight="bold")
    ax_nasa.set_xlabel("C-MAPSS Subset (Test Engines)", fontsize=10)
    ax_nasa.set_ylabel("Mean NASA Score per Engine (log scale)", fontsize=10)
    ax_nasa.set_title(
        "Zero-Shot Cross-Condition Transfer: NASA Score", fontsize=11, fontweight="bold"
    )
    ax_nasa.grid(axis="y", linestyle="--", alpha=0.5)
    ax_nasa.legend(loc="upper left", framealpha=0.9)

    for bar, val in zip(bars_lgbm_nasa, lgbm_nasa, strict=True):
        if math.isfinite(val):
            y_pos = 10.0 ** (math.log10(max(val, 1e-3)) + 0.12)
            ax_nasa.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{val:.1f}" if val < 1000 else f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#0D47A1",
                fontweight="bold",
            )

    for bar, raw_val, plot_val in zip(bars_cnn_nasa, cnn_nasa, cnn_nasa_plot, strict=True):
        if not math.isfinite(raw_val):
            bar.set_hatch("//")
            bar.set_edgecolor("#B71C1C")
            y_pos = 10.0 ** (math.log10(cap_val) + 0.12)
            ax_nasa.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                "inf (overflow)",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#B71C1C",
                fontweight="bold",
            )
        else:
            y_pos = 10.0 ** (math.log10(max(plot_val, 1e-3)) + 0.12)
            ax_nasa.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{plot_val:.1f}" if plot_val < 1000 else f"{plot_val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#B71C1C",
                fontweight="bold",
            )

    fig.suptitle(
        "AeroGuard Zero-Shot Transfer across C-MAPSS Subsets (SPEC §11 X1)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    return savefig(fig, target_path)


def plot_domain_shift_sensor11(
    ds_fd001: PreparedData,
    ds_fd002: PreparedData,
    path: str | Path,
) -> Path:
    """Plot histograms of standardised sensor_11 for FD001 vs FD002 test engines.

    Demonstrates the extreme covariate shift in HPC outlet static pressure (Ps30)
    when the FD001 single-condition scaler is applied to the 6 operating regimes of FD002.

    Args:
        ds_fd001: Prepared dataset for FD001 (fit on FD001).
        ds_fd002: Prepared dataset for FD002 (fit on FD001).
        path: Destination PNG image path.

    Returns:
        Resolved ``Path`` to the saved figure.
    """
    target_path = Path(path)
    ensure_dir(target_path.parent)

    s11_idx = FEATURES_14.index("sensor_11")
    s11_fd001 = ds_fd001.splits["test"]["X"][:, :, s11_idx].ravel()
    s11_fd002 = ds_fd002.splits["test"]["X"][:, :, s11_idx].ravel()

    mean_fd001 = float(np.mean(s11_fd001))
    std_fd001 = float(np.std(s11_fd001))
    mean_fd002 = float(np.mean(s11_fd002))
    std_fd002 = float(np.std(s11_fd002))

    fig, ax = plt.subplots(figsize=(8.8, 5.0))

    bins = np.linspace(-45.0, 5.0, 75)
    ax.hist(
        s11_fd001,
        bins=bins,
        density=True,
        alpha=0.65,
        color=_COLOR_FD001,
        edgecolor="white",
        label=f"FD001 Test (Single condition): mean={mean_fd001:.2f}, std={std_fd001:.2f}",
    )
    ax.hist(
        s11_fd002,
        bins=bins,
        density=True,
        alpha=0.55,
        color=_COLOR_FD002,
        edgecolor="white",
        label=f"FD002 Test (6 Regimes, FD001 Scaler): mean={mean_fd002:.2f}, std={std_fd002:.2f}",
    )

    ax.axvline(mean_fd001, color="#0D47A1", linestyle="--", linewidth=1.8)
    ax.axvline(mean_fd002, color="#BF360C", linestyle="--", linewidth=1.8)

    ax.annotate(
        "FD001 test data\n(standardized ~ N(0, 1))",
        xy=(mean_fd001, 0.25),
        xytext=(3.0, 0.32),
        arrowprops=dict(facecolor="#0D47A1", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        color="#0D47A1",
    )
    ax.annotate(
        "FD002 domain shift across 6 regimes\n(values reach down to -43 sigma)",
        xy=(-22.0, 0.045),
        xytext=(-38.0, 0.16),
        arrowprops=dict(facecolor="#BF360C", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        color="#BF360C",
    )

    ax.set_xlabel(
        "Standardised Sensor 11 (Ps30 - HPC Outlet Static Pressure) [std units]",
        fontsize=10,
    )
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title(
        "Covariate Shift: Standardised Sensor 11 on FD001 vs. FD002 Test Windows",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9.5)

    return savefig(fig, target_path)


def update_results_notes(
    records: Sequence[Mapping[str, Any]],
    ds_fd001: PreparedData,
    ds_fd002: PreparedData,
    notes_path: str | Path | None = None,
) -> Path:
    """Append or update the 'Cross-Condition' summary section in RESULTS_NOTES.md.

    Args:
        records: Zero-shot evaluation records.
        ds_fd001: Prepared dataset for FD001.
        ds_fd002: Prepared dataset for FD002.
        notes_path: Path to ``reports/tables/RESULTS_NOTES.md``. Defaults to standard path.

    Returns:
        Resolved ``Path`` to the updated notes file.
    """
    target = Path(notes_path) if notes_path is not None else TABLES_DIR / "RESULTS_NOTES.md"
    ensure_dir(target.parent)

    rec_map: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["model"]), str(r["subset"])): r for r in records if r.get("track") == ZERO_SHOT_TRACK
    }

    s11_idx = FEATURES_14.index("sensor_11")
    s11_1 = ds_fd001.splits["test"]["X"][:, :, s11_idx].ravel()
    s11_2 = ds_fd002.splits["test"]["X"][:, :, s11_idx].ravel()

    m_1 = float(np.mean(s11_1))
    min_1 = float(np.min(s11_1))
    max_1 = float(np.max(s11_1))

    m_2 = float(np.mean(s11_2))
    min_2 = float(np.min(s11_2))

    # Helper to format metrics safely
    def _val(m: str, s: str, key: str, fmt: str = ".4f") -> str:
        """Safely format a metric value from the cross-condition lookup map."""
        rec = rec_map.get((m, s))
        if rec is None or key not in rec:
            return "N/A"
        val = rec[key]
        if isinstance(val, (int, float, np.floating)):
            fval = float(val)
            if not math.isfinite(fval):
                return str(fval)
            return f"{fval:{fmt}}"
        return str(val)

    bullets = [
        "## Cross-Condition Transfer (X1 Zero-Shot)",
        "",
        (
            "- **FD001 Baseline Reference:** On single-condition, single-fault FD001 "
            "`test_last`, "
            f"LightGBM achieves RMSE {_val(MODEL_LGBM, 'FD001', 'rmse')} cycles and mean NASA "
            f"score {_val(MODEL_LGBM, 'FD001', 'nasa_score_mean')} "
            f"`[cross_condition.records[?model=='lgbm' && subset=='FD001'].rmse]`, "
            f"while Quantile 1D-CNN median achieves RMSE {_val(MODEL_CNN, 'FD001', 'rmse')} "
            f"cycles and mean NASA score {_val(MODEL_CNN, 'FD001', 'nasa_score_mean')} with "
            f"{_val(MODEL_CNN, 'FD001', 'coverage')} calibrated 80% interval coverage "
            f"`[cross_condition.records[?model=='cnn_quantile' && subset=='FD001'].rmse]`."
        ),
        (
            "- **FD003 Multi-Fault Degradation:** Under identical single-condition operations "
            "with an unseen second fault mode (FD003), performance degrades moderately: LightGBM "
            f"RMSE rises from {_val(MODEL_LGBM, 'FD001', 'rmse')} to "
            f"{_val(MODEL_LGBM, 'FD003', 'rmse')} cycles "
            f"(mean NASA score {_val(MODEL_LGBM, 'FD003', 'nasa_score_mean')}) "
            f"`[cross_condition.records[?model=='lgbm' && subset=='FD003'].rmse]`, "
            f"while Quantile 1D-CNN RMSE rises from {_val(MODEL_CNN, 'FD001', 'rmse')} to "
            f"{_val(MODEL_CNN, 'FD003', 'rmse')} cycles (mean NASA score "
            f"{_val(MODEL_CNN, 'FD003', 'nasa_score_mean')}) with calibrated interval coverage "
            f"dropping to {_val(MODEL_CNN, 'FD003', 'coverage')} "
            f"`[cross_condition.records[?model=='cnn_quantile' && subset=='FD003'].rmse]`."
        ),
        (
            "- **Catastrophic Failure under Operating Regimes (FD002):** Applying "
            "FD001-standardised models zero-shot to 6-regime operating conditions causes "
            f"catastrophic failure. On FD002, LightGBM RMSE surges to "
            f"{_val(MODEL_LGBM, 'FD002', 'rmse')} cycles "
            f"(mean NASA score {_val(MODEL_LGBM, 'FD002', 'nasa_score_mean')}) "
            f"`[cross_condition.records[?model=='lgbm' && subset=='FD002'].rmse]`, "
            f"while Quantile 1D-CNN completely breaks: RMSE explodes to "
            f"{_val(MODEL_CNN, 'FD002', 'rmse')} cycles, calibrated coverage collapses to "
            f"{_val(MODEL_CNN, 'FD002', 'coverage')}, and mean NASA score overflows to inf "
            f"`[cross_condition.records[?model=='cnn_quantile' && subset=='FD002'].rmse]`."
        ),
        (
            "- **Compound Regime + Fault Shift (FD004):** On FD004 (both 6 regimes and 2 "
            f"fault modes), LightGBM exhibits RMSE of {_val(MODEL_LGBM, 'FD004', 'rmse')} "
            f"cycles (mean NASA score {_val(MODEL_LGBM, 'FD004', 'nasa_score_mean')}) "
            f"`[cross_condition.records[?model=='lgbm' && subset=='FD004'].rmse]`, "
            f"while Quantile 1D-CNN fails with RMSE of {_val(MODEL_CNN, 'FD004', 'rmse')} cycles, "
            f"{_val(MODEL_CNN, 'FD004', 'coverage')} interval coverage, and infinite NASA penalty "
            f"`[cross_condition.records[?model=='cnn_quantile' && subset=='FD004'].rmse]`."
        ),
        (
            "- **Domain Shift Mechanism:** Histograms of standardised `sensor_11` (HPC outlet "
            "static pressure Ps30) demonstrate why the CNN collapses: while FD001 test data "
            f"centers at mean {m_1:.4f} (range [{min_1:.2f}, {max_1:.2f}]), applying the FD001 "
            f"scaler to FD002 shifts the distribution to mean {m_2:.4f} with extreme values "
            f"down to {min_2:.2f} due to unnormalized altitude and Mach operating conditions."
        ),
    ]
    new_section = "\n".join(bullets) + "\n"

    existing_content = ""
    if target.exists():
        existing_content = target.read_text(encoding="utf-8")

    heading = "## Cross-Condition Transfer (X1 Zero-Shot)"
    if heading in existing_content:
        # Replace existing section up to next heading or EOF
        parts = existing_content.split(heading)
        before = parts[0]
        remainder = parts[1]
        next_heading_idx = remainder.find("\n## ")
        after = remainder[next_heading_idx + 1 :] if next_heading_idx != -1 else ""
        updated_content = before.rstrip() + "\n\n" + new_section
        if after:
            updated_content += "\n" + after.lstrip()
    else:
        updated_content = existing_content.rstrip() + "\n\n" + new_section

    target.write_text(updated_content, encoding="utf-8")
    logger.info("Updated %s with Cross-Condition section.", target)
    return target


def run_cross_condition(
    subsets: Sequence[str] = SUBSETS,
    fit_on: str = REFERENCE_FIT_SUBSET,
    model_dir: Path | None = None,
    metrics_path: Path | None = None,
    figures_dir: Path | None = None,
    notes_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the full cross-condition X1 zero-shot transfer workflow.

    Args:
        subsets: Target C-MAPSS subsets to evaluate (defaults to all 4).
        fit_on: Subsets whose models and scaler are transferred (defaults to ``"FD001"``).
        model_dir: Directory containing trained models
            (defaults to ``MODELS_DIR / fit_on.lower()``).
        metrics_path: Path for output JSON (defaults to ``METRICS_DIR / "cross_condition.json"``).
        figures_dir: Directory for generated figures (defaults to ``FIGURES_DIR``).
        notes_path: Path to RESULTS_NOTES.md (defaults to ``TABLES_DIR / "RESULTS_NOTES.md"``).

    Returns:
        Dictionary containing merged records and output paths.
    """
    start_time = time.perf_counter()
    m_path = metrics_path if metrics_path is not None else METRICS_DIR / "cross_condition.json"
    fig_dir = figures_dir if figures_dir is not None else FIGURES_DIR
    ensure_dir(fig_dir)

    logger.info(
        "Running zero-shot transfer evaluation for subsets %s (fit_on=%s)...",
        subsets,
        fit_on,
    )
    records, datasets = evaluate_zero_shot_subsets(
        subsets=subsets,
        fit_on=fit_on,
        model_dir=model_dir,
    )

    merged_records = load_merge_cross_condition_records(
        metrics_path=m_path,
        new_records=records,
        track=ZERO_SHOT_TRACK,
    )

    payload = {"records": round_floats(merged_records)}
    save_metrics("cross_condition", payload)

    fig_zero_shot = fig_dir / "cross_condition_zero_shot.png"
    fig_domain_shift = fig_dir / "domain_shift_sensor11.png"

    plot_cross_condition_zero_shot(records, fig_zero_shot)
    if "FD001" in datasets and "FD002" in datasets:
        plot_domain_shift_sensor11(datasets["FD001"], datasets["FD002"], fig_domain_shift)

    ds_fd001 = datasets.get("FD001")
    ds_fd002 = datasets.get("FD002")
    if ds_fd001 is not None and ds_fd002 is not None:
        update_results_notes(records, ds_fd001, ds_fd002, notes_path=notes_path)

    elapsed = time.perf_counter() - start_time
    logger.info("Cross-condition evaluation complete in %.2f seconds.", elapsed)

    return {
        "records": records,
        "metrics_path": str(m_path),
        "fig_zero_shot": str(fig_zero_shot),
        "fig_domain_shift": str(fig_domain_shift),
        "elapsed_seconds": elapsed,
    }


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for the cross-condition CLI."""
    parser = argparse.ArgumentParser(
        description="AeroGuard Cross-Condition Zero-Shot Transfer Evaluation (SPEC §11 X1)"
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=list(SUBSETS),
        help=f"Target subsets to evaluate (defaults to {list(SUBSETS)}).",
    )
    parser.add_argument(
        "--fit-on",
        type=str,
        default=REFERENCE_FIT_SUBSET,
        help=f"Reference training subset (defaults to {REFERENCE_FIT_SUBSET}).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional path to directory containing trained models.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Optional path for output metrics JSON.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Optional directory to save generated figures.",
    )
    return parser.parse_args(args)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m aeroguard.cross_condition``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    print("=================================================================")
    print("AeroGuard: Cross-Condition Transfer Evaluation (SPEC §11 X1)")
    print("=================================================================")
    print(f"Target subsets:     {args.subsets}")
    print(f"Reference fit:      {args.fit_on}")

    res = run_cross_condition(
        subsets=args.subsets,
        fit_on=args.fit_on,
        model_dir=args.model_dir,
        metrics_path=args.metrics_path,
        figures_dir=args.figures_dir,
    )

    print("\nZero-Shot Evaluation Records (test_last):")
    md_table = records_to_markdown(
        res["records"],
        columns=["model", "subset", "n", "rmse", "mae", "nasa_score_mean", "late_rate", "coverage"],
    )
    print(md_table)

    print(f"\nSaved metrics:      {res['metrics_path']}")
    print(f"Saved figure:       {res['fig_zero_shot']}")
    print(f"Saved figure:       {res['fig_domain_shift']}")
    print(f"Execution time:     {res['elapsed_seconds']:.2f} s")
    print("=================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
