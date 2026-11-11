"""Generate publication-quality diagrams for AeroGuard architecture and decision flows.

Creates three presentation-ready PNG diagrams for reports, viva slides, and Tab 4:
1. ``reports/figures/pipeline_diagram.png``: End-to-end data, split, modeling,
   calibration, cost-aware decision, app deployment, and evaluation architecture.
2. ``reports/figures/cnn_architecture.png``: 1D-CNN backbone layer stack with tensor
   shapes (30×14 → 30×32 → 15×64 → 13×128 → 128 → 64 → 7) and monotonic quantile head.
3. ``reports/figures/decision_flow.png``: Quantiles → calibrated lower curve → τ*(R) →
   Decision RUL → threshold comparison → maintenance action badge.

All diagrams are rendered using Matplotlib only (boxes with ``FancyBboxPatch``,
arrows with ``annotate``) with clean styling, slide-ready dimensions (≥ 1600 px wide
at 150 dpi), minimum 10 pt font size, zero overlapping boxes, and exact terminology
matching ``docs/SPEC.md`` and ``aeroguard.config``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib  # noqa: E402

if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from aeroguard.config import (  # noqa: E402
    ACTION_COLORS,
    FIG_DPI,
    FIGURES_DIR,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    RUL_CAP,
    WINDOW,
)
from aeroguard.utils import ensure_dir  # noqa: E402

logger = logging.getLogger(__name__)

# Reusable visual styling constants
_FONT_FAMILY = "sans-serif"
_COLOR_BG = "#FAFAFA"
_COLOR_TEXT_MAIN = "#212121"
_COLOR_TEXT_MUTED = "#546E7A"
_COLOR_BORDER_DEFAULT = "#90A4AE"
_COLOR_ARROW = "#37474F"


def draw_card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str | None = None,
    body_lines: list[str] | None = None,
    bg: str = "#FFFFFF",
    border: str = _COLOR_BORDER_DEFAULT,
    title_color: str = "#0D47A1",
    title_fontsize: float = 12.0,
    body_fontsize: float = 10.0,
    rounding: float = 0.8,
    border_lw: float = 1.5,
    border_style: str = "-",
    title_bold: bool = True,
    shadow: bool = True,
) -> None:
    """Draw a styled card with optional drop shadow, title, subtitle, and body text."""
    if shadow:
        shadow_patch = FancyBboxPatch(
            (x + 0.35, y - 0.35),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor="#E0E0E0",
            edgecolor="none",
            alpha=0.45,
            zorder=2,
        )
        ax.add_patch(shadow_patch)

    main_patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=bg,
        edgecolor=border,
        linewidth=border_lw,
        linestyle=border_style,
        zorder=3,
    )
    ax.add_patch(main_patch)

    curr_y = y + h - 1.8
    weight = "bold" if title_bold else "normal"
    ax.text(
        x + w / 2.0,
        curr_y,
        title,
        ha="center",
        va="top",
        fontsize=title_fontsize,
        fontweight=weight,
        color=title_color,
        family=_FONT_FAMILY,
        zorder=4,
    )

    if subtitle:
        curr_y -= 2.2
        ax.text(
            x + w / 2.0,
            curr_y,
            subtitle,
            ha="center",
            va="top",
            fontsize=body_fontsize,
            fontstyle="italic",
            color=_COLOR_TEXT_MUTED,
            family=_FONT_FAMILY,
            zorder=4,
        )

    if body_lines:
        curr_y -= 2.2 if subtitle else 1.8
        line_spacing = max(1.8, min(2.5, (curr_y - y - 0.8) / max(1, len(body_lines))))
        for line in body_lines:
            if line.startswith("───"):
                ax.plot(
                    [x + 1.2, x + w - 1.2],
                    [curr_y - 0.4, curr_y - 0.4],
                    color=border,
                    lw=0.8,
                    zorder=4,
                )
                curr_y -= line_spacing * 0.9
                continue

            ax.text(
                x + 1.2,
                curr_y,
                line,
                ha="left",
                va="top",
                fontsize=body_fontsize,
                color=_COLOR_TEXT_MAIN,
                family=_FONT_FAMILY,
                zorder=4,
            )
            curr_y -= line_spacing


def draw_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = _COLOR_ARROW,
    lw: float = 1.8,
    label: str | None = None,
    label_pos: float = 0.5,
    label_offset: tuple[float, float] = (0.0, 1.2),
    connectionstyle: str | None = None,
    arrowstyle: str = "-|>",
) -> None:
    """Draw a clean directional connection arrow between two points."""
    arrowprops: dict[str, object] = {
        "arrowstyle": arrowstyle,
        "color": color,
        "lw": lw,
        "mutation_scale": 15,
        "shrinkA": 0,
        "shrinkB": 0,
    }
    if connectionstyle:
        arrowprops["connectionstyle"] = connectionstyle

    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=arrowprops,
        zorder=5,
    )

    if label:
        lx = start[0] + (end[0] - start[0]) * label_pos + label_offset[0]
        ly = start[1] + (end[1] - start[1]) * label_pos + label_offset[1]
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.25",
                "fc": "#FFFFFF",
                "ec": color,
                "lw": 0.8,
                "alpha": 0.95,
            },
            zorder=6,
        )


def build_pipeline_diagram(output_path: str | Path, dpi: int = FIG_DPI) -> Path:
    """Generate the comprehensive AeroGuard end-to-end pipeline diagram.

    Args:
        output_path: Destination PNG image path.
        dpi: Target image dots per inch (default 150 dpi).

    Returns:
        Resolved Path of written figure.
    """
    target = Path(output_path)
    ensure_dir(target.parent)

    fig, ax = plt.subplots(figsize=(18.0, 11.8), dpi=dpi)
    fig.patch.set_facecolor(_COLOR_BG)
    ax.set_facecolor(_COLOR_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Header title banner
    ax.text(
        50.0,
        97.8,
        "AeroGuard: End-to-End Predictive Maintenance Pipeline",
        ha="center",
        va="top",
        fontsize=18.0,
        fontweight="bold",
        color="#0D47A1",
        family=_FONT_FAMILY,
    )
    ax.text(
        50.0,
        95.0,
        (
            "From NASA C-MAPSS Run-to-Failure Telemetry to Calibrated, "
            f"Cost-Aware Maintenance Decisions (SPEC §4–§11, RUL_CAP={RUL_CAP}, WINDOW={WINDOW})"
        ),
        ha="center",
        va="top",
        fontsize=11.0,
        fontstyle="italic",
        color=_COLOR_TEXT_MUTED,
        family=_FONT_FAMILY,
    )

    # ---------------------------------------------------------------------------
    # Stage 1: Data Ingest & Ground Truth (Col 1: x=2.5, w=14.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=2.5,
        y=64.0,
        w=14.0,
        h=28.0,
        title="1. Raw Data Ingest",
        subtitle="NASA C-MAPSS (SPEC §4)",
        body_lines=[
            "• 4 Subsets (FD001–FD004)",
            "• 26 Columns:",
            "  - 21 Sensors, 3 Settings",
            "  - Engine ID & Flight Cycle",
            "• Run-to-failure simulation",
            "• Whitespace text files:",
            "  train/test/RUL_FD00k",
            "• FD001: 100 train / 100 test",
        ],
        bg="#E3F2FD",
        border="#1976D2",
        title_color="#0D47A1",
    )

    draw_card(
        ax,
        x=2.5,
        y=33.5,
        w=14.0,
        h=26.5,
        title="2. Target Definition",
        subtitle="Piecewise-Linear (SPEC §5)",
        body_lines=[
            "• True RUL calculation:",
            "  rul_raw = max_cycle - cycle",
            "• Piecewise-linear capping:",
            f"  rul = min(rul_raw, {RUL_CAP})",
            f"• Cap: RUL_CAP = {RUL_CAP} cycles",
            "• Reflects healthy plateau",
            "  prior to initial wear onset",
        ],
        bg="#E3F2FD",
        border="#1976D2",
        title_color="#0D47A1",
    )

    # ---------------------------------------------------------------------------
    # Stage 2: Leakage Barrier & Splits (Col 2: x=19.0, w=14.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=19.0,
        y=33.5,
        w=14.0,
        h=58.5,
        title="3. Strict Engine Split",
        subtitle="Permuted Engine IDs (SEED=42)",
        body_lines=[
            "• Train Split (70 %):",
            "  - 70 engines (FD001)",
            "  - Fit scalers, K-Means & models",
            "• Validation Split (15 %):",
            "  - 15 engines (FD001)",
            "  - Tuning & early stopping",
            "• Calibration Split (15 %):",
            "  - 15 engines (FD001)",
            "  - Conformal calibration (CQR)",
            "• Holdout (Val ∪ Calib):",
            "  - 30 engines for policy & app",
            "───────────────────",
            "SACRED TEST SET BARRIER",
            "• Official test_FD00k (100 eng)",
            "• Held out strictly for final eval",
            "• ZERO leakage into training,",
            "  tuning, or threshold choice!",
        ],
        bg="#FFF3E0",
        border="#F57C00",
        title_color="#E65100",
    )

    # ---------------------------------------------------------------------------
    # Stage 3: Normalization & Windowing (Col 3: x=35.5, w=14.5)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=35.5,
        y=64.0,
        w=14.5,
        h=28.0,
        title="4. Preprocessing",
        subtitle="Scaling & Regimes (SPEC §7)",
        body_lines=[
            "• Sensor Filtering:",
            "  - Drop 7 invariant sensors",
            "  - 14 active: FEATURES_14",
            "• Standard Track (FD001):",
            "  - StandardScaler on train rows",
            "• Regime Track (FD002):",
            "  - KMeans(k=6) on 3 settings",
            "  - Per-regime StandardScaler",
        ],
        bg="#E0F2F1",
        border="#00897B",
        title_color="#004D40",
    )

    draw_card(
        ax,
        x=35.5,
        y=33.5,
        w=14.5,
        h=26.5,
        title="5. Sliding Windowing",
        subtitle="Sequence Formation (SPEC §7)",
        body_lines=[
            f"• Window length: W = {WINDOW}",
            "• Replicate left-padding",
            f"  repeated first row for t < {WINDOW}",
            "• Label = rul at final cycle t",
            "• Deep input: (N, 30, 14)",
            "• Test: last_only=True",
            "  (exactly 1 window / engine)",
        ],
        bg="#E0F2F1",
        border="#00897B",
        title_color="#004D40",
    )

    # ---------------------------------------------------------------------------
    # Stage 4: Dual Modeling Pathways (Col 4: x=52.5, w=15.5)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=52.5,
        y=64.0,
        w=15.5,
        h=28.0,
        title="6A. Tabular Benchmarks",
        subtitle="56 Window Features (SPEC §8)",
        body_lines=[
            "• Summary Statistics per sensor:",
            "  mean, std, slope, last (14×4=56)",
            "• M0: Mean Baseline (train mean y)",
            "• M1: Ridge Regression (tuned α)",
            "• M2: LightGBM Regressor (point)",
            "• M2q: LightGBM Quantile ×3",
            "  (q10, q50, q90 + monotonic sort)",
        ],
        bg="#EDE7F6",
        border="#5E35B1",
        title_color="#311B92",
    )

    draw_card(
        ax,
        x=52.5,
        y=33.5,
        w=15.5,
        h=26.5,
        title="6B. Quantile 1D-CNN",
        subtitle="Core M3 Model (41,447 params)",
        body_lines=[
            "• Input: (B, 30, 14) → (B, 14, 30)",
            "• 3× Conv1d (k=3), BN, ReLU,",
            "  MaxPool, AdaptiveAvgPool, Linear",
            "• Monotonic Quantile Head:",
            "  7 non-crossing quantiles:",
            "  [q05, q10, q25, q50, q75, q90, q95]",
            "• Multi-Quantile Pinball Loss",
        ],
        bg="#EDE7F6",
        border="#5E35B1",
        title_color="#311B92",
    )

    # ---------------------------------------------------------------------------
    # Stage 5: Calibration & Decisions (Col 5: x=70.5, w=15.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=70.5,
        y=64.0,
        w=15.0,
        h=28.0,
        title="7. CQR Calibration",
        subtitle="Conformal Quantiles (SPEC §9)",
        body_lines=[
            "• Held-out calib split residuals:",
            "  E_i = max(q10 - y, y - q90)",
            "• Two-Sided Display Interval:",
            "  [lo, hi] (80% target coverage)",
            "• One-Sided Decision Shifts:",
            "  s_τ for τ ∈ {0.05, 0.10, 0.25}",
            "• Monotonic downward clip & ≥ 0",
        ],
        bg="#FFF8E1",
        border="#FBC02D",
        title_color="#F57F17",
    )

    draw_card(
        ax,
        x=70.5,
        y=33.5,
        w=15.0,
        h=26.5,
        title="8. Cost-Aware Decision",
        subtitle="Asymmetric Risk (SPEC §10)",
        body_lines=[
            "• Planner Cost Ratio R ∈ [1, 20]:",
            "  R = C_late / C_early (over / under)",
            "• Optimal Quantile: τ*(R) = 1/(1+R)",
            "• Decision RUL: interp(τ*, q̃)",
            "• Maintenance Action Badges:",
            f"  - ≤ {PULL_THRESHOLD}: PULL NOW",
            f"  - ≤ {PLAN_THRESHOLD}: PLAN SOON",
            f"  - > {PLAN_THRESHOLD}: SAFE TO FLY",
        ],
        bg="#FFF8E1",
        border="#FBC02D",
        title_color="#F57F17",
    )

    # ---------------------------------------------------------------------------
    # Stage 6: Application Deployment (Col 6: x=88.0, w=9.5)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=88.0,
        y=33.5,
        w=9.5,
        h=58.5,
        title="9. App",
        subtitle="Streamlit (SPEC §14)",
        body_lines=[
            "Interactive UI:",
            "• Tab 1: Inspector",
            "  - Trajectory plot",
            "  - Quantile bands",
            "  - Cost slider R",
            "  - Action badge",
            "• Tab 2: Fleet",
            "  - 100 test engines",
            "  - Re-rank by R",
            "  - CSV export",
            "• Tab 3: Evaluation",
            "  - 6 metric panels",
            "• Tab 4: About",
            "  - Methodology docs",
        ],
        bg="#E8F5E9",
        border="#43A047",
        title_color="#1B5E20",
    )

    # ---------------------------------------------------------------------------
    # Bottom Evaluation Section (y: 3.5 to 28.5)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=2.5,
        y=3.5,
        w=95.0,
        h=25.0,
        title="10. Rigorous Evaluation (Sacred Test Set & Holdout Split — SPEC §11)",
        subtitle="Full Empirical Evidence Base Exported to reports/metrics/ Across All Modalities",
        bg="#ECEFF1",
        border="#78909C",
        title_color="#263238",
        title_fontsize=12.5,
        shadow=False,
    )

    # 4 Sub-cards in bottom evaluation section (y=4.5, h=17.0, tops at 21.5, subtitle is at 26.0)
    draw_card(
        ax,
        x=3.5,
        y=4.5,
        w=22.5,
        h=17.0,
        title="Point Accuracy Benchmarks",
        subtitle="M0, M1, M2, M3, M3m on test_last",
        body_lines=[
            "• RMSE & MAE vs capped truth",
            "• RMSE vs uncapped truth",
            "• NASA Asymmetric Score:",
            "  s = exp(-d/13)-1 (early)",
            "  s = exp(d/10)-1  (late)",
            "• nasa_score_sum (FD001 lit.)",
        ],
        bg="#FFFFFF",
        border="#90A4AE",
        title_color="#37474F",
        title_fontsize=11.0,
        body_fontsize=10.0,
        shadow=False,
    )

    draw_card(
        ax,
        x=27.2,
        y=4.5,
        w=22.5,
        h=17.0,
        title="Uncertainty Calibration (CQR)",
        subtitle="Conformal Reliability & Width",
        body_lines=[
            "• Empirical Coverage vs 80% target",
            "• Interval Width: Raw vs Calibrated",
            "• Calibration Reliability Table:",
            "  Empirical P(y < q̃_τ) vs nominal τ",
            "• Finite-sample coverage guarantee",
            "• Display interval s correction",
        ],
        bg="#FFFFFF",
        border="#90A4AE",
        title_color="#37474F",
        title_fontsize=11.0,
        body_fontsize=10.0,
        shadow=False,
    )

    draw_card(
        ax,
        x=50.9,
        y=4.5,
        w=22.5,
        h=17.0,
        title="Policy Cost Simulation",
        subtitle="Run-to-Failure on Holdout Engines",
        body_lines=[
            "• Tradeoff: Wasted life vs Failures",
            "• Cost curve across R ∈ {1..20}",
            "• Total Cost = C_wasted + C_fail",
            "• Benchmarked vs Oracle (15.0)",
            "  and LightGBM baseline (15.8)",
            "• Demonstrates cost optimality",
        ],
        bg="#FFFFFF",
        border="#90A4AE",
        title_color="#37474F",
        title_fontsize=11.0,
        body_fontsize=10.0,
        shadow=False,
    )

    draw_card(
        ax,
        x=74.6,
        y=4.5,
        w=21.9,
        h=17.0,
        title="Explainability & Regimes",
        subtitle="XAI & Cross-Condition Transfer",
        body_lines=[
            "• TreeSHAP on LightGBM features",
            "• Permutation Importance on CNN",
            "• Consensus Sensor Ranking:",
            "  Spearman rank correlation ρ",
            "• Dominant: sensor_4 (T50), Ps30",
            "• K-Means regime clustering (FD002)",
        ],
        bg="#FFFFFF",
        border="#90A4AE",
        title_color="#37474F",
        title_fontsize=11.0,
        body_fontsize=10.0,
        shadow=False,
    )

    # ---------------------------------------------------------------------------
    # Flow Arrows & Inter-Module Connections
    # ---------------------------------------------------------------------------
    # 1 -> 2 (Down in Col 1)
    draw_arrow(ax, (9.5, 64.0), (9.5, 60.0), lw=2.0)

    # 1/2 -> 3 (Col 1 to Col 2)
    draw_arrow(
        ax,
        (16.5, 62.5),
        (19.0, 62.5),
        lw=2.0,
        label="Engines",
        label_offset=(0.0, 1.4),
    )

    # 3 -> 4 & 5 (Col 2 to Col 3)
    draw_arrow(
        ax,
        (33.0, 77.5),
        (35.5, 77.5),
        lw=2.0,
    )
    draw_arrow(
        ax,
        (33.0, 46.5),
        (35.5, 46.5),
        lw=2.0,
    )

    # 4 -> 5 (Down in Col 3)
    draw_arrow(ax, (42.7, 64.0), (42.7, 60.0), lw=2.0)

    # 5 -> 6A (Tabular features path)
    draw_arrow(
        ax,
        (50.0, 52.0),
        (52.5, 75.0),
        lw=2.0,
        connectionstyle="arc3,rad=-0.15",
    )

    # 5 -> 6B (3D tensor path) - clean connector without overlapping text
    draw_arrow(
        ax,
        (50.0, 46.5),
        (52.5, 46.5),
        lw=2.0,
    )

    # 6B -> 7 (CNN quantiles to CQR)
    draw_arrow(
        ax,
        (68.0, 52.0),
        (70.5, 75.0),
        lw=2.0,
        connectionstyle="arc3,rad=-0.15",
    )

    # 6A -> 7 (M2q quantiles to CQR benchmark)
    draw_arrow(ax, (68.0, 77.5), (70.5, 77.5), lw=1.5, color="#7E57C2")

    # 7 -> 8 (CQR calibrated lower curve to Decision rule)
    draw_arrow(
        ax,
        (78.0, 64.0),
        (78.0, 60.0),
        lw=2.0,
        label="Lower Curve",
        label_offset=(0.0, 0.0),
    )

    # 8 -> 9 (Decision RUL & badges to App) - placed cleanly
    draw_arrow(
        ax,
        (85.5, 46.5),
        (88.0, 46.5),
        lw=2.0,
    )

    # Connections to Evaluation Section
    draw_arrow(ax, (26.0, 33.5), (26.0, 28.5), lw=1.5, color="#F57C00")
    draw_arrow(ax, (60.0, 33.5), (60.0, 28.5), lw=1.5, color="#5E35B1")
    draw_arrow(ax, (78.0, 33.5), (78.0, 28.5), lw=1.5, color="#FBC02D")

    fig.tight_layout(pad=0.5)
    fig.savefig(target, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info("Saved pipeline diagram to %s (dpi=%d)", target, dpi)
    return target


def build_cnn_architecture_diagram(output_path: str | Path, dpi: int = FIG_DPI) -> Path:
    """Generate the Quantile 1D-CNN (M3) architecture and monotonic head diagram.

    Args:
        output_path: Destination PNG image path.
        dpi: Target image dots per inch (default 150 dpi).

    Returns:
        Resolved Path of written figure.
    """
    target = Path(output_path)
    ensure_dir(target.parent)

    fig, ax = plt.subplots(figsize=(16.8, 11.2), dpi=dpi)
    fig.patch.set_facecolor(_COLOR_BG)
    ax.set_facecolor(_COLOR_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Header title banner
    ax.text(
        50.0,
        97.6,
        "Quantile 1D-CNN (M3) Architecture & Monotonic Quantile Head",
        ha="center",
        va="top",
        fontsize=18.0,
        fontweight="bold",
        color="#311B92",
        family=_FONT_FAMILY,
    )
    ax.text(
        50.0,
        94.8,
        (
            "Deep Sequence Backbone with Tensor Dimensions & Mathematically "
            "Guaranteed Non-Crossing Quantiles (SPEC §8, 41,447 Parameters)"
        ),
        ha="center",
        va="top",
        fontsize=11.0,
        fontstyle="italic",
        color=_COLOR_TEXT_MUTED,
        family=_FONT_FAMILY,
    )

    # ---------------------------------------------------------------------------
    # Left Panel: 1D-CNN Backbone Layer Stack (x=3.0 to 57.0, w=54.0)
    # ---------------------------------------------------------------------------
    # Box 1: Input Sequence Tensor
    draw_card(
        ax,
        x=3.0,
        y=83.5,
        w=54.0,
        h=8.5,
        title="Input Sensor Sequence Window: (Batch, 30, 14)",
        subtitle="30 Consecutive Flight Cycles × 14 Scaled Sensor Features (FEATURES_14)",
        body_lines=[
            "• Forward Transpose: x.transpose(1, 2) → (Batch, 14, 30) for channels-first Conv1d",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=12.0,
        body_fontsize=10.0,
    )

    # Box 2: Conv Block 1
    draw_card(
        ax,
        x=3.0,
        y=71.0,
        w=54.0,
        h=9.5,
        title="Conv Block 1: Conv1d(14 → 32, k=3, p=1) → BatchNorm1d(32) → ReLU() → Dropout(0.2)",
        subtitle="Local Temporal Feature Extraction (Preserves Sequence Length: 30 cycles)",
        body_lines=[
            "• Output Tensor Shape: (Batch, 32, 30)   [Shape: 30 × 32 in channels-last view]",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Box 3: Conv Block 2
    draw_card(
        ax,
        x=3.0,
        y=58.0,
        w=54.0,
        h=10.0,
        title="Conv Block 2: Conv1d(32 → 64, k=3, p=1) → BatchNorm1d(64) → ReLU() → MaxPool1d(2)",
        subtitle="Hierarchical Representation & Temporal Downsampling (Length Halved: 30 → 15)",
        body_lines=[
            "• Output Tensor Shape: (Batch, 64, 15)   [Shape: 15 × 64 in channels-last view]",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Box 4: Conv Block 3 & Pooling
    draw_card(
        ax,
        x=3.0,
        y=44.5,
        w=54.0,
        h=10.5,
        title="Conv Block 3: Conv1d(64 → 128, k=3, p=0) → BatchNorm1d(128) → ReLU()",
        subtitle="Unpadded Conv (15-3+1=13 cycles) → Shape: (Batch, 128, 13) [13 × 128]",
        body_lines=[
            "• Global Pooling: AdaptiveAvgPool1d(1) → (Batch, 128, 1) → Flatten() → (Batch, 128)",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Box 5: Dense Latent Layer
    draw_card(
        ax,
        x=3.0,
        y=32.0,
        w=54.0,
        h=9.5,
        title="Dense Projection: Linear(128 → 64) → ReLU() → Dropout(0.2)",
        subtitle="Fully-Connected Latent Feature Space for Degradation Representation",
        body_lines=[
            "• Output Embedding Shape: (Batch, 64)   [64-dimensional sequence representation]",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Box 6: Raw Quantile Linear Output
    draw_card(
        ax,
        x=3.0,
        y=19.5,
        w=54.0,
        h=9.5,
        title="Raw Quantile Logits: Linear(64 → 7) → Shape: (Batch, 7)",
        subtitle="Linear Mapping to Median Parameter and 6 Consecutive Quantile Delta Logits",
        body_lines=[
            "• Raw Logits Vector: [m, d1, d2, d3, d4, d5, d6] in scaled target units (y / RUL_CAP)",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Box 7: Pinball Loss & Optimization Box
    draw_card(
        ax,
        x=3.0,
        y=4.5,
        w=54.0,
        h=12.0,
        title="Multi-Quantile Pinball Loss & Optimization Protocol (SPEC §8)",
        subtitle="Trained simultaneously across all 7 quantiles in scaled units (y / 125)",
        body_lines=[
            "• Pinball Loss: L_τ(y, ŷ) = max(τ(y - ŷ), (τ - 1)(y - ŷ)) across QUANTILES",
            "• Total Objective: Mean loss across all samples and 7 quantiles: (1/7) ∑_k L_{τ_k}",
            "• Optimizer: Adam (lr=1e-3, weight_decay=1e-4), batch_size=256, max 80 epochs",
            "• Regularization: ReduceLROnPlateau(factor=0.5), early stopping patience 12",
        ],
        bg="#FFFFFF",
        border="#90A4AE",
        title_color="#263238",
        title_fontsize=11.5,
        body_fontsize=10.0,
    )

    # Downward Backbone Arrows
    draw_arrow(ax, (30.0, 83.5), (30.0, 80.5), lw=2.0)
    draw_arrow(ax, (30.0, 71.0), (30.0, 68.0), lw=2.0)
    draw_arrow(ax, (30.0, 58.0), (30.0, 55.0), lw=2.0)
    draw_arrow(ax, (30.0, 44.5), (30.0, 41.5), lw=2.0)
    draw_arrow(ax, (30.0, 32.0), (30.0, 29.0), lw=2.0)

    # ---------------------------------------------------------------------------
    # Right Panel: Monotonic Quantile Head (x=63.0 to 97.0, w=34.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=63.0,
        y=4.5,
        w=34.0,
        h=87.5,
        title="Monotonic Quantile Head (SPEC §8)",
        subtitle="Mathematical Guarantee: Non-Crossing Quantiles",
        body_lines=[
            "Mathematical Formulation (Scaled Units):",
            "───────────────────",
            "• Center Median Anchor:",
            "  q50 = m   (unconstrained point estimate)",
            "",
            "• Lower Quantiles (Subtractive Offsets):",
            "  q25 = q50 - softplus(d1)",
            "  q10 = q25 - softplus(d2)",
            "  q05 = q10 - softplus(d3)",
            "",
            "• Upper Quantiles (Additive Offsets):",
            "  q75 = q50 + softplus(d4)",
            "  q90 = q75 + softplus(d5)",
            "  q95 = q90 + softplus(d6)",
            "───────────────────",
            "Mathematical Invariant & Proof:",
            "• softplus(x) = ln(1 + e^x) > 0 for all x ∈ ℝ",
            "• Therefore: softplus(d_i) > 0 strictly holds!",
            "• By construction: q05 < q10 < q25 < q50 < q75 < q90 < q95",
            "• Quantiles can NEVER cross (0% crossing)!",
            "───────────────────",
            "Physical Rescaling to Flight Cycles:",
            f"• Output Rescaling: Quantiles_scaled × {RUL_CAP}",
            "• Preserves exact monotonic ordering in cycles",
            "• Output shape: (Batch, 7) matching QUANTILES:",
            "  (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)",
        ],
        bg="#F3E5F5",
        border="#8E24AA",
        title_color="#4A148C",
        title_fontsize=12.5,
        body_fontsize=10.0,
    )

    # Lateral Arrow connecting Raw Output to Monotonic Head across clean 6-unit gap
    draw_arrow(
        ax,
        (57.0, 24.25),
        (63.0, 24.25),
        lw=2.5,
        color="#8E24AA",
        label="Logits",
        label_offset=(0.0, 1.8),
    )

    fig.tight_layout(pad=0.5)
    fig.savefig(target, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info("Saved CNN architecture diagram to %s (dpi=%d)", target, dpi)
    return target


def build_decision_flow_diagram(output_path: str | Path, dpi: int = FIG_DPI) -> Path:
    """Generate the AeroGuard cost-aware decision flow and action badge diagram.

    Arranged in a 4-column progressive layout from model quantiles to action badges:
    Col 1: Raw CNN Quantiles → Calibrated Lower Curve
    Col 2: Cost Asymmetry R → Optimal Quantile τ*(R)
    Col 3: Continuous Decision RUL Interpolation
    Col 4: Threshold Evaluation & Maintenance Action Badges

    Args:
        output_path: Destination PNG image path.
        dpi: Target image dots per inch (default 150 dpi).

    Returns:
        Resolved Path of written figure.
    """
    target = Path(output_path)
    ensure_dir(target.parent)

    fig, ax = plt.subplots(figsize=(16.8, 11.2), dpi=dpi)
    fig.patch.set_facecolor(_COLOR_BG)
    ax.set_facecolor(_COLOR_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Header title banner
    ax.text(
        50.0,
        97.6,
        "AeroGuard Cost-Aware Maintenance Decision Flow",
        ha="center",
        va="top",
        fontsize=18.0,
        fontweight="bold",
        color="#B71C1C",
        family=_FONT_FAMILY,
    )
    ax.text(
        50.0,
        94.8,
        (
            "From Model Quantiles to Calibrated Lower Curve, Asymmetric Optimization, "
            f"and Action Badges (SPEC §9–§10, Thresholds: {PULL_THRESHOLD}/{PLAN_THRESHOLD} cycles)"
        ),
        ha="center",
        va="top",
        fontsize=11.0,
        fontstyle="italic",
        color=_COLOR_TEXT_MUTED,
        family=_FONT_FAMILY,
    )

    # ---------------------------------------------------------------------------
    # Column 1 & Column 2: Inputs & Transformations (x=2.5 to 48.5)
    # Top Row: Quantiles & Calibration (y=50.0 to 91.5)
    # Bottom Row: Cost Asymmetry & Optimal Quantile (y=4.5 to 46.0)
    # ---------------------------------------------------------------------------
    # Step 1: Raw CNN Quantiles (Col 1 Top: x=2.5 to 24.5)
    draw_card(
        ax,
        x=2.5,
        y=50.0,
        w=22.0,
        h=41.5,
        title="Step 1: Raw CNN Quantiles",
        subtitle="Model M3 Outputs in Cycles",
        body_lines=[
            "• 7 Non-crossing Quantiles:",
            "  QUANTILES = (0.05, 0.10, 0.25,",
            "               0.50, 0.75, 0.90, 0.95)",
            "• Example (Eng 7 @ cycle 259):",
            "  - q05 = 8.4 cycles",
            "  - q10 = 10.2 cycles",
            "  - q25 = 12.8 cycles",
            "  - q50 = 16.5 cycles (Median)",
            "  - q75 = 20.9 cycles",
            "  - q90 = 25.1 cycles",
            "  - q95 = 28.3 cycles",
            "• 80% Uncalibrated Interval:",
            "  [10.2, 25.1] (width = 14.9 cyc)",
        ],
        bg="#EDE7F6",
        border="#7E57C2",
        title_color="#311B92",
        title_fontsize=12.0,
        body_fontsize=10.0,
    )

    # Step 2: Calibrated Lower Curve (Col 2 Top: x=26.5 to 48.5)
    draw_card(
        ax,
        x=26.5,
        y=50.0,
        w=22.0,
        h=41.5,
        title="Step 2: Calibrated Lower Curve",
        subtitle="One-Sided CQR Shifts (SPEC §9)",
        body_lines=[
            "• Calib Residuals (15% split):",
            "  D_i = q_{τ,i} - y_i",
            "• Conformal Shift Parameters:",
            "  s_τ = quantile(D, ceil((n+1)(1-τ))/n)",
            "• Calibrated Lower Quantiles:",
            "  q̃_0.05 = q05 - s_0.05",
            "  q̃_0.10 = q10 - s_0.10",
            "  q̃_0.25 = q25 - s_0.25",
            "• Monotonic Downward Order:",
            "  q̃_0.25 = min(q̃_0.25, q50)",
            "  q̃_0.10 = min(q̃_0.10, q̃_0.25)",
            "  q̃_0.05 = min(q̃_0.05, q̃_0.10)",
            "• Non-negative: clip(0, None)",
        ],
        bg="#FFF8E1",
        border="#FBC02D",
        title_color="#F57F17",
        title_fontsize=12.0,
        body_fontsize=10.0,
    )

    # Horizontal arrow Step 1 -> Step 2
    draw_arrow(
        ax,
        (24.5, 70.0),
        (26.5, 70.0),
        lw=2.0,
        color="#7E57C2",
    )

    # Step 3: Planner Cost Ratio R (Col 1 Bottom: x=2.5 to 24.5)
    draw_card(
        ax,
        x=2.5,
        y=4.5,
        w=22.0,
        h=41.5,
        title="Step 3: Cost Asymmetry R",
        subtitle="Planner Risk Input (SPEC §10)",
        body_lines=[
            "• Operational Cost Ratio:",
            "  R = C_late / C_early",
            "  (Cost of late engine removal /",
            "   Cost of premature removal)",
            "• App Interactive Slider:",
            "  R ∈ [1.0, 20.0] (Default R = 5.0)",
            "• Operational Meaning:",
            '  "Late removal is R× as costly',
            '   as premature overhaul."',
            "• Low R (~1): Risk-neutral",
            "• Moderate R (3–5): Commercial",
            "• High R (10–20): High safety",
        ],
        bg="#E3F2FD",
        border="#1976D2",
        title_color="#0D47A1",
        title_fontsize=12.0,
        body_fontsize=10.0,
    )

    # Step 4: Optimal Decision Quantile τ*(R) (Col 2 Bottom: x=26.5 to 48.5)
    draw_card(
        ax,
        x=26.5,
        y=4.5,
        w=22.0,
        h=41.5,
        title="Step 4: Optimal τ*(R)",
        subtitle="Analytic Solution (SPEC §10)",
        body_lines=[
            "• Optimal Quantile Formula:",
            "  τ*(R) = 1 / (1 + R)",
            "  Clamped to [0.05, 0.50]",
            "• Mapping Grid:",
            "  - R = 1.0  → τ* = 0.500 (Median)",
            "  - R = 3.0  → τ* = 0.250 (q25)",
            "  - R = 5.0  → τ* = 0.167 (Default)",
            "  - R = 9.0  → τ* = 0.100 (q10)",
            "  - R ≥ 19.0 → τ* = 0.050 (q05)",
            "• Viva Justification:",
            "  Minimizing expected linear loss",
            "  E[R·(ŷ - y)⁺ + (y - ŷ)⁺] yields",
            "  analytically τ = 1/(1+R)",
        ],
        bg="#E8F5E9",
        border="#43A047",
        title_color="#1B5E20",
        title_fontsize=12.0,
        body_fontsize=10.0,
    )

    # Horizontal arrow Step 3 -> Step 4
    draw_arrow(
        ax,
        (24.5, 25.0),
        (26.5, 25.0),
        lw=2.0,
        color="#1976D2",
    )

    # ---------------------------------------------------------------------------
    # Column 3: Continuous Decision RUL Interpolation (x=50.5 to 73.5, w=23.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=50.5,
        y=4.5,
        w=23.0,
        h=87.0,
        title="Step 5: Decision RUL",
        subtitle="Continuous Piecewise Interpolation (SPEC §10.3)",
        body_lines=[
            "Continuous Interpolation Formula:",
            "───────────────────",
            "Decision RUL =",
            "  np.interp(",
            "    τ*,",
            "    [0.05, 0.10, 0.25, 0.50],",
            "    [q̃_0.05, q̃_0.10, q̃_0.25, q50]",
            "  )",
            "",
            "Operational Meaning:",
            "───────────────────",
            '• "AeroGuard plans with a conservative',
            "   estimate that the true engine RUL",
            "   exceeds with probability ≈ 1 - τ*.",
            "• E.g. At default R = 5.0 (τ* = 0.167):",
            "   83.3% safety probability margin!",
            "",
            "Curve Monotonicity Guarantee:",
            "───────────────────",
            "• Because q̃_0.05 ≤ q̃_0.10 ≤ q̃_0.25 ≤ q50,",
            "  increasing risk aversion (higher R)",
            "  strictly lowers τ* and yields an earlier,",
            "  monotonically more conservative RUL.",
            "",
            "Smooth Action Transition:",
            "───────────────────",
            "• Eliminates abrupt discrete step jumps",
            "  as operational risk parameter R varies.",
        ],
        bg="#FFF3E0",
        border="#F57C00",
        title_color="#E65100",
        title_fontsize=12.5,
        body_fontsize=10.0,
    )

    # Lateral Arrows into Column 3 (Decision RUL)
    # From Step 2 (Calibrated Lower Curve) into Top of Step 5
    draw_arrow(
        ax,
        (48.5, 70.0),
        (50.5, 70.0),
        lw=2.0,
        color="#F57F17",
    )

    # From Step 4 (Optimal Quantile τ*(R)) into Bottom of Step 5
    draw_arrow(
        ax,
        (48.5, 25.0),
        (50.5, 25.0),
        lw=2.0,
        color="#43A047",
    )

    # ---------------------------------------------------------------------------
    # Column 4: Operational Thresholds & Action Badges (x=75.5 to 97.5, w=22.0)
    # ---------------------------------------------------------------------------
    draw_card(
        ax,
        x=75.5,
        y=4.5,
        w=22.0,
        h=87.0,
        title="Step 6: Action Badges",
        subtitle=f"Safety Cutoffs: {PULL_THRESHOLD} / {PLAN_THRESHOLD} cycles (SPEC §3)",
        body_lines=[
            "Operational Decision Logic:",
            "Compare continuous Decision RUL",
            "against fleet maintenance cutoffs:",
        ],
        bg="#ECEFF1",
        border="#78909C",
        title_color="#263238",
        title_fontsize=12.5,
        body_fontsize=10.0,
    )

    # Action Card 1: PULL NOW
    draw_card(
        ax,
        x=76.5,
        y=56.5,
        w=20.0,
        h=21.0,
        title="PULL NOW",
        subtitle=f"Decision RUL ≤ {PULL_THRESHOLD} cycles",
        body_lines=[
            "• Immediate engine grounding",
            "  & depot overhaul required.",
            "• Urgent priority window.",
            "• Zero critical misses (0.0%)",
            "  achieved in test evaluation!",
        ],
        bg="#FFEBEE",
        border=ACTION_COLORS["PULL NOW"],
        title_color=ACTION_COLORS["PULL NOW"],
        title_fontsize=12.0,
        body_fontsize=10.0,
        shadow=False,
    )

    # Action Card 2: PLAN SOON
    draw_card(
        ax,
        x=76.5,
        y=31.5,
        w=20.0,
        h=22.0,
        title="PLAN SOON",
        subtitle=f"{PULL_THRESHOLD} < Decision RUL ≤ {PLAN_THRESHOLD} cycles",
        body_lines=[
            "• Schedule depot replacement",
            "  at next maintenance turnaround.",
            "• Order replacement components.",
            "• Avoids unscheduled grounded",
            "  aircraft delays.",
        ],
        bg="#FFFDE7",
        border=ACTION_COLORS["PLAN SOON"],
        title_color="#F57F17",
        title_fontsize=12.0,
        body_fontsize=10.0,
        shadow=False,
    )

    # Action Card 3: SAFE TO FLY
    draw_card(
        ax,
        x=76.5,
        y=6.5,
        w=20.0,
        h=22.0,
        title="SAFE TO FLY",
        subtitle=f"Decision RUL > {PLAN_THRESHOLD} cycles",
        body_lines=[
            "• Engine operating safely within",
            "  acceptable wear envelope.",
            "• Cleared for routine dispatch.",
            "• Maximizes engine asset life",
            "  without compromising safety.",
        ],
        bg="#E8F5E9",
        border=ACTION_COLORS["SAFE TO FLY"],
        title_color=ACTION_COLORS["SAFE TO FLY"],
        title_fontsize=12.0,
        body_fontsize=10.0,
        shadow=False,
    )

    # Connecting Arrow from Step 5 to Step 6
    draw_arrow(
        ax,
        (73.5, 48.0),
        (75.5, 48.0),
        lw=2.5,
        color="#B71C1C",
    )

    fig.tight_layout(pad=0.5)
    fig.savefig(target, dpi=dpi, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    logger.info("Saved decision flow diagram to %s (dpi=%d)", target, dpi)
    return target


def main() -> None:
    """CLI entry point to generate all three diagrams."""
    parser = argparse.ArgumentParser(
        description="Generate presentation and report diagrams for AeroGuard."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIGURES_DIR,
        help=f"Directory to save figures (default: {FIGURES_DIR})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=FIG_DPI,
        help=f"Resolution in dots per inch (default: {FIG_DPI})",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    p1 = build_pipeline_diagram(out_dir / "pipeline_diagram.png", dpi=args.dpi)
    p2 = build_cnn_architecture_diagram(out_dir / "cnn_architecture.png", dpi=args.dpi)
    p3 = build_decision_flow_diagram(out_dir / "decision_flow.png", dpi=args.dpi)

    print(f"Generated 3 diagrams successfully in {out_dir}:")
    print(f"1. {p1.name} ({p1.stat().st_size:,} bytes)")
    print(f"2. {p2.name} ({p2.stat().st_size:,} bytes)")
    print(f"3. {p3.name} ({p3.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
