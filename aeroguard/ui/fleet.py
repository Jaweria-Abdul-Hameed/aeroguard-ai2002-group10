"""Fleet Overview tab for AeroGuard Streamlit application.

Renders fleet-wide prioritization table, action status metric cards,
maintenance plan export, and fleet distribution histograms per ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aeroguard.config import (
    ACTION_COLORS,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    RUL_CAP,
)
from aeroguard.decision import action_from_rul
from aeroguard.inference import (
    AeroGuardPredictor,
    load_demo_fleet,
)
from aeroguard.ui import theme
from aeroguard.ui.components import fmt_interval
from aeroguard.ui.inspector import handle_uploaded_dataframe, render_sample_downloads

logger = logging.getLogger(__name__)

__all__ = ["render"]

_PRIORITY_CARDS: int = 5
_RANGE_CHART_ENGINES: int = 30

# Light background tint styles for table rows
ACTION_ROW_STYLES: dict[str, str] = {
    "PULL NOW": "background-color: rgba(220, 38, 38, 0.15); color: #111827; font-weight: 500;",
    "PLAN SOON": "background-color: rgba(245, 158, 11, 0.15); color: #111827; font-weight: 500;",
    "SAFE TO FLY": "background-color: rgba(16, 185, 129, 0.15); color: #111827; font-weight: 500;",
}


def _hash_dataframe(df: pd.DataFrame) -> str:
    """Return a deterministic sha256 hex digest representing DataFrame contents.

    Args:
        df: Input pandas DataFrame to hash.

    Returns:
        Hexadecimal string digest.
    """
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()


@st.cache_data(show_spinner="Loading fleet telemetry...")
def _get_demo_fleet(tag: str, source: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load and cache demonstration fleet raw telemetry and targets.

    Args:
        tag: Model tag identifier string (e.g. ``"fd001"``).
        source: Fleet data source identifier (``"test"`` or ``"holdout"``).

    Returns:
        Tuple ``(df_raw, truth_df)`` containing fleet telemetry and optional targets.
    """
    return load_demo_fleet(tag=tag, source=source)


@st.cache_data(show_spinner="Computing fleet quantile predictions...")
def _get_cached_fleet_quantiles(
    tag: str,
    data_hash: str,
    _predictor: AeroGuardPredictor,
    _df_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Compute and cache fleet-wide calibrated quantiles at last available cycle.

    Extracts the final window per engine and generates calibrated quantiles
    without applying the cost-aware decision rule, allowing instant re-ranking
    when the cost ratio R is modified.

    Args:
        tag: Model tag identifier string.
        data_hash: Deterministic hash of ``_df_raw``.
        _predictor: Active :class:`AeroGuardPredictor` instance.
        _df_raw: Fleet trajectory raw DataFrame.

    Returns:
        DataFrame containing one row per engine with calibrated quantiles.
    """
    return _predictor.predict_fleet_quantiles(_df_raw)


def _style_action_row(row: pd.Series) -> list[str]:
    """Return CSS styling list for a single DataFrame row tinted by maintenance action.

    Args:
        row: Series representing a single table row with an ``"Action"`` field.

    Returns:
        List of CSS style strings corresponding to row columns.
    """
    action = str(row.get("Action", "")).strip()
    style = ACTION_ROW_STYLES.get(action, "")
    return [style] * len(row)


def _build_fleet_histogram(
    decided_df: pd.DataFrame,
    R: float,  # noqa: N803
    tau_star: float,
) -> go.Figure:
    """Construct Plotly stacked histogram of decision RUL colored by action.

    Args:
        decided_df: Fleet DataFrame with ``decision_rul`` and ``action`` columns.
        R: Asymmetric cost ratio for display in title.
        tau_star: Optimal decision quantile for display in title.

    Returns:
        Configured :class:`go.Figure` histogram.
    """
    fig = go.Figure()
    max_rul = float(decided_df["decision_rul"].max()) if not decided_df.empty else float(RUL_CAP)
    upper_bound = max(float(RUL_CAP) + 5.0, max_rul + 10.0)

    for action in ["PULL NOW", "PLAN SOON", "SAFE TO FLY"]:
        subset = decided_df[decided_df["action"] == action]
        if not subset.empty:
            fig.add_trace(
                go.Histogram(
                    x=subset["decision_rul"],
                    name=action,
                    marker_color=ACTION_COLORS[action],
                    opacity=0.85,
                    autobinx=False,
                    xbins=dict(start=0.0, end=upper_bound, size=5.0),
                    hovertemplate=(
                        f"<b>{action}</b><br>"
                        "Decision RUL: %{x:.1f} cycles<br>"
                        "Engines: %{y}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        barmode="stack",
        title=dict(
            text=f"Fleet Decision RUL Distribution by Action (R={R:g}, τ*={tau_star:.3f})",
            font=dict(size=15),
        ),
        xaxis=dict(
            title="Decision RUL (cycles)",
            zeroline=True,
            range=[0.0, upper_bound],
        ),
        yaxis=dict(
            title="Number of Engines",
            zeroline=True,
        ),
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        margin=dict(l=40, r=40, t=60, b=40),
    )

    fig.add_vline(
        x=PULL_THRESHOLD,
        line_dash="dash",
        line_color=ACTION_COLORS["PULL NOW"],
        line_width=2.0,
        annotation_text=f"PULL NOW (≤ {PULL_THRESHOLD} cyc)",
        annotation_position="top left",
    )
    fig.add_vline(
        x=PLAN_THRESHOLD,
        line_dash="dash",
        line_color=ACTION_COLORS["PLAN SOON"],
        line_width=2.0,
        annotation_text=f"PLAN SOON (≤ {PLAN_THRESHOLD} cyc)",
        annotation_position="top right",
    )
    return fig


def _build_fleet_bar_chart(
    decided_df: pd.DataFrame,
    R: float,  # noqa: N803
) -> go.Figure:
    """Construct Plotly bar chart of engines ranked ascending by decision RUL.

    Args:
        decided_df: Fleet DataFrame sorted ascending by ``decision_rul``.
        R: Asymmetric cost ratio for display in title.

    Returns:
        Configured :class:`go.Figure` bar chart.
    """
    fig = go.Figure()
    for action in ["PULL NOW", "PLAN SOON", "SAFE TO FLY"]:
        subset = decided_df[decided_df["action"] == action]
        if not subset.empty:
            fig.add_trace(
                go.Bar(
                    x=[f"Eng {int(eid)}" for eid in subset["engine_id"]],
                    y=subset["decision_rul"],
                    name=action,
                    marker_color=ACTION_COLORS[action],
                    hovertemplate=(
                        "<b>Engine %{x}</b><br>Decision RUL: %{y:.1f} cycles<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title=dict(
            text=f"Ranked Fleet Engines by Decision RUL (R={R:g})",
            font=dict(size=15),
        ),
        xaxis=dict(
            title="Engine (sorted by maintenance urgency)",
            tickangle=-45,
        ),
        yaxis=dict(
            title="Decision RUL (cycles)",
        ),
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        margin=dict(l=40, r=40, t=60, b=80),
    )

    fig.add_hline(
        y=PULL_THRESHOLD,
        line_dash="dash",
        line_color=ACTION_COLORS["PULL NOW"],
        line_width=2.0,
        annotation_text=f"PULL NOW (≤ {PULL_THRESHOLD} cyc)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=PLAN_THRESHOLD,
        line_dash="dash",
        line_color=ACTION_COLORS["PLAN SOON"],
        line_width=2.0,
        annotation_text=f"PLAN SOON (≤ {PLAN_THRESHOLD} cyc)",
        annotation_position="top left",
    )
    return fig


def _render_priority(decided_df: pd.DataFrame) -> None:
    """Show the most urgent engines as cards."""
    cards = []
    for rank, row in enumerate(decided_df.head(_PRIORITY_CARDS).itertuples(), start=1):
        action = str(row.action)
        cards.append(
            (
                f"Priority {rank} · {action.title()}",
                f"Engine {int(row.engine_id)}",
                f"Planning value {row.decision_rul:.1f} cycles; median {row.q50:.1f}, "
                f"range {row.lo:.0f} to {row.hi:.0f}.",
                ACTION_COLORS.get(action, "#1F4E79"),
            )
        )
    st.markdown("#### 🔎 Look at these first")
    theme.cards(cards)


def _build_range_chart(decided_df: pd.DataFrame) -> go.Figure:
    """Median and 80 % interval for the most urgent engines, one row per engine."""
    subset = decided_df.head(_RANGE_CHART_ENGINES).iloc[::-1]
    labels = [f"Eng {int(e)}" for e in subset["engine_id"]]
    fig = go.Figure()
    for action in ["PULL NOW", "PLAN SOON", "SAFE TO FLY"]:
        mask = (subset["action"] == action).to_numpy()
        if not mask.any():
            continue
        part = subset[mask]
        fig.add_trace(
            go.Scatter(
                x=part["q50"],
                y=[label for label, keep in zip(labels, mask, strict=True) if keep],
                mode="markers",
                name=action,
                marker=dict(size=10, color=ACTION_COLORS[action]),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=part["hi"] - part["q50"],
                    arrayminus=part["q50"] - part["lo"],
                    color=ACTION_COLORS[action],
                    thickness=2,
                    width=0,
                ),
                hovertemplate="%{y}: median %{x:.1f} cycles<extra></extra>",
            )
        )
    for value in (PULL_THRESHOLD, PLAN_THRESHOLD):
        fig.add_vline(x=value, line_dash="dot", line_color="#64748b", line_width=1.5)
    fig.update_layout(
        title=f"Most urgent {len(subset)} engines: median and 80 % interval",
        xaxis_title="Remaining Useful Life (cycles)",
        yaxis=dict(categoryorder="array", categoryarray=labels),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        margin=dict(l=60, r=30, t=70, b=40),
    )
    return theme.style_figure(fig, height=max(320, 22 * len(subset) + 120))


def _render_truth_check(decided_df: pd.DataFrame, truth_df: pd.DataFrame) -> None:
    """Compare fleet actions with the known outcome at each engine's last cycle."""
    merged = decided_df.merge(
        truth_df[["engine_id", "cycle", "rul"]], on=["engine_id", "cycle"], how="inner"
    )
    if merged.empty:
        return
    truth_action = pd.Series(action_from_rul(merged["rul"].to_numpy()), index=merged.index)
    urgent = truth_action == "PULL NOW"
    caught = int((urgent & (merged["action"] == "PULL NOW")).sum())
    missed_safe = int((urgent & (merged["action"] == "SAFE TO FLY")).sum())
    early = int(((truth_action == "SAFE TO FLY") & (merged["action"] != "SAFE TO FLY")).sum())

    with st.expander("🎯 How right were these calls? (known outcomes for this demo fleet)"):
        theme.cards(
            [
                (
                    "Same action as truth",
                    f"{int((truth_action == merged['action']).sum())} of {len(merged)}",
                    "Compared with deciding on the true remaining life.",
                ),
                (
                    "Urgent engines caught",
                    f"{caught} of {int(urgent.sum())}",
                    "True RUL within the pull limit and flagged PULL NOW.",
                ),
                (
                    "Urgent called safe",
                    str(missed_safe),
                    "The dangerous mistake. Fewer is better.",
                ),
                (
                    "Healthy flagged early",
                    str(early),
                    "The price of caution: maintenance planned sooner than needed.",
                ),
            ]
        )
        table = pd.crosstab(truth_action, merged["action"]).rename_axis(
            index="True action", columns=None
        )
        st.markdown("Rows are the true action, columns are what AeroGuard recommended.")
        st.dataframe(table.reset_index(), width="stretch", hide_index=True)


def render(
    predictor: AeroGuardPredictor | None,
    tag: str,
    R: float,  # noqa: N803
    *args: Any,
    **kwargs: Any,
) -> None:
    """Render Tab 2: Fleet Overview prioritization and maintenance planning.

    Args:
        predictor: Active :class:`AeroGuardPredictor` instance, or None if load failed.
        tag: Model tag identifier string (e.g. ``"fd001"``).
        R: Asymmetric cost ratio for maintenance policy classification.
        *args: Additional positional arguments for compatibility.
        **kwargs: Additional keyword arguments for compatibility.
    """
    if predictor is None:
        st.warning("No trained predictor available. Select a valid model tag in the sidebar.")
        return

    st.subheader("🛫 Fleet Prioritisation & Maintenance Planning")
    theme.steps(
        [
            ("Load a fleet", "A NASA demo fleet or your own multi-engine CSV."),
            ("Set the risk level", "The cost ratio R in the sidebar re-ranks instantly."),
            ("Work the list", "Most urgent engines first, with their uncertainty ranges."),
            ("Export", "Download the maintenance plan as a CSV file."),
        ]
    )
    st.markdown(
        "Overview of all engines at their last reported cycle, ranked by asymmetric "
        "cost-aware decision RUL. Adjust the cost ratio **R** in the sidebar to simulate "
        "conservative vs. aggressive overhaul scheduling."
    )

    source_choice = st.radio(
        "Fleet Telemetry Source",
        options=[
            "Official test fleet",
            "Holdout run-to-failure engines",
            "Upload CSV",
        ],
        horizontal=True,
        help="Select C-MAPSS demonstration fleet or upload an operational fleet CSV.",
        key="fleet_source_radio",
    )

    df_raw: pd.DataFrame | None = None
    truth_df: pd.DataFrame | None = None

    if source_choice == "Official test fleet":
        try:
            df_raw, truth_df = _get_demo_fleet(tag, "test")
        except Exception as exc:
            st.error(f"Failed to load official test fleet: {exc}")
            return
    elif source_choice == "Holdout run-to-failure engines":
        try:
            df_raw, truth_df = _get_demo_fleet(tag, "holdout")
        except Exception as exc:
            st.error(f"Failed to load holdout engines: {exc}")
            return
    elif source_choice == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload fleet trajectory CSV",
            type=["csv"],
            key="fleet_csv_uploader",
            help=(
                "Upload a CSV with the 26 C-MAPSS columns. "
                "Sample files are located in data/sample/."
            ),
        )
        render_sample_downloads("fleet_sample")
        if uploaded_file is not None:
            cleaned_df, messages = handle_uploaded_dataframe(uploaded_file)
            for err in messages.errors:
                st.error(err)
            for warn in messages.warnings:
                st.warning(warn)

            if cleaned_df is None:
                return

            df_raw = cleaned_df
            st.session_state["last_uploaded_df"] = cleaned_df
        elif st.session_state.get("last_uploaded_df") is not None:
            df_raw = st.session_state["last_uploaded_df"]
            n_eng = len(df_raw["engine_id"].unique())
            st.info(
                f"Using previously uploaded fleet ({n_eng} engines). "
                "Upload a new file above to replace it."
            )
        else:
            st.info(
                "Please upload a CSV file to inspect fleet telemetry. "
                "Representative sample files are available in `data/sample/`."
            )
            return

    if df_raw is None or df_raw.empty:
        st.warning("No fleet telemetry available to display.")
        return

    if source_choice == "Upload CSV":
        range_errors = predictor.check_input_range(df_raw)
        if range_errors:
            for err in range_errors:
                st.error(err)
            return

    # Compute or retrieve cached quantiles (does NOT rerun when R changes)
    data_hash = _hash_dataframe(df_raw)
    try:
        fleet_quantiles = _get_cached_fleet_quantiles(
            tag=tag,
            data_hash=data_hash,
            _predictor=predictor,
            _df_raw=df_raw,
        )
    except Exception as exc:
        st.error(f"Failed to compute fleet quantile predictions: {exc}")
        return

    # Apply decision rule at current R (instant, re-ranks instantly)
    try:
        decided_df = (
            predictor.decide(fleet_quantiles, R)
            .sort_values("decision_rul", ascending=True)
            .reset_index(drop=True)
        )
    except Exception as exc:
        st.error(f"Failed to apply decision rule to fleet predictions: {exc}")
        return

    tau_star = float(decided_df["tau"].iloc[0]) if not decided_df.empty else 1.0 / (1.0 + R)

    # 1. Metric Cards: Action counts across the fleet
    n_total = len(decided_df)
    n_pull = int((decided_df["action"] == "PULL NOW").sum())
    n_plan = int((decided_df["action"] == "PLAN SOON").sum())
    n_safe = int((decided_df["action"] == "SAFE TO FLY").sum())

    col_pull, col_plan, col_safe = st.columns(3)
    with col_pull:
        st.metric(
            border=True,
            label="🚨 PULL NOW",
            value=f"{n_pull} engines",
            delta=f"{n_pull / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="inverse",
            delta_arrow="off",
            help=f"Immediate shop removal required (Decision RUL ≤ {PULL_THRESHOLD} cycles).",
        )
    with col_plan:
        st.metric(
            border=True,
            label="⚠️ PLAN SOON",
            value=f"{n_plan} engines",
            delta=f"{n_plan / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="off",
            delta_arrow="off",
            help=(
                f"Schedule maintenance within {PLAN_THRESHOLD} cycles "
                f"({PULL_THRESHOLD} < Decision RUL ≤ {PLAN_THRESHOLD} cycles)."
            ),
        )
    with col_safe:
        st.metric(
            border=True,
            label="✅ SAFE TO FLY",
            value=f"{n_safe} engines",
            delta=f"{n_safe / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="normal",
            delta_arrow="off",
            help=f"Safe for continued operations (Decision RUL > {PLAN_THRESHOLD} cycles).",
        )

    theme.note(
        "Fleet summary",
        f"{n_pull + n_plan} of {n_total} engines need maintenance attention at R = {R:g}: "
        f"{n_pull} should come off wing now and {n_plan} should be booked in soon. The "
        f"typical (median) engine has about {decided_df['q50'].median():.0f} cycles left. "
        "Raising R moves borderline engines into the more urgent groups.",
    )
    _render_priority(decided_df)

    # 2. Plotly Fleet Distribution Chart
    chart_view = st.radio(
        "Fleet Visualization Mode",
        options=["Distribution Histogram", "Ranked Engine Bars", "Uncertainty Ranges"],
        horizontal=True,
        key="fleet_chart_view_radio",
        help="Histogram of the fleet, per-engine ranking, or intervals for the most urgent.",
    )

    if chart_view == "Distribution Histogram":
        fig = theme.style_figure(_build_fleet_histogram(decided_df, R=R, tau_star=tau_star), 400)
    elif chart_view == "Ranked Engine Bars":
        fig = theme.style_figure(_build_fleet_bar_chart(decided_df, R=R), 420)
    else:
        fig = _build_range_chart(decided_df)

    st.plotly_chart(fig, width="stretch")

    # 3. Styled Fleet Prioritisation Table & Export
    st.markdown("### 📋 Prioritised Maintenance Schedule")

    display_df = pd.DataFrame(
        {
            "Engine": decided_df["engine_id"].astype(int),
            "Cycle": decided_df["cycle"].astype(int),
            "Median RUL": decided_df["q50"].round(1),
            "80 % interval": [
                fmt_interval(float(lo), float(hi))
                for lo, hi in zip(decided_df["lo"], decided_df["hi"], strict=True)
            ],
            "Decision RUL": decided_df["decision_rul"].round(1),
            "Action": decided_df["action"].astype(str),
        }
    )

    csv_data = display_df.to_csv(index=False)
    st.download_button(
        label="Download maintenance plan (CSV)",
        data=csv_data,
        file_name=f"aeroguard_maintenance_plan_{tag}_R{R:g}.csv",
        mime="text/csv",
        help="Export current fleet prioritization schedule as a CSV file.",
        key="fleet_download_csv_btn",
    )

    shown_actions = st.multiselect(
        "Show only these actions",
        options=["PULL NOW", "PLAN SOON", "SAFE TO FLY"],
        default=["PULL NOW", "PLAN SOON", "SAFE TO FLY"],
        help="Filters the table only. The download above always holds the full fleet.",
        key="fleet_action_filter",
    )
    visible_df = display_df[display_df["Action"].isin(shown_actions)]

    styled_df = visible_df.style.apply(_style_action_row, axis=1).format(
        {
            "Median RUL": "{:.1f}",
            "Decision RUL": "{:.1f}",
        }
    )
    st.dataframe(
        styled_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Median RUL": st.column_config.NumberColumn(
                "Median RUL (cycles)",
                help="Median Remaining Useful Life in cycles",
            ),
            "Decision RUL": st.column_config.NumberColumn(
                "Decision RUL (cycles)",
                help="Risk-adjusted Decision RUL in cycles",
            ),
        },
    )

    if truth_df is not None and not truth_df.empty:
        _render_truth_check(decided_df, truth_df)
