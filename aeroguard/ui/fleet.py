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
from aeroguard.inference import (
    AeroGuardPredictor,
    load_demo_fleet,
)
from aeroguard.ui.components import fmt_interval
from aeroguard.ui.inspector import handle_uploaded_dataframe

logger = logging.getLogger(__name__)

__all__ = ["render"]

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

    if source_choice == "Official test fleet":
        try:
            df_raw, _ = _get_demo_fleet(tag, "test")
        except Exception as exc:
            st.error(f"Failed to load official test fleet: {exc}")
            return
    elif source_choice == "Holdout run-to-failure engines":
        try:
            df_raw, _ = _get_demo_fleet(tag, "holdout")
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
            label="🚨 PULL NOW",
            value=f"{n_pull} engines",
            delta=f"{n_pull / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="inverse",
            help=f"Immediate shop removal required (Decision RUL ≤ {PULL_THRESHOLD} cycles).",
        )
    with col_plan:
        st.metric(
            label="⚠️ PLAN SOON",
            value=f"{n_plan} engines",
            delta=f"{n_plan / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="off",
            help=(
                f"Schedule maintenance within {PLAN_THRESHOLD} cycles "
                f"({PULL_THRESHOLD} < Decision RUL ≤ {PLAN_THRESHOLD} cycles)."
            ),
        )
    with col_safe:
        st.metric(
            label="✅ SAFE TO FLY",
            value=f"{n_safe} engines",
            delta=f"{n_safe / n_total * 100:.1f} % of fleet" if n_total > 0 else None,
            delta_color="normal",
            help=f"Safe for continued operations (Decision RUL > {PLAN_THRESHOLD} cycles).",
        )

    # 2. Plotly Fleet Distribution Chart
    chart_view = st.radio(
        "Fleet Visualization Mode",
        options=["Distribution Histogram", "Ranked Engine Bars"],
        horizontal=True,
        key="fleet_chart_view_radio",
        help="Toggle between fleet decision RUL histogram and per-engine bar ranking.",
    )

    if chart_view == "Distribution Histogram":
        fig = _build_fleet_histogram(decided_df, R=R, tau_star=tau_star)
    else:
        fig = _build_fleet_bar_chart(decided_df, R=R)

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

    styled_df = display_df.style.apply(_style_action_row, axis=1).format(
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
