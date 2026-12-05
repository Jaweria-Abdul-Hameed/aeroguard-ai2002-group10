"""AeroGuard — Jet Engine Remaining Useful Life (RUL) Prediction & Decision Support.

Streamlit application providing diagnostic telemetry inspection, fleet-wide
risk-adjusted maintenance scheduling, offline benchmark evidence, and
methodological documentation on simulated NASA C-MAPSS turbofan data.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import streamlit as st

from aeroguard.inference import AeroGuardPredictor, load_demo_fleet
from aeroguard.ui import about, fleet, inspector, performance, sidebar, theme

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Loading AeroGuard predictor...")
def get_predictor(tag: str) -> AeroGuardPredictor:
    """Load and cache the AeroGuard unified predictor for the specified tag.

    Args:
        tag: Model tag identifier (e.g. ``"fd001"`` or ``"fd002_regime"``).

    Returns:
        Initialised and cached :class:`AeroGuardPredictor` instance.
    """
    return AeroGuardPredictor.from_artifacts(tag)


@st.cache_data(show_spinner="Loading demo fleet data...")
def get_demo_fleet(tag: str, source: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load and cache demonstration fleet raw telemetry and ground-truth targets.

    Args:
        tag: Model tag identifier (e.g. ``"fd001"``).
        source: Demonstration fleet source (``"test"`` or ``"holdout"``).

    Returns:
        Tuple ``(df_raw, truth_df)`` containing fleet telemetry and targets.
    """
    return load_demo_fleet(tag=tag, source=source)


def main() -> None:
    """Main application layout and tab navigation entrypoint."""
    st.set_page_config(
        page_title="AeroGuard",
        page_icon="✈️",
        layout="wide",
    )

    theme.inject_css()
    theme.hero(
        "✈️ AeroGuard: Jet Engine RUL & Maintenance Decision Support",
        "How many flights does this engine have left, how sure are we, and what should "
        "the maintenance planner do about it? AeroGuard reads the last 30 flight cycles "
        "of sensor data, predicts a range for the Remaining Useful Life with a neural "
        "network, and turns that range into a clear maintenance action.",
        (
            "Quantile 1D-CNN",
            "Calibrated 80 % intervals",
            "Cost-aware decisions",
            "NASA C-MAPSS simulated data",
            "AI2002 · Path A · Group 10",
        ),
    )

    tag, cost_ratio = sidebar.render_sidebar()

    try:
        predictor = get_predictor(tag)
    except Exception as exc:
        st.error(f"Error loading model artifacts for '{tag}': {exc}")
        predictor = None

    if predictor is not None and tag != "fd001":
        st.info(
            "Regime-aware FD002 model selected. The Model Performance tab reports the "
            "FD001 benchmark, with FD002 results in its cross-condition section."
        )

    tab_inspector, tab_fleet, tab_perf, tab_about = st.tabs(
        [
            "🔧 Engine Inspector",
            "🛫 Fleet Overview",
            "📊 Model Performance",
            "ℹ️ How it works",
        ]
    )

    with tab_inspector:
        inspector.render(predictor=predictor, tag=tag, R=cost_ratio)

    with tab_fleet:
        fleet.render(predictor=predictor, tag=tag, R=cost_ratio)

    with tab_perf:
        performance.render(predictor=predictor, tag=tag, R=cost_ratio)

    with tab_about:
        about.render(predictor=predictor, tag=tag, R=cost_ratio)


if __name__ == "__main__":
    main()
