"""Sidebar navigation, model selection, and risk parameter controls for AeroGuard.

Renders global configuration controls in the Streamlit sidebar, including the
model artifact selector, the asymmetric cost ratio slider R (with live tau*
explanation), and the airworthiness disclaimer specified in ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

import streamlit as st

from aeroguard.config import (
    ACTION_COLORS,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    R_DEFAULT,
    R_MAX,
    R_MIN,
    WINDOW,
)
from aeroguard.decision import explain_tau
from aeroguard.inference import available_tags

logger = logging.getLogger(__name__)

__all__ = [
    "DISCLAIMER_TEXT",
    "TAG_LABELS",
    "render_sidebar",
]

TAG_LABELS: Mapping[str, str] = {
    "fd001": "FD001 – single condition (CNN)",
    "fd002_regime": "FD002 – regime-aware (CNN)",
}

DISCLAIMER_TEXT: str = (
    "Decision support on simulated NASA C-MAPSS data. Not for real airworthiness decisions."
)


def render_sidebar() -> tuple[str, float]:
    """Render global sidebar controls and return selected model tag and cost ratio.

    Returns:
        Tuple ``(tag, R)`` containing the active model tag string and the
        float cost ratio R.
    """
    st.sidebar.header("⚙️ Global Configuration")
    st.sidebar.markdown("These two settings apply to every tab.")

    tags = available_tags()
    if not tags:
        st.sidebar.warning("No trained model artifacts found in models/.")
        selected_tag = "fd001"
    else:
        selected_tag = st.sidebar.selectbox(
            "Model Artifact",
            options=tags,
            index=0,
            format_func=lambda t: TAG_LABELS.get(t, t),
            help="Select the trained deep neural network and calibration bundle.",
        )

    st.sidebar.caption(
        "FD001: one flight condition (sea level). FD002: six altitude / speed regimes, "
        "normalised separately for each."
    )

    st.sidebar.subheader("Maintenance Policy Risk")
    cost_ratio = st.sidebar.slider(
        "Cost ratio R (penalty for late vs. early pull)",
        min_value=float(R_MIN),
        max_value=float(R_MAX),
        value=float(R_DEFAULT),
        step=0.5,
        help="Ratio of penalty for an in-service failure (over-estimation) "
        "versus premature maintenance (under-estimation).",
    )

    caption = explain_tau(cost_ratio)
    st.sidebar.caption(caption)

    st.sidebar.caption(
        "R = 1 treats an early and a late removal as equally costly. A higher R plans "
        "against a more pessimistic estimate, so engines are pulled sooner."
    )

    st.sidebar.subheader("Action guide")
    rows = (
        ("PULL NOW", f"{PULL_THRESHOLD} cycles or fewer"),
        ("PLAN SOON", f"{PULL_THRESHOLD} to {PLAN_THRESHOLD} cycles"),
        ("SAFE TO FLY", f"more than {PLAN_THRESHOLD} cycles"),
    )
    st.sidebar.html(
        "".join(
            f"<div style='display:flex;align-items:center;gap:10px;margin:5px 0;"
            f"font-size:0.84rem'><span style='width:12px;height:12px;border-radius:3px;"
            f"background:{ACTION_COLORS[name]}'></span><b>{name}</b>"
            f"<span style='color:#64748b'>{text}</span></div>"
            for name, text in rows
        )
    )
    st.sidebar.caption(
        f"A cycle is one flight. Each prediction uses the last {WINDOW} cycles of sensor data."
    )

    st.sidebar.divider()
    st.sidebar.caption(f"ℹ️ **Disclaimer:** {DISCLAIMER_TEXT}")

    return str(selected_tag), float(cost_ratio)
