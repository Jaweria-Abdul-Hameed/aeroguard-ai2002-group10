"""Reusable visual UI components for the AeroGuard Streamlit application.

Provides HTML badges, formatted interval strings, and shared presentation
elements used across the single-engine inspector, fleet overview, and model
performance dashboards.
"""

from __future__ import annotations

import logging

from aeroguard.config import ACTION_COLORS

logger = logging.getLogger(__name__)

__all__ = [
    "action_badge",
    "fmt_interval",
]

_DEFAULT_BADGE_COLOR: str = "#1F4E79"

_ACTION_ICONS: dict[str, str] = {"PULL NOW": "⛔", "PLAN SOON": "🛠️", "SAFE TO FLY": "✅"}
_ACTION_HINTS: dict[str, str] = {
    "PULL NOW": "Remove the engine for inspection before its next flight.",
    "PLAN SOON": "Book a shop slot and spares now; keep monitoring each cycle.",
    "SAFE TO FLY": "No maintenance action needed; continue routine monitoring.",
}


def action_badge(action: str, decision_rul: float | None = None) -> str:
    """Return a styled HTML block representing an operational maintenance action.

    Args:
        action: Operational action string, typically one of ``"PULL NOW"``,
            ``"PLAN SOON"``, or ``"SAFE TO FLY"``.
        decision_rul: Optional risk-adjusted decision RUL in flight cycles.

    Returns:
        HTML string containing an inline-styled block suitable for rendering
        via ``st.markdown(..., unsafe_allow_html=True)``.
    """
    clean_action = str(action).strip()
    bg_color = ACTION_COLORS.get(clean_action, _DEFAULT_BADGE_COLOR)

    # Use dark text on bright amber for readability; white on dark red / green
    text_color = "#111827" if clean_action == "PLAN SOON" else "#ffffff"

    rul_markup = ""
    if decision_rul is not None:
        rul_markup = (
            f"<div style='font-size: 1.05rem; font-weight: 500; margin-top: 6px; opacity: 0.95;'>"
            f"Decision RUL: {decision_rul:.1f} cycles</div>"
        )

    icon = _ACTION_ICONS.get(clean_action, "")
    hint = _ACTION_HINTS.get(clean_action, "")
    hint_markup = (
        f"<div style='font-size: 0.92rem; margin-top: 6px; opacity: 0.92;'>{hint}</div>"
        if hint
        else ""
    )

    return (
        f"<div style='background-color: {bg_color}; color: {text_color}; "
        f"padding: 20px 24px; border-radius: 14px; text-align: center; "
        f"box-shadow: 0 8px 22px rgba(15, 23, 42, 0.16); margin-bottom: 12px;'>"
        f"<div style='font-size: 1.9rem; font-weight: 800; letter-spacing: 1px;'>"
        f"{icon} {clean_action}</div>"
        f"{rul_markup}"
        f"{hint_markup}"
        f"</div>"
    )


def fmt_interval(
    lo: float,
    hi: float,
    precision: int = 1,
    unit: str = "cycles",
) -> str:
    """Format a prediction interval [lo, hi] into a human-readable string.

    Args:
        lo: Lower bound of the interval.
        hi: Upper bound of the interval.
        precision: Decimal precision for each numeric bound (default 1).
        unit: Optional unit suffix (default ``"cycles"``). If empty string or
            whitespace, no unit suffix is appended.

    Returns:
        Formatted interval string, e.g. ``"[12.3, 45.6] cycles"``.
    """
    clean_unit = unit.strip()
    if clean_unit:
        return f"[{lo:.{precision}f}, {hi:.{precision}f}] {clean_unit}"
    return f"[{lo:.{precision}f}, {hi:.{precision}f}]"
