"""Shared visual design for the AeroGuard Streamlit application.

Holds the stylesheet and the small HTML building blocks (hero banner, explanation
panels, stat cards, position bar) used by every tab. Blocks are emitted with
``st.html`` so they stay separate from the markdown elements that carry results.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

import streamlit as st

from aeroguard.config import ACTION_COLORS, PLAN_THRESHOLD, PULL_THRESHOLD, RUL_CAP

__all__ = [
    "INTERVAL_FILL",
    "SERIES_DECISION",
    "SERIES_LGBM",
    "SERIES_MEDIAN",
    "SERIES_NEGATIVE",
    "SERIES_POSITIVE",
    "cards",
    "hero",
    "inject_css",
    "note",
    "position_bar",
    "steps",
    "style_figure",
]

# Chart series colours. Red / amber / green are reserved for the three actions.
SERIES_MEDIAN: str = "#2a78d6"
SERIES_DECISION: str = "#eb6834"
SERIES_LGBM: str = "#4a3aa7"
SERIES_POSITIVE: str = "#2a78d6"  # pushes predicted RUL up
SERIES_NEGATIVE: str = "#e34948"  # pushes predicted RUL down
INTERVAL_FILL: str = "rgba(42, 120, 214, 0.16)"

_CSS: str = """
<style>
.block-container {padding-top: 3.8rem; padding-bottom: 3rem; max-width: 1320px;}

.ag-hero {background: linear-gradient(120deg, #0b2036 0%, #14395c 55%, #1f5c8c 100%);
  color: #fff; border-radius: 16px; padding: 26px 30px; margin-bottom: 6px;
  box-shadow: 0 10px 30px rgba(11, 32, 54, 0.18);}
.ag-hero h1 {color: #fff; font-size: 1.75rem; line-height: 1.25; margin: 0 0 8px 0; padding: 0;}
.ag-hero p {color: #d7e6f5; margin: 0; max-width: 880px; font-size: 0.98rem; line-height: 1.55;}
.ag-chips {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
.ag-chip {background: rgba(255, 255, 255, 0.12); border: 1px solid rgba(255, 255, 255, 0.22);
  border-radius: 999px; padding: 4px 12px; font-size: 0.78rem; color: #eef5fc;}

.ag-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px; margin: 6px 0 10px 0;}
.ag-card {background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: 14px 16px; border-top: 3px solid var(--accent, #1F4E79);}
.ag-card .k {font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em;
  color: #64748b; margin-bottom: 4px;}
.ag-card .v {font-size: 1.3rem; font-weight: 700; color: #0f172a; line-height: 1.25;}
.ag-card .d {font-size: 0.84rem; color: #475569; margin-top: 5px; line-height: 1.45;}

.ag-note {border: 1px solid #e2e8f0; border-left: 4px solid var(--accent, #1F4E79);
  background: #f8fafc; border-radius: 10px; padding: 12px 16px; margin: 6px 0 12px 0;
  color: #1e293b; font-size: 0.92rem; line-height: 1.6;}
.ag-note .t {font-weight: 700; margin-bottom: 4px; color: #0f172a;}
.ag-note ul {margin: 4px 0 0 0; padding-left: 20px;}

.ag-steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px; margin: 4px 0 8px 0;}
.ag-step {background: #f1f6fb; border-radius: 12px; padding: 12px 14px;}
.ag-step b {display: inline-block; background: #1F4E79; color: #fff; border-radius: 999px;
  width: 22px; height: 22px; text-align: center; line-height: 22px; font-size: 0.78rem;
  margin-right: 8px;}
.ag-step span {font-weight: 600; color: #0f172a; font-size: 0.9rem;}
.ag-step p {margin: 6px 0 0 0; font-size: 0.83rem; color: #475569; line-height: 1.45;}

.ag-bar {margin: 4px 0 30px 0; position: relative; padding-top: 24px;}
.ag-track {position: relative; height: 20px; border-radius: 6px; display: flex;
  overflow: hidden; gap: 2px;}
.ag-range {position: absolute; top: 30px; height: 8px; background: rgba(15, 23, 42, 0.55);
  border-radius: 4px;}
.ag-mark {position: absolute; top: 20px; width: 3px; height: 28px; background: #0f172a;
  border: 1px solid #fff; transform: translateX(-50%);}
.ag-tag {position: absolute; top: 0; transform: translateX(-50%); font-size: 0.76rem;
  font-weight: 600; white-space: nowrap; color: #0f172a;}
.ag-axis {position: absolute; top: 48px; font-size: 0.72rem; color: #64748b;
  transform: translateX(-50%); white-space: nowrap;}

div[data-testid="stMetric"] {background: #fff; border-radius: 12px;}
div[data-testid="stMetricValue"] {font-size: 1.65rem;}
button[data-baseweb="tab"] p, button[data-testid="stTab"] p {font-size: 1rem; font-weight: 600;}
</style>
"""


def inject_css() -> None:
    """Add the application stylesheet to the current page run."""
    st.html(_CSS)


def hero(title: str, subtitle: str, chips: Sequence[str]) -> None:
    """Render the page banner.

    Args:
        title: Main heading.
        subtitle: One or two sentences describing the application.
        chips: Short fact labels shown under the subtitle.
    """
    chip_html = "".join(f"<span class='ag-chip'>{escape(c)}</span>" for c in chips)
    st.html(
        f"<div class='ag-hero'><h1>{escape(title)}</h1><p>{escape(subtitle)}</p>"
        f"<div class='ag-chips'>{chip_html}</div></div>"
    )


def cards(items: Sequence[tuple[str, str, str] | tuple[str, str, str, str]]) -> None:
    """Render a responsive row of stat cards.

    Args:
        items: Tuples of ``(label, value, detail)`` with an optional accent colour.
    """
    blocks = []
    for item in items:
        label, value, detail = item[:3]
        accent = item[3] if len(item) > 3 else "#1F4E79"
        blocks.append(
            f"<div class='ag-card' style='--accent:{accent}'>"
            f"<div class='k'>{escape(label)}</div><div class='v'>{escape(value)}</div>"
            f"<div class='d'>{escape(detail)}</div></div>"
        )
    st.html(f"<div class='ag-grid'>{''.join(blocks)}</div>")


def note(
    title: str,
    body: str,
    bullets: Sequence[str] = (),
    accent: str = "#1F4E79",
) -> None:
    """Render a titled explanation panel.

    Args:
        title: Panel heading.
        body: Explanatory paragraph (plain text).
        bullets: Optional bullet points (plain text).
        accent: Colour of the left border.
    """
    bullet_html = ""
    if bullets:
        bullet_html = "<ul>" + "".join(f"<li>{escape(b)}</li>" for b in bullets) + "</ul>"
    st.html(
        f"<div class='ag-note' style='--accent:{accent}'><div class='t'>{escape(title)}</div>"
        f"{escape(body)}{bullet_html}</div>"
    )


def steps(items: Sequence[tuple[str, str]]) -> None:
    """Render a numbered "how to use this page" strip.

    Args:
        items: Tuples of ``(step title, step description)``.
    """
    blocks = "".join(
        f"<div class='ag-step'><b>{i}</b><span>{escape(title)}</span><p>{escape(text)}</p></div>"
        for i, (title, text) in enumerate(items, start=1)
    )
    st.html(f"<div class='ag-steps'>{blocks}</div>")


def position_bar(lo: float, median: float, hi: float, decision: float) -> None:
    """Show where an engine sits relative to the maintenance thresholds.

    Args:
        lo: Lower bound of the calibrated interval, in cycles.
        median: Median predicted RUL, in cycles.
        hi: Upper bound of the calibrated interval, in cycles.
        decision: Risk-adjusted decision value, in cycles.
    """
    scale = max(float(RUL_CAP) + 25.0, hi + 5.0)

    def pct(value: float) -> float:
        return 100.0 * min(max(value, 0.0), scale) / scale

    zones = (
        (ACTION_COLORS["PULL NOW"], pct(PULL_THRESHOLD)),
        (ACTION_COLORS["PLAN SOON"], pct(PLAN_THRESHOLD) - pct(PULL_THRESHOLD)),
        (ACTION_COLORS["SAFE TO FLY"], 100.0 - pct(PLAN_THRESHOLD)),
    )
    track = "".join(
        f"<div style='width:{width:.2f}%;background:{color};opacity:0.45'></div>"
        for color, width in zones
    )
    axis = "".join(
        f"<span class='ag-axis' style='left:{pct(v):.2f}%'>{v}</span>"
        for v in (PULL_THRESHOLD, PLAN_THRESHOLD, RUL_CAP)
    )
    tag_left = min(max(pct(decision), 9.0), 91.0)
    st.html(
        "<div class='ag-bar'>"
        f"<span class='ag-tag' style='left:{tag_left:.2f}%'>Planning value {decision:.0f}</span>"
        f"<div class='ag-track'>{track}</div>"
        f"<div class='ag-range' style='left:{pct(lo):.2f}%;"
        f"width:{max(pct(hi) - pct(lo), 0.5):.2f}%'></div>"
        f"<div class='ag-mark' style='left:{pct(decision):.2f}%'></div>"
        f"{axis}</div>"
        "<div style='font-size:0.8rem;color:#64748b;margin-bottom:8px'>"
        "Coloured zones are the three maintenance actions (cycles remaining). "
        f"The dark band is the 80 % interval ({lo:.0f} to {hi:.0f}), "
        f"around a median of {median:.0f}; the upright marker is the value the "
        "action is based on.</div>"
    )


def style_figure(fig, height: int = 380):  # noqa: ANN001, ANN201
    """Apply the shared chart styling and return the same figure.

    Args:
        fig: Plotly figure to modify in place.
        height: Figure height in pixels.

    Returns:
        The modified figure.
    """
    fig.update_layout(
        template="plotly_white",
        height=height,
        font={"color": "#334155", "size": 12},
        title={"font": {"size": 15, "color": "#0f172a"}},
        hoverlabel={"bgcolor": "#ffffff"},
    )
    fig.update_xaxes(gridcolor="#eef2f7", zeroline=False)
    fig.update_yaxes(gridcolor="#eef2f7", zeroline=False)
    return fig
