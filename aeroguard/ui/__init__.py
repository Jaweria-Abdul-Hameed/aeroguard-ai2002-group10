"""Streamlit user interface components, views, and dashboards for AeroGuard.

Includes the single-engine inspector, fleet health view, performance benchmarks,
and about page.
"""

from __future__ import annotations

from aeroguard.ui import about, components, fleet, inspector, performance, sidebar

__all__ = [
    "about",
    "components",
    "fleet",
    "inspector",
    "performance",
    "sidebar",
]
