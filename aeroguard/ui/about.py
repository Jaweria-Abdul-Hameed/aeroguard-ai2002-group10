"""About and methodology tab for AeroGuard Streamlit application.

Renders project background, architecture and pipeline diagrams, mathematical
derivations for the cost-aware decision rule, data limitations, and team credits.
Full implementation coming in T041.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

__all__ = ["render"]


def render(*args: Any, **kwargs: Any) -> None:
    """Render placeholder for the How it works tab."""
    st.info("Coming in T041: How it works tab.")
