"""Unit and AppTest integration tests for the AeroGuard Streamlit application.

Verifies the Streamlit app harness, theme configuration, sidebar risk controls,
tab placeholders, and reusable presentation components per ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from aeroguard.config import ACTION_COLORS, R_DEFAULT, R_MAX, ROOT
from aeroguard.ui.components import action_badge, fmt_interval
from aeroguard.ui.sidebar import DISCLAIMER_TEXT


def test_streamlit_config_toml_exists_and_valid() -> None:
    """Verify that .streamlit/config.toml defines required theme and server settings."""
    config_path = ROOT / ".streamlit" / "config.toml"
    assert config_path.is_file(), f"Missing config file at {config_path}"

    text = config_path.read_text(encoding="utf-8")
    assert 'primaryColor = "#1F4E79"' in text
    assert 'base = "light"' in text
    assert "headless = true" in text


def test_components_action_badge() -> None:
    """Verify action badge HTML rendering with colors, accessible contrast, and RUL."""
    # Test PULL NOW
    badge_pull = action_badge("PULL NOW", 12.3)
    assert "PULL NOW" in badge_pull
    assert ACTION_COLORS["PULL NOW"] in badge_pull
    assert "Decision RUL: 12.3 cycles" in badge_pull
    assert "#ffffff" in badge_pull

    # Test PLAN SOON (dark text on amber)
    badge_plan = action_badge("PLAN SOON", 28.7)
    assert "PLAN SOON" in badge_plan
    assert ACTION_COLORS["PLAN SOON"] in badge_plan
    assert "Decision RUL: 28.7 cycles" in badge_plan
    assert "#111827" in badge_plan

    # Test SAFE TO FLY without decision RUL
    badge_safe = action_badge("SAFE TO FLY")
    assert "SAFE TO FLY" in badge_safe
    assert ACTION_COLORS["SAFE TO FLY"] in badge_safe
    assert "Decision RUL" not in badge_safe

    # Test fallback color for arbitrary action
    badge_custom = action_badge("CUSTOM STATUS")
    assert "CUSTOM STATUS" in badge_custom
    assert "#1F4E79" in badge_custom


def test_components_fmt_interval() -> None:
    """Verify prediction interval formatting across precisions and units."""
    # Standard default format
    assert fmt_interval(10.2, 25.8) == "[10.2, 25.8] cycles"

    # No unit
    assert fmt_interval(10.2, 25.8, unit="") == "[10.2, 25.8]"

    # Higher precision
    assert fmt_interval(10.234, 25.876, precision=2) == "[10.23, 25.88] cycles"

    # Custom unit
    assert fmt_interval(5.0, 15.0, precision=0, unit="flights") == "[5, 15] flights"


def test_app_test_harness_renders_and_updates_slider() -> None:
    """Run AppTest on app.py: check 4 tabs, default slider, R=20 update, and zero exceptions."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()

    # App runs cleanly without unhandled exceptions
    assert not at.exception, f"App execution failed with exceptions: {at.exception}"

    # 4 tabs exist with expected titles
    assert len(at.tabs) == 4
    tab_labels = [tab.label for tab in at.tabs]
    expected_labels = [
        "🔧 Engine Inspector",
        "🛫 Fleet Overview",
        "📊 Model Performance",
        "ℹ️ How it works",
    ]
    assert tab_labels == expected_labels

    # 4 placeholder info messages present
    info_texts = [info.value for info in at.info]
    assert any("Coming in T037" in text for text in info_texts)
    assert any("Coming in T038" in text for text in info_texts)
    assert any("Coming in T039" in text for text in info_texts)
    assert any("Coming in T041" in text for text in info_texts)

    # Sidebar slider exists and has default value 5.0
    sliders = at.sidebar.slider
    assert len(sliders) >= 1
    cost_slider = sliders[0]
    assert cost_slider.value == float(R_DEFAULT)

    # Disclaimer text present in sidebar
    disclaimer_found = any(DISCLAIMER_TEXT in caption.value for caption in at.sidebar.caption)
    assert disclaimer_found, "Airworthiness disclaimer missing from sidebar"

    # Setting slider to R_MAX (20.0) reruns without error
    cost_slider.set_value(float(R_MAX)).run()
    assert not at.exception
    assert at.sidebar.slider[0].value == float(R_MAX)


def test_app_test_harness_switch_model_tag() -> None:
    """Run AppTest on app.py and switch model tag if multiple tags are available."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    selectboxes = at.sidebar.selectbox
    if selectboxes and len(selectboxes[0].options) > 1:
        # Switch to second model tag (e.g. fd002_regime)
        second_option = selectboxes[0].options[1]
        selectboxes[0].select(second_option).run()
        assert not at.exception
        assert selectboxes[0].value == second_option
