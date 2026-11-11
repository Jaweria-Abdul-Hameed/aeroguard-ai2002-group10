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

    # Tab 1 is implemented; placeholder info messages for remaining tabs are present
    info_texts = [info.value for info in at.info]
    assert any("Coming in T038" in text for text in info_texts)
    assert any("Coming in T039" in text for text in info_texts)
    assert any("Coming in T041" in text for text in info_texts)

    # Tab 1 elements rendered: source radio and metric cards
    assert len(at.radio) >= 1
    assert at.radio[0].label == "Telemetry Data Source"
    assert len(at.metric) == 4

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


def test_inspector_holdout_engine_last_cycle_pull_now() -> None:
    """Verify selecting holdout engine and moving slider to last cycle displays PULL NOW badge."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Select Holdout run-to-failure engines source
    source_radio = at.radio[0]
    source_radio.set_value("Holdout run-to-failure engines").run()
    assert not at.exception

    # Select engine 7
    engine_select = [s for s in at.selectbox if s.label == "Select Engine ID"][0]
    assert 7 in engine_select.options or "7" in [str(o) for o in engine_select.options]
    engine_select.select(7).run()
    assert not at.exception

    # Find cycle slider and move to its maximum (last cycle, cycle 259)
    cycle_sliders = [s for s in at.slider if "Inspection Cycle" in s.label]
    assert len(cycle_sliders) == 1
    cycle_slider = cycle_sliders[0]
    last_cycle = int(cycle_slider.max)
    cycle_slider.set_value(last_cycle).run()
    assert not at.exception

    # Assert badge contains PULL NOW and corresponding color at R = 5
    pull_badges = [m.value for m in at.markdown if "PULL NOW" in m.value]
    assert len(pull_badges) >= 1, "Expected PULL NOW badge at last cycle of holdout engine 7"
    assert ACTION_COLORS["PULL NOW"] in pull_badges[0]


def test_inspector_produces_all_three_actions() -> None:
    """Verify that selecting holdout engine 7 at different cycles produces all 3 actions."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Select Holdout source and engine 7
    at.radio[0].set_value("Holdout run-to-failure engines").run()
    engine_select = [s for s in at.selectbox if s.label == "Select Engine ID"][0]
    engine_select.select(7).run()

    cycle_slider = [s for s in at.slider if "Inspection Cycle" in s.label][0]

    # Cycle 1: early healthy life -> SAFE TO FLY
    cycle_slider.set_value(1).run()
    assert not at.exception
    safe_badges = [m.value for m in at.markdown if "SAFE TO FLY" in m.value]
    assert len(safe_badges) >= 1, "Expected SAFE TO FLY badge at cycle 1"

    # Cycle 178: intermediate degradation -> PLAN SOON
    cycle_slider.set_value(178).run()
    assert not at.exception
    plan_badges = [m.value for m in at.markdown if "PLAN SOON" in m.value]
    assert len(plan_badges) >= 1, "Expected PLAN SOON badge at cycle 178"

    # Cycle 259: terminal degradation -> PULL NOW
    cycle_slider.set_value(259).run()
    assert not at.exception
    pull_badges = [m.value for m in at.markdown if "PULL NOW" in m.value]
    assert len(pull_badges) >= 1, "Expected PULL NOW badge at cycle 259"


def test_inspector_upload_csv_validation() -> None:
    """Verify upload option: validates schema, displays errors for corrupt CSV, processes valid."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Switch source to Upload CSV
    at.radio[0].set_value("Upload CSV").run()
    assert not at.exception
    assert len(at.file_uploader) == 1

    # Upload malformed CSV -> error message displayed, no crash
    malformed_csv = ROOT / "data" / "sample" / "sample_malformed.csv"
    assert malformed_csv.is_file()
    at.file_uploader[0].upload("malformed.csv", malformed_csv.read_bytes()).run()
    assert not at.exception
    assert len(at.error) >= 1
    assert any("sensor_11" in err.value for err in at.error)

    # Upload valid near failure CSV -> clears errors, produces PULL NOW badge
    near_fail_csv = ROOT / "data" / "sample" / "sample_near_failure_engine.csv"
    assert near_fail_csv.is_file()
    at.file_uploader[0].upload("near_failure.csv", near_fail_csv.read_bytes()).run()
    assert not at.exception
    pull_badges = [m.value for m in at.markdown if "PULL NOW" in m.value]
    assert len(pull_badges) >= 1
