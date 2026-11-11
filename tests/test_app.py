"""Unit and AppTest integration tests for the AeroGuard Streamlit application.

Verifies the Streamlit app harness, theme configuration, sidebar risk controls,
tab placeholders, and reusable presentation components per ``docs/SPEC.md`` §14.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from aeroguard.config import ACTION_COLORS, R_DEFAULT, R_MAX, ROOT
from aeroguard.ui.about import FALLBACK_MEMBERS, FALLBACK_METADATA, load_team_info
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

    # All 4 tabs are implemented; placeholder info messages are gone
    info_texts = [info.value for info in at.info]
    assert not any("Coming in T039" in text for text in info_texts)
    assert not any("Coming in T041" in text for text in info_texts)

    # Radios rendered (Tab 1 Telemetry Data Source, Tab 2 Fleet Telemetry Source)
    assert len(at.radio) >= 2
    assert at.radio[0].label == "Telemetry Data Source"
    # 4 metrics from Tab 1 + 3 metrics from Tab 2 + 2 metrics from Tab 3
    assert len(at.metric) >= 7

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


def test_fleet_overview_renders_100_engines_and_counts_sum_to_100() -> None:
    """Verify Tab 2 renders 100 test engines, actions sum to 100, and download button exists."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Check dataframe rendered
    fleet_dfs = [df.value for df in at.dataframe if "Engine" in df.value.columns]
    assert len(fleet_dfs) == 1
    fleet_df = fleet_dfs[0]
    assert len(fleet_df) == 100, f"Expected 100 engines in test fleet, got {len(fleet_df)}"

    expected_cols = ["Engine", "Cycle", "Median RUL", "80 % interval", "Decision RUL", "Action"]
    assert list(fleet_df.columns) == expected_cols

    # Verify action counts sum to 100
    # Tab 1 has 4 metrics, Tab 2 has 3 metrics (indices 4, 5, 6)
    fleet_metrics = at.metric[4:7]
    assert len(fleet_metrics) == 3
    metric_labels = [m.label for m in fleet_metrics]
    assert any("PULL NOW" in lbl for lbl in metric_labels)
    assert any("PLAN SOON" in lbl for lbl in metric_labels)
    assert any("SAFE TO FLY" in lbl for lbl in metric_labels)

    # Extract numeric count values
    pull_count = int(next(m.value for m in fleet_metrics if "PULL NOW" in m.label).split()[0])
    plan_count = int(next(m.value for m in fleet_metrics if "PLAN SOON" in m.label).split()[0])
    safe_count = int(next(m.value for m in fleet_metrics if "SAFE TO FLY" in m.label).split()[0])

    assert pull_count + plan_count + safe_count == 100
    assert pull_count == (fleet_df["Action"] == "PULL NOW").sum()
    assert plan_count == (fleet_df["Action"] == "PLAN SOON").sum()
    assert safe_count == (fleet_df["Action"] == "SAFE TO FLY").sum()

    # Verify sorted ascending by Decision RUL
    assert fleet_df["Decision RUL"].is_monotonic_increasing

    # Verify download button exists
    download_btns = [btn for btn in at.download_button if "Download maintenance plan" in btn.label]
    assert len(download_btns) == 1


def test_fleet_overview_r_slider_moves_engines_between_action_groups() -> None:
    """Verify changing cost ratio R re-ranks fleet and moves engines between action groups."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Default R = 5.0 counts
    fleet_dfs_r5 = [df.value for df in at.dataframe if "Engine" in df.value.columns]
    assert len(fleet_dfs_r5) == 1
    df_r5 = fleet_dfs_r5[0].set_index("Engine")
    pull_count_r5 = int(
        next(m.value for m in at.metric[4:7] if "PULL NOW" in m.label).split()[0]
    )
    safe_count_r5 = int(
        next(m.value for m in at.metric[4:7] if "SAFE TO FLY" in m.label).split()[0]
    )
    assert pull_count_r5 == 19
    assert safe_count_r5 == 69

    # Check Engine 40 is PLAN SOON at R=5, Engine 3 is SAFE TO FLY at R=5
    assert df_r5.loc[40, "Action"] == "PLAN SOON"
    assert df_r5.loc[3, "Action"] == "SAFE TO FLY"

    # Set slider to R = 20.0 (more conservative / risk-averse)
    cost_slider = at.sidebar.slider[0]
    cost_slider.set_value(float(R_MAX)).run()
    assert not at.exception

    # R = 20.0 counts
    fleet_dfs_r20 = [df.value for df in at.dataframe if "Engine" in df.value.columns]
    assert len(fleet_dfs_r20) == 1
    df_r20 = fleet_dfs_r20[0].set_index("Engine")
    pull_count_r20 = int(
        next(m.value for m in at.metric[4:7] if "PULL NOW" in m.label).split()[0]
    )
    safe_count_r20 = int(
        next(m.value for m in at.metric[4:7] if "SAFE TO FLY" in m.label).split()[0]
    )

    # More conservative -> more engines pulled, fewer safe
    assert pull_count_r20 == 24
    assert safe_count_r20 == 61
    assert pull_count_r20 > pull_count_r5
    assert safe_count_r20 < safe_count_r5

    # Specific engines visibly shifted into more conservative action groups:
    # Engine 40 moved from PLAN SOON (21.6 cycles) to PULL NOW (13.1 cycles)
    assert df_r20.loc[40, "Action"] == "PULL NOW"
    # Engine 3 moved from SAFE TO FLY (43.1 cycles) to PLAN SOON (27.7 cycles)
    assert df_r20.loc[3, "Action"] == "PLAN SOON"


def test_fleet_overview_holdout_source_and_upload() -> None:
    """Verify switching fleet source to Holdout engines and CSV upload."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception

    # Switch Tab 2 source to Holdout run-to-failure engines
    fleet_source_radios = [r for r in at.radio if r.label == "Fleet Telemetry Source"]
    assert len(fleet_source_radios) == 1
    fleet_source_radios[0].set_value("Holdout run-to-failure engines").run()
    assert not at.exception

    # Holdout fleet in FD001 has 30 engines
    fleet_dfs_holdout = [df.value for df in at.dataframe if "Engine" in df.value.columns]
    assert len(fleet_dfs_holdout) == 1
    fleet_df = fleet_dfs_holdout[0]
    assert len(fleet_df) == 30
    pull_count = int(next(m.value for m in at.metric[4:7] if "PULL NOW" in m.label).split()[0])
    plan_count = int(next(m.value for m in at.metric[4:7] if "PLAN SOON" in m.label).split()[0])
    safe_count = int(next(m.value for m in at.metric[4:7] if "SAFE TO FLY" in m.label).split()[0])
    assert pull_count + plan_count + safe_count == 30

    # Switch to Upload CSV in Tab 2
    fleet_source_radios[0].set_value("Upload CSV").run()
    assert not at.exception
    uploaders = [u for u in at.file_uploader if "fleet" in u.label.lower()]
    assert len(uploaders) == 1

    # Upload sample 5-engine fleet
    sample_fleet_csv = ROOT / "data" / "sample" / "sample_fleet_5_engines.csv"
    assert sample_fleet_csv.is_file()
    uploaders[0].upload("sample_fleet.csv", sample_fleet_csv.read_bytes()).run()
    assert not at.exception

    fleet_dfs_upload = [df.value for df in at.dataframe if "Engine" in df.value.columns]
    assert len(fleet_dfs_upload) == 1
    fleet_upload_df = fleet_dfs_upload[0]
    assert len(fleet_upload_df) == 5


def test_performance_tab_renders_all_sections_and_evidence() -> None:
    """Verify Tab 3: Model Performance renders all 6 sections, dataframes, and charts."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception, f"App execution failed with exceptions: {at.exception}"

    # Verify all 6 section subheaders are present
    subheader_texts = [sh.value for sh in at.subheader]
    expected_subheaders = [
        "1. Benchmark Model Comparison",
        "2. Uncertainty Calibration (CQR Coverage)",
        "3. Maintenance Decision Quality",
        "4. Policy Simulation & Cost Optimization",
        "5. Cross-Condition Generalization",
        "6. Model Explainability & Sensor Consensus",
    ]
    for expected in expected_subheaders:
        assert any(expected in text for text in subheader_texts), f"Missing subheader: {expected}"

    # Verify each section includes a 'How to read this' guidance block
    markdown_texts = [m.value for m in at.markdown]
    how_to_read_blocks = [m for m in markdown_texts if "How to read this" in m]
    assert len(how_to_read_blocks) >= 6, (
        f"Expected at least 6 'How to read this' callouts, got {len(how_to_read_blocks)}"
    )

    # Verify dataframes are rendered across performance sections (at least 5 tables)
    # 1. Benchmark Comparison, 2. Calibration, 3. Decision Quality,
    # 4. Policy Simulation, 5. Cross-Condition, 6. Sensor Consensus Rankings
    assert len(at.dataframe) >= 5, f"Expected >= 5 dataframes in app, got {len(at.dataframe)}"

    # Check model comparison table has expected models
    df_values = [df.value for df in at.dataframe]
    comp_dfs = [
        df for df in df_values if "Model" in df.columns and "NASA Score (sum)" in df.columns
    ]
    assert len(comp_dfs) == 1, "Expected benchmark model comparison dataframe"
    comp_df = comp_dfs[0]
    model_col = comp_df["Model"].tolist()
    assert any("1D-CNN Quantile (M3)" in m for m in model_col)
    assert any("LightGBM Regressor (M2)" in m for m in model_col)
    assert any("Mean Baseline (M0)" in m for m in model_col)

    # Verify interactive Plotly charts in policy simulation section
    plotly_charts = at.get("plotly_chart")
    assert len(plotly_charts) >= 2, (
        f"Expected at least 2 Plotly charts in performance tab, got {len(plotly_charts)}"
    )

    # Verify figures rendered across performance sections (at least 5 figures)
    assert len(at.image) >= 5, f"Expected >= 5 images in performance tab, got {len(at.image)}"

    # Verify failure cost penalty selectbox exists and defaults properly
    cfail_selects = [
        s for s in at.selectbox if "Failure Cost Penalty" in s.label
    ]
    assert len(cfail_selects) == 1
    cfail_select = cfail_selects[0]
    assert cfail_select.value == 150.0

    # Switching failure cost penalty re-computes cost curve without error
    if len(cfail_select.options) > 1:
        new_cost = cfail_select.options[0]
        cfail_select.select(new_cost).run()
        assert not at.exception


def test_performance_tab_graceful_missing_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify performance tab renders informative warnings when metrics files are missing."""
    import aeroguard.ui.performance as perf

    # Temporarily force _load_metrics_json to return None
    monkeypatch.setattr(perf, "_load_metrics_json", lambda filename: None)

    # Calling render helper sections when files are missing must not throw unhandled exceptions
    perf._render_model_comparison(None)
    perf._render_uncertainty_calibration(None)
    perf._render_decision_quality(None)
    perf._render_policy_simulation(None)
    perf._render_cross_condition(None)
    perf._render_explainability(None)


def test_about_tab_renders_all_sections_and_evidence() -> None:
    """Verify Tab 4: How it works / About renders all sections, formulas, and diagrams."""
    app_path = ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=120).run()
    assert not at.exception, f"App execution failed with exceptions: {at.exception}"

    # Verify all 6 section subheaders are present
    subheader_texts = [sh.value for sh in at.subheader]
    expected_subheaders = [
        "1. Problem Statement & Target Persona",
        "2. End-to-End System Pipeline",
        "3. How the Model Works (Quantile 1D-CNN)",
        "4. Cost-Aware Maintenance Decision Rule",
        "5. NASA C-MAPSS Dataset & Limitations (SPEC §4)",
        "6. Project Team & Academic Credits",
    ]
    for expected in expected_subheaders:
        assert any(expected in text for text in subheader_texts), f"Missing subheader: {expected}"

    # Verify LaTeX formulas are rendered (tau*, decision thresholds,
    # monotonic offsets, pinball loss, CQR)
    assert len(at.latex) >= 5, f"Expected at least 5 latex formulas, got {len(at.latex)}"
    latex_values = [lx.value for lx in at.latex]
    assert any(r"\tau^*(R)" in val for val in latex_values), "Missing tau* formula"
    assert any(r"\text{Action}" in val for val in latex_values), "Missing action thresholds formula"
    assert any(r"q_{50} = m" in val for val in latex_values), "Missing monotonic head offset"
    assert any(r"\mathcal{L}_\tau" in val for val in latex_values), "Missing pinball loss formula"
    assert any("E_i" in val for val in latex_values), "Missing CQR calibration formula"

    # Verify pipeline diagram is rendered
    pipeline_images = [
        img
        for img in at.image
        if img.proto.imgs and "pipeline" in img.proto.imgs[0].caption.lower()
    ]
    assert len(pipeline_images) >= 1, "Expected pipeline diagram to be rendered in about tab"

    # Verify team members table rendered in dataframes
    team_dfs = [
        df.value
        for df in at.dataframe
        if "Name" in df.value.columns and "Roll number" in df.value.columns
    ]
    assert len(team_dfs) == 1, "Expected team members dataframe"
    team_df = team_dfs[0]
    names = team_df["Name"].tolist()
    assert "Jaweria Abdul Hameed" in names
    assert "Mohsin Khan" in names
    assert "Abdul Rafay Jamil" in names

    # Verify airworthiness disclaimer warning exists
    warning_texts = [w.value for w in at.warning]
    assert any("Airworthiness Disclaimer" in text for text in warning_texts)

    # Verify footer caption exists
    caption_texts = [c.value for c in at.caption]
    assert any("AeroGuard v1.0.0" in text for text in caption_texts)
    assert any("FAST-NUCES" in text for text in caption_texts)


def test_about_tab_load_team_info_fallback(tmp_path: pytest.TempPathFactory) -> None:
    """Verify load_team_info returns graceful fallback data when file is missing or corrupted."""
    # 1. Non-existent path returns fallback
    non_existent = Path("non/existent/path/TEAM.md")
    meta, df = load_team_info(non_existent)
    assert meta["Project"] == FALLBACK_METADATA["Project"]
    assert len(df) == len(FALLBACK_MEMBERS)
    assert df.loc[0, "Name"] == "Jaweria Abdul Hameed"

    # 2. Corrupted file with no member table returns fallback
    corrupt_file = Path(str(tmp_path)) / "corrupt_team.md"
    corrupt_file.write_text("# Not a valid table\nJust plain text", encoding="utf-8")
    meta_corrupt, df_corrupt = load_team_info(corrupt_file)
    assert meta_corrupt["Group ID"] == "10"
    assert len(df_corrupt) == len(FALLBACK_MEMBERS)


