"""Unit tests for AeroGuard report builder (report/build_report.py).

Tests placeholder resolution across JSON metrics, team metadata, and markdown tables;
format specifiers (|int, |pct, |f3, default); missing key error handling; image
validation; heading numbering checks; and full toy pipeline compilation to DOCX.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from report.build_report import (
    MissingImagesError,
    UnresolvedPlaceholdersError,
    are_headings_numbered,
    build_report,
    count_words_and_images,
    extract_image_references,
    format_metric_value,
    load_tables,
    load_team_data,
    resolve_markdown_placeholders,
    resolve_placeholder_value,
    validate_images_exist,
)


def test_format_metric_value_defaults_and_modifiers() -> None:
    """Verify default float/int/str formatting and explicit format specifiers."""
    # Default formatting
    assert format_metric_value(14.5678, None) == "14.57"
    assert format_metric_value(10.0, None) == "10.00"
    assert format_metric_value(42, None) == "42"
    assert format_metric_value("active", None) == "active"

    # |int modifier
    assert format_metric_value(42.6, "int") == "43"
    assert format_metric_value(42.4, "int") == "42"
    assert format_metric_value(-3.8, "int") == "-4"
    assert format_metric_value("100", "int") == "100"

    # |pct modifier
    assert format_metric_value(0.8523, "pct") == "85.2%"
    assert format_metric_value(1.0, "pct") == "100.0%"
    assert format_metric_value(0.0004, "pct") == "0.0%"

    # |f3 modifier
    assert format_metric_value(0.12345, "f3") == "0.123"
    assert format_metric_value(-0.7672, "f3") == "-0.767"
    assert format_metric_value(5, "f3") == "5.000"

    # Unsupported format modifier raises ValueError
    with pytest.raises(ValueError, match="Unsupported format specifier 'hex'"):
        format_metric_value(42, "hex")


def test_resolve_placeholder_value_metrics() -> None:
    """Verify resolution of nested JSON metrics with string, int, and list traversals."""
    toy_metrics: dict[str, Any] = {
        "summary": {
            "model": {
                "rmse": 14.5678,
                "n_samples": 100,
                "coverage": 0.8123,
            },
            "policy": {
                "by_r": {
                    "5": {"cost": 42.1},
                },
            },
            "tags": ["prod", "v1", "test"],
        }
    }
    empty_team: dict[str, str] = {}
    empty_tables: dict[str, str] = {}

    # Standard nested float with default 2 decimals
    assert (
        resolve_placeholder_value("summary.model.rmse", toy_metrics, empty_team, empty_tables)
        == "14.57"
    )

    # 3 decimal places
    assert (
        resolve_placeholder_value("summary.model.rmse|f3", toy_metrics, empty_team, empty_tables)
        == "14.568"
    )

    # Integer
    assert (
        resolve_placeholder_value(
            "summary.model.n_samples|int", toy_metrics, empty_team, empty_tables
        )
        == "100"
    )

    # Percentage
    assert (
        resolve_placeholder_value(
            "summary.model.coverage|pct", toy_metrics, empty_team, empty_tables
        )
        == "81.2%"
    )

    # Digit traversal in dict
    assert (
        resolve_placeholder_value(
            "summary.policy.by_r.5.cost", toy_metrics, empty_team, empty_tables
        )
        == "42.10"
    )

    # List index traversal
    assert (
        resolve_placeholder_value("summary.tags.1", toy_metrics, empty_team, empty_tables) == "v1"
    )

    # Missing stem raises KeyError
    with pytest.raises(KeyError, match="Metric source 'unknown' not found"):
        resolve_placeholder_value("unknown.key", toy_metrics, empty_team, empty_tables)

    # Missing subkey raises KeyError
    with pytest.raises(KeyError, match="Key 'missing' not found"):
        resolve_placeholder_value("summary.model.missing", toy_metrics, empty_team, empty_tables)


def test_resolve_placeholder_value_team_and_tables() -> None:
    """Verify resolution of team metadata and pre-rendered markdown tables."""
    toy_metrics: dict[str, Any] = {}
    toy_team = {"Project": "AeroGuard", "Course": "AI2002"}
    toy_tables = {"perf": "| Metric | Value |\n|---|---|\n| RMSE | 14.5 |"}

    # Team fields
    assert (
        resolve_placeholder_value("team:Project", toy_metrics, toy_team, toy_tables) == "AeroGuard"
    )
    assert resolve_placeholder_value("team:Course", toy_metrics, toy_team, toy_tables) == "AI2002"

    with pytest.raises(KeyError, match="Missing team metadata key: 'Unknown'"):
        resolve_placeholder_value("team:Unknown", toy_metrics, toy_team, toy_tables)

    # Table fields
    assert (
        resolve_placeholder_value("table:perf", toy_metrics, toy_team, toy_tables)
        == "| Metric | Value |\n|---|---|\n| RMSE | 14.5 |"
    )

    with pytest.raises(KeyError, match="Missing table artifact: 'missing_table'"):
        resolve_placeholder_value("table:missing_table", toy_metrics, toy_team, toy_tables)


def test_resolve_markdown_placeholders_toy_template() -> None:
    """Verify multiple placeholder substitutions in a markdown template string."""
    template = (
        "# {{team:Project}}\n"
        "Course: {{team:Course}}\n\n"
        "The model achieves {{summary.perf.rmse}} RMSE ({{summary.perf.rmse|f3}} f3) "
        "and {{summary.perf.coverage|pct}} coverage on {{summary.perf.engines|int}} engines.\n\n"
        "{{table:model_comp}}\n"
    )
    metrics = {
        "summary": {
            "perf": {
                "rmse": 15.4219,
                "coverage": 0.835,
                "engines": 100,
            }
        }
    }
    team = {"Project": "AeroGuard Project", "Course": "AI2002"}
    tables = {"model_comp": "| Model | RMSE |\n|---|---|\n| CNN | 15.42 |"}

    resolved, unresolved = resolve_markdown_placeholders(template, metrics, team, tables)

    assert unresolved == []
    assert "# AeroGuard Project" in resolved
    assert "Course: AI2002" in resolved
    assert "achieves 15.42 RMSE (15.422 f3) and 83.5% coverage on 100 engines." in resolved
    assert "| Model | RMSE |" in resolved
    assert "{{" not in resolved
    assert "}}" not in resolved


def test_resolve_markdown_placeholders_missing_keys_collected() -> None:
    """Verify that unresolved and missing keys are collected and returned in the unresolved list."""
    template = (
        "Valid: {{team:Project}}, "
        "Missing file: {{missing_file.key}}, "
        "Missing subkey: {{metrics.nonexistent.val|int}}, "
        "Missing team: {{team:NoSuchField}}"
    )
    metrics = {"metrics": {"existent": 42}}
    team = {"Project": "AeroGuard"}
    tables: dict[str, str] = {}

    resolved, unresolved = resolve_markdown_placeholders(template, metrics, team, tables)

    assert "Valid: AeroGuard" in resolved
    assert len(unresolved) == 3
    assert "missing_file.key" in unresolved
    assert "metrics.nonexistent.val|int" in unresolved
    assert "team:NoSuchField" in unresolved


def test_image_extraction_and_validation(tmp_path: Path) -> None:
    """Verify markdown image extraction and missing image detection."""
    # Create two dummy image files
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "sub" / "img2.jpg"
    img2.parent.mkdir(parents=True, exist_ok=True)
    img1.write_bytes(b"dummy_png_bytes")
    img2.write_bytes(b"dummy_jpg_bytes")

    markdown = (
        "# Figures\n\n"
        "![Figure 1](img1.png)\n"
        "![Figure 2](sub/img2.jpg 'Title')\n"
        "![Missing Figure](nonexistent.png)\n"
    )

    extracted = extract_image_references(markdown)
    assert extracted == ["img1.png", "sub/img2.jpg", "nonexistent.png"]

    missing = validate_images_exist(extracted, base_dir=tmp_path)
    assert missing == ["nonexistent.png"]


def test_are_headings_numbered() -> None:
    """Verify detection of numerical section prefixes in markdown headings."""
    numbered_sample = "# Title\n\n# 1. Introduction\n\n## 1.1 Context\n\nProse content.\n"
    assert are_headings_numbered(numbered_sample) is True

    unnumbered_sample = "# Title\n\n# Introduction\n\n## Context\n\nProse content.\n"
    assert are_headings_numbered(unnumbered_sample) is False


def test_count_words_and_images() -> None:
    """Verify accurate word, whitespace token, and image counting."""
    sample = (
        "# AeroGuard System\n\n"
        "Predicting Remaining Useful Life (RUL) with calibrated intervals.\n\n"
        "![Diagram](fig1.png)\n"
        "![Architecture](fig2.png)\n"
    )
    counts = count_words_and_images(sample)
    assert counts["images"] == 2
    assert counts["words_alnum"] > 0
    assert counts["tokens_split"] > 0


def test_load_team_data(tmp_path: Path) -> None:
    """Verify parsing of team fields and members table from TEAM.md."""
    team_file = tmp_path / "TEAM.md"
    team_file.write_text(
        "# Team\n\n"
        "| Field | Value |\n"
        "|---|---|\n"
        "| Project | AeroGuard |\n"
        "| Course | AI2002 |\n\n"
        "## Members\n\n"
        "| # | Name | Roll number |\n"
        "|---|---|---|\n"
        "| 1 | Alice | 24i-0001 |\n\n"
        "## Notes\n"
        "Extra info.\n",
        encoding="utf-8",
    )
    data = load_team_data(team_file)
    assert data["Project"] == "AeroGuard"
    assert data["Course"] == "AI2002"
    assert "Alice" in data["Members"]
    assert "24i-0001" in data["Members"]


def test_load_tables(tmp_path: Path) -> None:
    """Verify loading of markdown tables from directory."""
    tbl_file = tmp_path / "sample_tbl.md"
    tbl_file.write_text("| A | B |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
    (tmp_path / ".gitkeep").touch()

    tables = load_tables(tmp_path)
    assert "sample_tbl" in tables
    assert "| A | B |" in tables["sample_tbl"]
    assert ".gitkeep" not in tables


def test_build_report_toy_pipeline(tmp_path: Path) -> None:
    """Verify end-to-end report build execution with a toy template and toy assets."""
    # Set up toy directory structure
    metrics_dir = tmp_path / "reports" / "metrics"
    tables_dir = tmp_path / "reports" / "tables"
    figures_dir = tmp_path / "reports" / "figures"
    docs_dir = tmp_path / "docs"
    report_dir = tmp_path / "report"

    for d in (metrics_dir, tables_dir, figures_dir, docs_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Metric JSON
    summary_data = {
        "model": {"rmse": 14.52, "samples": 100, "rate": 0.852},
    }
    (metrics_dir / "summary.json").write_text(json.dumps(summary_data), encoding="utf-8")

    # 2. Team MD
    (docs_dir / "TEAM.md").write_text(
        "| Field | Value |\n|---|---|\n| Project | AeroGuard Test |\n",
        encoding="utf-8",
    )

    # 3. Table MD
    (tables_dir / "perf_table.md").write_text(
        "| Metric | Val |\n|---|---|\n| RMSE | 14.52 |\n",
        encoding="utf-8",
    )

    # 4. Dummy figure
    fig_path = figures_dir / "test_fig.png"
    fig_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    # 5. Template MD
    template_path = report_dir / "template.md"
    template_path.write_text(
        "# 1. {{team:Project}}\n\n"
        "RMSE is {{summary.model.rmse}} across {{summary.model.samples|int}} samples.\n\n"
        "![Test Figure](reports/figures/test_fig.png)\n\n"
        "{{table:perf_table}}\n",
        encoding="utf-8",
    )

    build_dir = report_dir / "build"
    output_docx = report_dir / "Test_Report.docx"
    output_pdf = report_dir / "Test_Report.pdf"

    # Run build_report
    built_md, docx_out, pdf_out = build_report(
        template_path=template_path,
        build_dir=build_dir,
        output_docx=output_docx,
        output_pdf=output_pdf,
        try_pdf=False,
        resource_path=tmp_path,
    )

    assert built_md.is_file()
    assert docx_out.is_file()
    assert docx_out.stat().st_size > 0

    # Inspect generated docx as a zip package
    with zipfile.ZipFile(docx_out, "r") as zf:
        namelist = zf.namelist()
        assert "word/document.xml" in namelist
        # Verify media file is included
        media_files = [f for f in namelist if f.startswith("word/media/")]
        assert len(media_files) == 1


def test_build_report_fails_on_missing_placeholders(tmp_path: Path) -> None:
    """Verify build_report raises UnresolvedPlaceholdersError when placeholders are missing."""
    template_path = tmp_path / "bad_template.md"
    template_path.write_text("# {{missing_source.missing_key}}\n", encoding="utf-8")

    with pytest.raises(UnresolvedPlaceholdersError, match="missing_source.missing_key"):
        build_report(
            template_path=template_path,
            build_dir=tmp_path / "build",
            output_docx=tmp_path / "out.docx",
            try_pdf=False,
            resource_path=tmp_path,
        )


def test_build_report_fails_on_missing_images(tmp_path: Path) -> None:
    """Verify build_report raises MissingImagesError when a referenced image does not exist."""
    template_path = tmp_path / "bad_img_template.md"
    template_path.write_text("![Missing](nonexistent_asset.png)\n", encoding="utf-8")

    with pytest.raises(MissingImagesError, match="nonexistent_asset.png"):
        build_report(
            template_path=template_path,
            build_dir=tmp_path / "build",
            output_docx=tmp_path / "out.docx",
            try_pdf=False,
            resource_path=tmp_path,
        )
