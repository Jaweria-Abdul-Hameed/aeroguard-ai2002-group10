"""Unit and behavioral tests for aeroguard.summarize module."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from aeroguard import summarize
from aeroguard.config import METRICS_DIR, POLICY_R_GRID


def test_resolve_summary_path_success_and_errors() -> None:
    sample = {
        "cnn_quantile": {
            "test_last": {
                "rmse": 17.3194,
                "coverage": 0.82,
            }
        },
        "policy": {
            "by_r": {
                "1": {"failures": 0},
            }
        },
    }

    # Leading summary. or bare path
    assert summarize.resolve_summary_path(sample, "summary.cnn_quantile.test_last.rmse") == 17.3194
    assert summarize.resolve_summary_path(sample, "cnn_quantile.test_last.coverage") == 0.82
    assert summarize.resolve_summary_path(sample, "summary.policy.by_r.1.failures") == 0
    assert summarize.resolve_summary_path(sample, "summary") == sample

    # Errors
    with pytest.raises(KeyError, match="Path segment 'nonexistent'"):
        summarize.resolve_summary_path(sample, "summary.cnn_quantile.nonexistent")

    with pytest.raises(TypeError, match="Cannot index non-mapping"):
        summarize.resolve_summary_path(sample, "summary.cnn_quantile.test_last.rmse.subfield")


def test_build_summary_contains_spec_models_and_blocks() -> None:
    summary = summarize.build_summary()

    # SPEC §12 model ids
    expected_models = {
        "mean_baseline",
        "ridge",
        "lgbm",
        "lgbm_quantile",
        "cnn_quantile",
        "cnn_mse",
    }
    assert expected_models.issubset(summary.keys())

    # Core splits exist for primary models
    for m in ("mean_baseline", "ridge", "lgbm", "cnn_quantile", "cnn_mse"):
        assert "test_last" in summary[m]
        assert "val" in summary[m]
        assert "test_all" in summary[m]
        assert "rmse" in summary[m]["test_last"]
        assert "mae" in summary[m]["test_last"]

    # Conformal calibration additions
    assert "coverage_calibrated" in summary["cnn_quantile"]["test_last"]
    assert "mean_width_calibrated" in summary["cnn_quantile"]["test_last"]
    assert summary["cnn_quantile"]["test_last"]["coverage_calibrated"] == 0.8600

    assert "coverage_calibrated" in summary["lgbm_quantile"]["test_last"]
    assert "mean_width_calibrated" in summary["lgbm_quantile"]["test_last"]
    assert summary["lgbm_quantile"]["test_last"]["coverage_calibrated"] == 0.8600

    # Top-level blocks
    assert "cnn_seeds" in summary
    assert "decision" in summary
    assert "policy" in summary

    # cnn_seeds validation
    seeds_block = summary["cnn_seeds"]
    assert seeds_block["selected_seed"] in (42, 7, 2026)
    assert "aggregate" in seeds_block
    assert "rmse" in seeds_block["aggregate"]
    assert "mean" in seeds_block["aggregate"]["rmse"]

    # decision validation
    dec_block = summary["decision"]
    assert "test_last" in dec_block
    assert "holdout" in dec_block
    for r in ("1", "5", "20"):
        assert r in dec_block["test_last"]
        assert "pull_now_recall" in dec_block["test_last"][r]
        assert "critical_miss_rate" in dec_block["test_last"][r]
        assert "late_rate" in dec_block["test_last"][r]
    assert "lgbm" in dec_block["test_last"]

    # policy validation
    pol_block = summary["policy"]
    assert "by_r" in pol_block
    assert "comparators" in pol_block
    assert "oracle" in pol_block["comparators"]
    assert "lgbm_point" in pol_block["comparators"]
    for r_val in POLICY_R_GRID:
        r_str = str(r_val)
        assert r_str in pol_block["by_r"]
        assert pol_block["by_r"][r_str]["failures"] == 0
        assert pol_block[r_str]["failures"] == 0


def test_generate_tables_in_custom_dir(tmp_path: Path) -> None:
    summary = summarize.build_summary()
    custom_tables_dir = tmp_path / "tables"

    tables = summarize.generate_tables(summary, tables_dir=custom_tables_dir)

    expected_tables = {
        "model_comparison_fd001",
        "interval_comparison_fd001",
        "cnn_seeds_fd001",
        "decision_fd001",
        "policy_fd001",
    }
    assert set(tables.keys()) == expected_tables

    for name, p in tables.items():
        assert p.exists()
        assert p.parent == custom_tables_dir
        content = p.read_text(encoding="utf-8")
        lines = content.strip().splitlines()
        assert len(lines) >= 4, f"Table {name} has fewer than 4 lines"
        assert lines[0].startswith("|") and lines[0].endswith("|")
        assert lines[1].startswith("|") and "---" in lines[1]


def test_results_notes_bullet_count_and_traceability(tmp_path: Path) -> None:
    summary = summarize.build_summary()
    custom_tables_dir = tmp_path / "tables"

    notes_path = summarize.generate_results_notes(summary, tables_dir=custom_tables_dir)
    assert notes_path.exists()

    text = notes_path.read_text(encoding="utf-8")
    lines = text.strip().splitlines()

    # Find bullets under Core Findings
    bullets = [line for line in lines if line.strip().startswith("- ")]
    assert 8 <= len(bullets) <= 15, f"Expected 8-15 bullets, got {len(bullets)}"

    # Find all bracketed citations [summary.<path>]
    citations = re.findall(r"\[(summary\.[^\]]+)\]", text)
    assert len(citations) >= 20, f"Expected at least 20 citations, found {len(citations)}"

    # Verify every citation can be resolved against summary
    for cite in citations:
        val = summarize.resolve_summary_path(summary, cite)
        assert val is not None, f"Citation {cite} resolved to None"
        assert isinstance(val, (int, float, str)), f"Citation {cite} resolved to {type(val)}"


def test_run_summarize_and_cli(tmp_path: Path) -> None:
    custom_metrics_dir = tmp_path / "metrics"
    custom_tables_dir = tmp_path / "tables"
    custom_metrics_dir.mkdir(parents=True)
    custom_tables_dir.mkdir(parents=True)

    # Copy metric files to tmp_metrics_dir
    for fname in (
        "baselines_fd001.json",
        "lgbm_fd001.json",
        "cnn_fd001.json",
        "cnn_mse_fd001.json",
        "calibration_fd001.json",
        "cnn_seeds_fd001.json",
        "decision_fd001.json",
        "policy_fd001.json",
    ):
        src = METRICS_DIR / fname
        dst = custom_metrics_dir / fname
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    summary_json, tables_dict, notes_file = summarize.run_summarize(
        metrics_dir=custom_metrics_dir,
        tables_dir=custom_tables_dir,
    )

    assert summary_json.exists()
    assert len(tables_dict) == 5
    assert notes_file.exists()

    # Parse saved summary
    loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert "created" in loaded_summary
    assert "cnn_quantile" in loaded_summary

    # Test CLI execution
    ret = summarize.main(
        [
            "--metrics-dir",
            str(custom_metrics_dir),
            "--tables-dir",
            str(custom_tables_dir),
        ]
    )
    assert ret == 0


def test_preserved_sections_in_results_notes(tmp_path: Path) -> None:
    custom_tables_dir = tmp_path / "tables"
    custom_tables_dir.mkdir(parents=True)
    notes_file = custom_tables_dir / "RESULTS_NOTES.md"

    # Pre-populate with future section
    notes_file.write_text(
        "# AeroGuard Results\n\n"
        "## Core Findings\n\n- Old bullet\n\n"
        "## Cross-condition\n\n- Cross condition bullet 1 [val=10]\n",
        encoding="utf-8",
    )

    summary = summarize.build_summary()
    summarize.generate_results_notes(summary, tables_dir=custom_tables_dir)

    updated_text = notes_file.read_text(encoding="utf-8")
    assert "## Cross-condition" in updated_text
    assert "Cross condition bullet 1" in updated_text
