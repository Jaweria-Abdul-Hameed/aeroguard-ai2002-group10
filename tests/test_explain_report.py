"""Unit and behavioral tests for aeroguard.explain_report (T033)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aeroguard.config import FEATURES_14, FIGURES_DIR, METRICS_DIR, SEED
from aeroguard.explain_report import (
    generate_explain_report,
    parse_args,
    plot_cnn_permutation_importance,
    plot_importance_comparison,
    plot_shap_sensor_importance,
    plot_shap_summary,
    update_results_notes_explainability,
)


def test_parse_args_defaults() -> None:
    """Verify parse_args defaults match configuration constants."""
    args = parse_args([])
    assert args.subset == "FD001"
    assert args.max_val_samples == 2000
    assert args.cnn_repeats == 3
    assert args.seed == SEED
    assert args.model_dir is None
    assert args.output_dir is None


def test_parse_args_custom() -> None:
    """Verify parse_args accepts custom command-line overrides."""
    custom = [
        "--subset",
        "FD001",
        "--max-val-samples",
        "500",
        "--cnn-repeats",
        "2",
        "--seed",
        "123",
        "--model-dir",
        "models/test",
        "--output-dir",
        "reports/test_fig",
    ]
    args = parse_args(custom)
    assert args.max_val_samples == 500
    assert args.cnn_repeats == 2
    assert args.seed == 123
    assert args.model_dir == Path("models/test")
    assert args.output_dir == Path("reports/test_fig")


def test_explain_fd001_metrics_schema() -> None:
    """Verify explain_fd001.json schema and numerical constraints."""
    json_path = METRICS_DIR / "explain_fd001.json"
    assert json_path.is_file(), f"Expected metrics file {json_path} to exist."

    with open(json_path, encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    # Required top-level keys matching T033 step 2
    for key in (
        "lgbm_sensor_importance",
        "cnn_sensor_importance",
        "spearman_rho",
        "spearman_p",
        "top5_lgbm",
        "top5_cnn",
    ):
        assert key in data, f"Missing required key {key!r} in explain_fd001.json"

    # Spearman rank correlation bounds
    assert -1.0 <= data["spearman_rho"] <= 1.0
    assert 0.0 <= data["spearp_p"] if "spearp_p" in data else 0.0 <= data["spearman_p"] <= 1.0

    # Top 5 sensors
    assert len(data["top5_lgbm"]) == 5
    assert len(data["top5_cnn"]) == 5
    assert set(data["top5_lgbm"]).issubset(set(FEATURES_14))
    assert set(data["top5_cnn"]).issubset(set(FEATURES_14))

    # All 14 sensors present in importance mappings
    lgbm_imp = data["lgbm_sensor_importance"]
    cnn_imp = data["cnn_sensor_importance"]
    assert len(lgbm_imp) == 14
    assert len(cnn_imp) == 14
    for feat in FEATURES_14:
        assert feat in lgbm_imp
        assert feat in cnn_imp
        assert np.isfinite(lgbm_imp[feat])
        assert np.isfinite(cnn_imp[feat])


def test_explain_figures_exist_and_valid() -> None:
    """Verify all 4 required figures exist, are non-empty, and have 150 DPI."""
    figures = [
        FIGURES_DIR / "shap_summary_fd001.png",
        FIGURES_DIR / "shap_sensor_importance_fd001.png",
        FIGURES_DIR / "cnn_permutation_importance_fd001.png",
        FIGURES_DIR / "importance_comparison_fd001.png",
    ]
    for fig_path in figures:
        assert fig_path.is_file(), f"Expected figure {fig_path} to exist."
        assert fig_path.stat().st_size > 5000, f"Figure {fig_path} is suspiciously small."

        with Image.open(fig_path) as im:
            assert im.format == "PNG"
            w, h = im.size
            assert w >= 800
            assert h >= 600
            dpi = im.info.get("dpi")
            if dpi:
                assert round(dpi[0]) == 150


def test_update_results_notes_explainability(tmp_path: Path) -> None:
    """Verify update_results_notes_explainability appends and replaces cleanly."""
    notes_file = tmp_path / "RESULTS_NOTES.md"
    notes_file.write_text(
        "# AeroGuard Results\n\n"
        "## Core Findings\n\n- Baseline bullet\n\n"
        "## Cross-Condition Transfer\n\n- Cross bullet\n",
        encoding="utf-8",
    )

    dummy_data = {
        "top5_lgbm": ["sensor_4", "sensor_11", "sensor_3", "sensor_17", "sensor_9"],
        "top5_cnn": ["sensor_4", "sensor_14", "sensor_17", "sensor_21", "sensor_13"],
        "lgbm_sensor_importance": {"sensor_4": 7.47, "sensor_11": 7.08, "sensor_3": 5.48},
        "cnn_sensor_importance": {
            "sensor_4": 6.95,
            "sensor_14": 4.39,
            "sensor_17": 4.28,
            "sensor_21": 3.91,
            "sensor_13": 3.90,
        },
        "spearman_rho": 0.0901,
        "spearman_p": 0.7593,
    }

    # First update: append
    out_path = update_results_notes_explainability(dummy_data, notes_path=notes_file)
    assert out_path.exists()
    content = notes_file.read_text(encoding="utf-8")
    assert "## Explainability" in content
    assert "Consensus Top Degradation Indicator (T50)" in content
    assert "## Core Findings" in content
    assert "## Cross-Condition Transfer" in content

    # Second update: replace existing Explainability section without duplicating
    dummy_data["spearman_rho"] = 0.1234
    update_results_notes_explainability(dummy_data, notes_path=notes_file)
    updated_content = notes_file.read_text(encoding="utf-8")
    assert updated_content.count("## Explainability") == 1
    assert "0.1234" in updated_content


def test_plot_helpers_standalone(tmp_path: Path) -> None:
    """Verify plotting helper functions succeed on synthetic inputs."""
    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()

    # Synthetic tabular features and SHAP values
    cols = [f"{s}_{stat}" for s in FEATURES_14 for stat in ("mean", "std", "slope", "last")]
    rng = np.random.default_rng(42)
    x_df = pd.DataFrame(rng.normal(size=(20, len(cols))), columns=cols)
    shap_vals = rng.normal(size=(20, len(cols)))

    p_summary = plot_shap_summary(shap_vals, x_df, fig_dir / "test_shap.png", max_display=10)
    assert p_summary.is_file()

    # Synthetic sensor series
    s_lgbm = pd.Series({s: abs(float(rng.normal())) for s in FEATURES_14})
    s_cnn = pd.Series({s: abs(float(rng.normal())) for s in FEATURES_14})

    p_lgbm = plot_shap_sensor_importance(s_lgbm, fig_dir / "test_lgbm_bar.png")
    assert p_lgbm.is_file()

    p_cnn = plot_cnn_permutation_importance(s_cnn, fig_dir / "test_cnn_bar.png", repeats=2)
    assert p_cnn.is_file()

    p_comp = plot_importance_comparison(
        s_lgbm, s_cnn, spearman_rho=0.5, spearman_p=0.05, path=fig_dir / "test_comp.png"
    )
    assert p_comp.is_file()


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_generate_explain_report_custom_dirs(tmp_path: Path) -> None:
    """Verify generate_explain_report runs end-to-end with fast sample settings."""
    fig_dir = tmp_path / "figures"
    met_dir = tmp_path / "metrics"
    tbl_dir = tmp_path / "tables"

    res = generate_explain_report(
        subset="FD001",
        output_dir=fig_dir,
        metrics_dir=met_dir,
        tables_dir=tbl_dir,
        max_val_samples=50,
        cnn_repeats=1,
        seed=SEED,
    )

    assert Path(res["metrics_path"]).is_file()
    assert Path(res["fig_shap_summary"]).is_file()
    assert Path(res["fig_shap_sensor"]).is_file()
    assert Path(res["fig_cnn_perm"]).is_file()
    assert Path(res["fig_comparison"]).is_file()
    assert Path(res["notes_path"]).is_file()
    assert res["elapsed_seconds"] < 30.0
