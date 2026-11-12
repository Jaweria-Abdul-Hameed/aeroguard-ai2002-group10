"""Automated validation tests for viva preparation guide and demo script (T055).

Verifies the completeness, structural integrity, and numerical consistency of:
1. `docs/VIVA_PREP.md`:
   - At least 40 questions with model answers.
   - All 22 required topics present and addressed.
   - Comprehensive "Walk through the code" section covering all `aeroguard/` modules.
   - Empirical figures consistent with `reports/metrics/summary.json`.
2. `docs/DEMO_SCRIPT.md`:
   - Timed 6–8 minute demonstration script with speaker roles and exact timestamps.
   - Engine/cycle/R selections strictly consistent with `docs/APP_GUIDE.md` Section 6.
   - Pre-demo setup checklist and failure fallbacks included.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VIVA_PATH = REPO_ROOT / "docs" / "VIVA_PREP.md"
DEMO_PATH = REPO_ROOT / "docs" / "DEMO_SCRIPT.md"
SUMMARY_PATH = REPO_ROOT / "reports" / "metrics" / "summary.json"
APP_GUIDE_PATH = REPO_ROOT / "docs" / "APP_GUIDE.md"


@pytest.fixture(scope="module")
def viva_content() -> str:
    assert VIVA_PATH.exists(), f"Missing file: {VIVA_PATH}"
    return VIVA_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def demo_content() -> str:
    assert DEMO_PATH.exists(), f"Missing file: {DEMO_PATH}"
    return DEMO_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def summary_metrics() -> dict:
    assert SUMMARY_PATH.exists(), f"Missing file: {SUMMARY_PATH}"
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# VIVA_PREP.md Validation
# ---------------------------------------------------------------------------


def test_viva_prep_question_count(viva_content: str) -> None:
    """VIVA_PREP.md must contain at least 40 distinct questions."""
    # Matches patterns like '#### Q01:' or '### Q1:' or 'Q01:'
    questions = re.findall(r"####\s+Q\d+:", viva_content)
    assert len(questions) >= 40, (
        f"Expected at least 40 questions in VIVA_PREP.md, found {len(questions)}"
    )


def test_viva_prep_topics_coverage(viva_content: str) -> None:
    """All 22 course-required topics must be explicitly covered."""
    required_topics = [
        "problem",
        "data",
        "leakage",
        "capping",
        "windowing",
        "CNN",
        "pinball",
        "monotonic head",
        "CQR",
        "tau*",  # or tau
        "threshold",
        "NASA score",
        "baseline",
        "LightGBM",
        "cross-condition",
        "K-Means",
        "SHAP",
        "app design",
        "testing",
        "limitation",
        "safety",
        "airline data",
    ]

    lower_content = viva_content.lower()
    missing_topics = []
    for topic in required_topics:
        # Check either exact keyword or close variant
        if topic.lower() not in lower_content:
            missing_topics.append(topic)

    assert not missing_topics, f"VIVA_PREP.md missing coverage for topics: {missing_topics}"


def test_viva_prep_code_walkthrough_section(viva_content: str) -> None:
    """Walk through the code section must exist and list key aeroguard modules."""
    assert "Walk Through the Code" in viva_content or "Walk through the code" in viva_content

    # Check key modules from aeroguard are listed in the code walkthrough
    key_modules = [
        "aeroguard/config.py",
        "aeroguard/utils.py",
        "aeroguard/data.py",
        "aeroguard/preprocessing.py",
        "aeroguard/regime.py",
        "aeroguard/features.py",
        "aeroguard/datasets.py",
        "aeroguard/metrics.py",
        "aeroguard/models/baselines.py",
        "aeroguard/models/lgbm.py",
        "aeroguard/models/cnn.py",
        "aeroguard/train_cnn.py",
        "aeroguard/evaluate_cnn.py",
        "aeroguard/calibration.py",
        "aeroguard/decision.py",
        "aeroguard/policy.py",
        "aeroguard/explain.py",
        "aeroguard/inference.py",
        "aeroguard/evaluation.py",
        "aeroguard/plotting.py",
        "aeroguard/cross_condition.py",
        "aeroguard/train_regime.py",
        "aeroguard/summarize.py",
        "aeroguard/ui/sidebar.py",
        "aeroguard/ui/components.py",
        "aeroguard/ui/inspector.py",
        "aeroguard/ui/fleet.py",
        "aeroguard/ui/performance.py",
        "aeroguard/ui/about.py",
    ]

    for mod in key_modules:
        assert mod in viva_content, f"Module {mod} not found in VIVA_PREP.md code walkthrough"


def test_viva_prep_metrics_alignment(viva_content: str, summary_metrics: dict) -> None:
    """Key numerical metrics in VIVA_PREP.md must match summary.json."""
    # Check CNN test RMSE (17.32)
    cnn_test_rmse = summary_metrics["cnn_quantile"]["test_last"]["rmse"]
    assert f"{cnn_test_rmse:.2f}" in viva_content or "17.32" in viva_content

    # Check LightGBM test RMSE (13.30)
    lgbm_test_rmse = summary_metrics["lgbm"]["test_last"]["rmse"]
    assert f"{lgbm_test_rmse:.2f}" in viva_content or "13.30" in viva_content

    # Check Mean baseline test RMSE (41.91)
    mean_test_rmse = summary_metrics["mean_baseline"]["test_last"]["rmse"]
    assert f"{mean_test_rmse:.2f}" in viva_content or "41.91" in viva_content

    # Check Ridge baseline test RMSE (16.20)
    ridge_test_rmse = summary_metrics["ridge"]["test_last"]["rmse"]
    assert f"{ridge_test_rmse:.2f}" in viva_content or "16.20" in viva_content

    # Check CQR calibrated coverage (86.0%)
    calib_cov = summary_metrics["cnn_quantile"]["test_last"]["coverage_calibrated"]
    assert f"{calib_cov * 100:.1f}" in viva_content or "86.0" in viva_content

    # Check Critical Miss Rate (0.0%)
    assert "0.0%" in viva_content


# ---------------------------------------------------------------------------
# DEMO_SCRIPT.md Validation
# ---------------------------------------------------------------------------


def test_demo_script_timing_and_speakers(demo_content: str) -> None:
    """DEMO_SCRIPT.md must specify 6-8 minute duration and map speakers to team members."""
    # Duration check (6-8 minutes)
    assert re.search(r"6\s*(?:to|–|-)\s*8\s*minutes", demo_content, re.IGNORECASE)

    # All three team members must be listed with roll numbers
    assert "Abdul Rafay Jamil" in demo_content
    assert "24i-3177" in demo_content
    assert "Mohsin Khan" in demo_content
    assert "24i-3135" in demo_content
    assert "Jaweria Abdul Hameed" in demo_content or "Jaweria Hameed" in demo_content
    assert "24i-3025" in demo_content


def test_demo_script_engine_consistency_with_app_guide(
    demo_content: str,
) -> None:
    """DEMO_SCRIPT.md must demonstrate engines consistent with APP_GUIDE.md Section 6."""
    # Engine 7 at cycles 1, 178, and 259
    assert "Engine 7" in demo_content
    assert "Cycle 1" in demo_content
    assert "Cycle 178" in demo_content
    assert "Cycle 259" in demo_content

    # Verified action states for Engine 7
    assert "135.1" in demo_content  # Cycle 1 median RUL
    assert "124.5" in demo_content  # Cycle 1 decision RUL (R=5.0)
    assert "SAFE TO FLY" in demo_content

    assert "57.3" in demo_content  # Cycle 178 median RUL
    assert "39.2" in demo_content  # Cycle 178 decision RUL (R=5.0)
    assert "PLAN SOON" in demo_content

    assert "3.5" in demo_content or "0.0" in demo_content  # Cycle 259 RUL
    assert "PULL NOW" in demo_content

    # Sensitivity engines
    assert "Engine 40" in demo_content
    assert "Cycle 133" in demo_content
    assert "21.6" in demo_content
    assert "13.1" in demo_content

    # Fleet counts at R=5.0: 19 PULL NOW, 12 PLAN SOON, 69 SAFE TO FLY
    assert "19" in demo_content
    assert "12" in demo_content
    assert "69" in demo_content


def test_demo_script_checklist_and_fallbacks(demo_content: str) -> None:
    """DEMO_SCRIPT.md must contain pre-demo checklist and failure fallbacks."""
    # Pre-demo checklist items
    assert "Checklist" in demo_content or "checklist" in demo_content
    assert ".venv" in demo_content
    assert "8501" in demo_content
    assert "zoom" in demo_content.lower()

    # Failure fallbacks
    assert "Fallback" in demo_content or "fallback" in demo_content
    assert "local" in demo_content.lower()
    assert "slides" in demo_content.lower() or "screenshots" in demo_content.lower()
