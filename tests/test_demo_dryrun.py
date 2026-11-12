"""Automated integration tests for demo dry-run and mock viva verification (T059).

Tests the submission archive extraction, Streamlit AppTest dry-run without browser,
and mock viva seeded question-answer verification against repository files.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from aeroguard.config import ROOT
from scripts.dry_run_demo import (
    extract_archive,
    run_apptest_demo,
    run_mock_viva,
)

ZIP_PATH = ROOT / "dist" / "AeroGuard_Group10.zip"


@pytest.fixture(scope="module")
def extracted_zip_dir() -> Path:
    """Extract submission archive to temporary directory, or yield ROOT in isolated environment."""
    if not ZIP_PATH.is_file():
        # In isolated test runs inside make_submission.py, dist/ is excluded
        # and ROOT is already the extracted application tree
        yield ROOT
        return
    temp_dir = Path(tempfile.mkdtemp(prefix="test_demo_dryrun_"))
    try:
        extract_archive(ZIP_PATH, temp_dir)
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_submission_zip_exists_and_extracts(extracted_zip_dir: Path) -> None:
    """Verify submission archive exists and contains required entry points."""
    if not ZIP_PATH.is_file():
        pytest.skip("dist/AeroGuard_Group10.zip not present in isolated environment.")
    assert (extracted_zip_dir / "app.py").is_file()
    assert (extracted_zip_dir / "pyproject.toml").is_file()
    assert (extracted_zip_dir / "aeroguard").is_dir()
    assert (extracted_zip_dir / "models").is_dir()
    assert (extracted_zip_dir / "reports").is_dir()


def test_demo_apptest_dryrun_from_extracted_zip(extracted_zip_dir: Path) -> None:
    """Verify demo interactions and assertions on the extracted app without a browser."""
    results = run_apptest_demo(extracted_zip_dir)
    assert results["status"] == "PASS"
    assert results["tabs_verified"] == 4
    assert results["actions_verified"] == ["SAFE TO FLY", "PLAN SOON", "PULL NOW"]
    assert results["fleet_counts"]["R=5.0"] == (19, 12, 69)
    assert results["fleet_counts"]["R=1.0"] == (10, 14, 76)
    assert results["fleet_counts"]["R=20.0"] == (24, 15, 61)


def test_mock_viva_ten_seeded_questions() -> None:
    """Verify 10 seeded viva questions are validated against repository files and metrics."""
    viva_results = run_mock_viva(seed=42)
    assert len(viva_results) == 10
    for q in viva_results:
        assert q["verified"] is True
        assert q["notes"]
