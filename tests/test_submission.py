"""Unit and integration tests for scripts/make_submission.py.

Verifies:
  - Parsing of Group ID from docs/TEAM.md.
  - Whitelist and exclusion filtering logic.
  - Submission ZIP generation, structure, and < 200 MB size limit.
  - dist/CONTENTS.txt format and completeness.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from aeroguard.config import ROOT
from scripts.make_submission import (
    MAX_ZIP_BYTES,
    collect_submission_files,
    compute_file_sha256,
    get_group_id,
    is_whitelisted_file,
)

TEAM_FILE = ROOT / "docs" / "TEAM.md"
DIST_DIR = ROOT / "dist"
ZIP_PATH = DIST_DIR / "AeroGuard_Group10.zip"
CONTENTS_PATH = DIST_DIR / "CONTENTS.txt"


def test_get_group_id_from_team_file() -> None:
    """Verify group ID parsed from docs/TEAM.md matches expected value '10'."""
    assert TEAM_FILE.is_file(), f"Missing {TEAM_FILE}"
    group_id = get_group_id(TEAM_FILE)
    assert group_id == "10", f"Expected group ID '10', got '{group_id}'"


def test_get_group_id_invalid(tmp_path: Path) -> None:
    """Verify get_group_id raises appropriate errors on invalid files."""
    missing_file = tmp_path / "nonexistent.md"
    with pytest.raises(FileNotFoundError):
        get_group_id(missing_file)

    bad_file = tmp_path / "bad_team.md"
    bad_file.write_text("# Team\nNo group ID here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not find"):
        get_group_id(bad_file)

    todo_file = tmp_path / "todo_team.md"
    todo_file.write_text("| Group ID | TODO |\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or unfilled Group ID"):
        get_group_id(todo_file)


def test_whitelist_and_exclusions() -> None:
    """Verify whitelist inclusion and strict exclusion filters."""
    # Whitelisted items (must be True for existing files)
    assert is_whitelisted_file("app.py", ROOT) is True
    assert is_whitelisted_file("aeroguard/config.py", ROOT) is True
    assert is_whitelisted_file("scripts/make_submission.py", ROOT) is True
    assert is_whitelisted_file("tests/test_app.py", ROOT) is True
    assert is_whitelisted_file("README.md", ROOT) is True
    assert is_whitelisted_file("requirements.txt", ROOT) is True
    assert is_whitelisted_file("pyproject.toml", ROOT) is True
    assert is_whitelisted_file(".streamlit/config.toml", ROOT) is True
    assert is_whitelisted_file("docs/SPEC.md", ROOT) is True
    assert is_whitelisted_file("docs/TEAM.md", ROOT) is True
    assert is_whitelisted_file("data/raw/DATA_SOURCE.md", ROOT) is True
    assert is_whitelisted_file("data/raw/train_FD001.txt", ROOT) is True
    assert is_whitelisted_file("data/processed/splits_fd001.json", ROOT) is True
    assert is_whitelisted_file("data/sample/sample_healthy_engine.csv", ROOT) is True
    assert is_whitelisted_file("notebooks/AeroGuard_Evaluation.ipynb", ROOT) is True
    assert is_whitelisted_file("video/AeroGuard_Video_1_Promo_Teaser.mp4", ROOT) is True
    assert is_whitelisted_file("data/test_uploads/01_engine_safe_to_fly.csv", ROOT) is False
    assert is_whitelisted_file("models/fd001/cnn.pt", ROOT) is True
    assert is_whitelisted_file("reports/metrics/summary.json", ROOT) is True
    assert is_whitelisted_file("report/AeroGuard_Report.docx", ROOT) is True
    assert is_whitelisted_file("report/build_report.py", ROOT) is True
    assert is_whitelisted_file("slides/AeroGuard_Slides.pptx", ROOT) is True
    assert is_whitelisted_file("slides/build_slides.py", ROOT) is True

    # Excluded items (must be False)
    assert is_whitelisted_file("AI_Project_Statement.md", ROOT) is False
    assert is_whitelisted_file("Our-idea-AeroGuard.md", ROOT) is False
    assert is_whitelisted_file("AGENTS.md", ROOT) is False
    assert is_whitelisted_file("tasklist.md", ROOT) is False
    assert is_whitelisted_file("CLAUDE.md", ROOT) is False
    assert is_whitelisted_file("GEMINI.md", ROOT) is False
    assert is_whitelisted_file(".coverage", ROOT) is False
    assert is_whitelisted_file(".venv/pyvenv.cfg", ROOT) is False
    assert is_whitelisted_file("dist/AeroGuard_Group10.zip", ROOT) is False
    assert is_whitelisted_file("docs/runs/T057_build.md", ROOT) is False
    assert is_whitelisted_file("docs/FINAL_HANDOFF.md", ROOT) is False


def test_collect_submission_files() -> None:
    """Verify collected submission file count and paths."""
    files = collect_submission_files(ROOT)
    arcnames = {arcname for _, arcname in files}

    assert len(files) >= 200, f"Expected >= 200 files, found {len(files)}"
    assert "app.py" in arcnames
    assert "aeroguard/config.py" in arcnames
    assert "report/AeroGuard_Report.docx" in arcnames
    assert "slides/AeroGuard_Slides.pptx" in arcnames
    assert "docs/SPEC.md" in arcnames
    assert "data/raw/train_FD001.txt" in arcnames

    # Check zero prohibited files
    for name in arcnames:
        assert not name.startswith(".git/"), f"Prohibited .git file: {name}"
        assert not name.startswith(".venv/"), f"Prohibited .venv file: {name}"
        assert "__pycache__" not in name, f"Prohibited cache file: {name}"
        assert not name.startswith("dist/"), f"Prohibited dist file: {name}"
        assert not name.startswith("docs/runs/"), f"Prohibited doc run log: {name}"
        assert not name.startswith("data/raw/_downloads/"), f"Prohibited download cache: {name}"
        assert not name.startswith("report/build/"), f"Prohibited report build dir: {name}"
        assert not name.endswith(".pyc"), f"Prohibited bytecode: {name}"
        assert name not in {
            "AI_Project_Statement.md",
            "Our-idea-AeroGuard.md",
            "AGENTS.md",
            "tasklist.md",
            "CLAUDE.md",
            "GEMINI.md",
            "docs/FINAL_HANDOFF.md",
        }, f"Prohibited internal file: {name}"


def test_submission_zip_validity_and_size() -> None:
    """Verify dist/AeroGuard_Group10.zip exists, is valid zip, and size < 200 MB."""
    if not ZIP_PATH.is_file():
        pytest.skip("dist/AeroGuard_Group10.zip not yet generated in this environment.")

    size = ZIP_PATH.stat().st_size
    assert 1_000_000 < size < MAX_ZIP_BYTES, (
        f"Zip size {size:,} bytes not in valid range (1 MB < size < {MAX_ZIP_BYTES:,})"
    )

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        namelist = zf.namelist()
        assert len(namelist) >= 200, f"Expected >= 200 entries in zip, found {len(namelist)}"
        assert "app.py" in namelist
        assert "aeroguard/config.py" in namelist
        assert "report/AeroGuard_Report.docx" in namelist
        assert "slides/AeroGuard_Slides.pptx" in namelist
        assert "docs/SPEC.md" in namelist
        assert "data/raw/train_FD001.txt" in namelist

        for name in namelist:
            assert not name.startswith(".git/"), f"Prohibited .git file in zip: {name}"
            assert not name.startswith(".venv/"), f"Prohibited .venv file in zip: {name}"
            assert "__pycache__" not in name, f"Prohibited cache in zip: {name}"
            assert not name.startswith("dist/"), f"Prohibited dist in zip: {name}"
            assert not name.startswith("docs/runs/"), f"Prohibited doc run in zip: {name}"
            raw_dl = "data/raw/_downloads/"
            assert not name.startswith(raw_dl), f"Prohibited raw downloads in zip: {name}"
            assert not name.startswith("report/build/"), f"Prohibited report build in zip: {name}"
            assert not name.endswith(".pyc"), f"Prohibited bytecode in zip: {name}"
            assert name not in {
                "AI_Project_Statement.md",
                "Our-idea-AeroGuard.md",
                "AGENTS.md",
                "tasklist.md",
                "CLAUDE.md",
                "GEMINI.md",
                "docs/FINAL_HANDOFF.md",
            }, f"Prohibited internal file in zip: {name}"


def test_contents_txt_validity() -> None:
    """Verify dist/CONTENTS.txt contains expected sections, file counts, and sha256."""
    if not CONTENTS_PATH.is_file():
        pytest.skip("dist/CONTENTS.txt not yet generated in this environment.")

    content = CONTENTS_PATH.read_text(encoding="utf-8")
    assert "AEROGUARD FINAL SUBMISSION ARCHIVE INVENTORY" in content
    assert "Archive Name:       AeroGuard_Group10.zip" in content
    assert "Archive SHA-256:" in content
    assert "app.py" in content
    assert "aeroguard/config.py" in content
    assert "report/AeroGuard_Report.docx" in content
    assert "slides/AeroGuard_Slides.pptx" in content

    if ZIP_PATH.is_file():
        expected_sha256 = compute_file_sha256(ZIP_PATH)
        assert expected_sha256 in content, "SHA-256 in CONTENTS.txt does not match actual zip hash"
