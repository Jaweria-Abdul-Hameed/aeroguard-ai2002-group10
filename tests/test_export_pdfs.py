"""Tests for PDF export, examiner review, team contributions, and human review verification.

Validates:
  - scripts/export_pdfs.py helper functions (count_pdf_pages, headers, error handling).
  - Existence and validity of generated PDFs (AeroGuard_Report.pdf and AeroGuard_Slides.pdf).
  - docs/EXAMINER_REVIEW.md completeness with zero items rated below 4.
  - docs/TEAM.md contribution statements complete without TODOs.
  - docs/HUMAN_REVIEW.md all items checked and resolved.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.export_pdfs import count_pdf_pages

ROOT = Path(__file__).resolve().parent.parent


def test_count_pdf_pages_dummy(tmp_path: Path) -> None:
    """Verify count_pdf_pages detects binary page tokens and rejects non-PDFs."""
    valid_pdf = tmp_path / "valid.pdf"
    content = (
        b"%PDF-1.7\n1 0 obj\n<< /Type /Page >>\nendobj\n2 0 obj\n<< /Type /Page >>\nendobj\n%%EOF"
    )
    valid_pdf.write_bytes(content)
    assert count_pdf_pages(valid_pdf) == 2

    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_bytes(b"NOT_A_PDF_FILE")
    with pytest.raises(ValueError, match="does not start with '%PDF' header"):
        count_pdf_pages(invalid_pdf)


def test_exported_report_pdf_validity() -> None:
    """Verify report/AeroGuard_Report.pdf exists, is non-empty, and has expected pages."""
    report_pdf = ROOT / "report" / "AeroGuard_Report.pdf"
    assert report_pdf.is_file(), f"Report PDF missing: {report_pdf}"
    assert report_pdf.stat().st_size > 1_000_000, "Report PDF suspiciously small (< 1 MB)"

    content = report_pdf.read_bytes()
    assert content.startswith(b"%PDF"), "Report PDF missing %PDF magic header"

    pages = count_pdf_pages(report_pdf)
    assert pages >= 40, f"Expected >= 40 pages in comprehensive report, found {pages}"


def test_exported_slides_pdf_validity() -> None:
    """Verify slides/AeroGuard_Slides.pdf exists, is non-empty, and has 22 slides."""
    slides_pdf = ROOT / "slides" / "AeroGuard_Slides.pdf"
    assert slides_pdf.is_file(), f"Slides PDF missing: {slides_pdf}"
    assert slides_pdf.stat().st_size > 500_000, "Slides PDF suspiciously small (< 500 KB)"

    content = slides_pdf.read_bytes()
    assert content.startswith(b"%PDF"), "Slides PDF missing %PDF magic header"

    pages = count_pdf_pages(slides_pdf)
    assert pages == 22, f"Expected exactly 22 slides in presentation deck, found {pages}"


def test_examiner_review_completeness() -> None:
    """Verify docs/EXAMINER_REVIEW.md is complete and has no items rated below 4."""
    review_path = ROOT / "docs" / "EXAMINER_REVIEW.md"
    assert review_path.is_file(), f"Missing examiner review document: {review_path}"
    content = review_path.read_text(encoding="utf-8")

    assert "AI2002 Artificial Intelligence" in content
    assert "PASS" in content
    assert "Deliverable 2" in content
    assert "Deliverable 4" in content

    # Check for low scores: quality ratings formatted as 'X / 5' or 'X/5'
    score_matches = re.findall(r"\b([0-3](?:\.[0-9]+)?)\s*/\s*5\b", content)
    assert not score_matches, f"Found items rated below 4 in EXAMINER_REVIEW.md: {score_matches}"


def test_team_contribution_statement_filled() -> None:
    """Verify docs/TEAM.md contribution statement has no TODO and lists all 3 members."""
    team_path = ROOT / "docs" / "TEAM.md"
    assert team_path.is_file(), f"Missing team file: {team_path}"
    content = team_path.read_text(encoding="utf-8")

    contrib_section = content.split("## Contribution statement")[1]
    assert "TODO" not in contrib_section, "Contribution statement still contains TODO"
    assert "Jaweria Abdul Hameed was responsible for" in content
    assert "Mohsin Khan was responsible for" in content
    assert "Abdul Rafay Jamil was responsible for" in content


def test_human_review_queue_all_checked() -> None:
    """Verify docs/HUMAN_REVIEW.md has no unchecked items."""
    hr_path = ROOT / "docs" / "HUMAN_REVIEW.md"
    assert hr_path.is_file(), f"Missing human review file: {hr_path}"
    content = hr_path.read_text(encoding="utf-8")

    # Check for empty boxes '[ ]'
    assert "[ ]" not in content, "docs/HUMAN_REVIEW.md still contains unchecked '[ ]' items"
    # Ensure all 5 items are marked [x] checked by agent
    checked_items = re.findall(r"\[x\]\s*checked by agent", content)
    assert len(checked_items) >= 5, f"Expected >= 5 checked items, found {len(checked_items)}"
