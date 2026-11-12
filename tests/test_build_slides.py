"""Tests for AeroGuard presentation slide deck builder (slides/build_slides.py).

Validates that:
- Team metadata loads properly from docs/TEAM.md
- Summary metrics load correctly from reports/metrics/summary.json
- The presentation deck contains exactly 22 slides in 16:9 widescreen format
- Every slide has speaker notes with presenter name, roll number, and duration
- Content slides do not exceed 90 words (preventing text overflow)
- Every picture shape contains valid embedded image data
- Numbers in the benchmark comparison table (Slide 14) exactly match summary.json
- verify_presentation() reports clean pass on all quality checks
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pptx import Presentation

from aeroguard.config import METRICS_DIR, ROOT
from slides.build_slides import (
    DEFAULT_OUTPUT_PATH,
    SLIDE_HEIGHT,
    SLIDE_WIDTH,
    build_presentation,
    load_summary_metrics,
    load_team_metadata,
    verify_presentation,
)


@pytest.fixture(scope="module")
def presentation_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build and provide a presentation instance for test verification."""
    # If the default artifact exists, use it; otherwise build into temp dir
    if DEFAULT_OUTPUT_PATH.is_file():
        return DEFAULT_OUTPUT_PATH
    temp_dir = tmp_path_factory.mktemp("slides_test")
    output = temp_dir / "AeroGuard_Slides.pptx"
    build_presentation(output_path=output)
    return output


def test_load_team_metadata() -> None:
    """Verify that team metadata loads from docs/TEAM.md with 3 members."""
    team = load_team_metadata(ROOT / "docs" / "TEAM.md")
    assert len(team) == 3
    assert team[0].name == "Jaweria Abdul Hameed"
    assert team[0].roll_no == "24i-3025"
    assert "LightGBM" in team[0].role

    assert team[1].name == "Mohsin Khan"
    assert team[1].roll_no == "24i-3135"
    assert "1D-CNN" in team[1].role

    assert team[2].name == "Abdul Rafay Jamil"
    assert team[2].roll_no == "24i-3177"
    assert "Streamlit" in team[2].role


def test_load_summary_metrics() -> None:
    """Verify that summary metrics load properly from reports/metrics/summary.json."""
    metrics = load_summary_metrics(METRICS_DIR / "summary.json")
    assert "mean_baseline" in metrics
    assert "ridge" in metrics
    assert "lgbm" in metrics
    assert "cnn_quantile" in metrics
    assert "decision" in metrics
    assert "policy" in metrics

    # Sanity checks on test_last metrics
    cnn_test = metrics["cnn_quantile"]["test_last"]
    assert cnn_test["rmse"] == pytest.approx(17.32, abs=0.1)
    assert cnn_test["late_rate"] == pytest.approx(0.44, abs=0.05)


def test_presentation_slide_count_and_aspect(presentation_path: Path) -> None:
    """Verify exactly 22 slides and 16:9 widescreen dimensions."""
    prs = Presentation(str(presentation_path))
    assert len(prs.slides) == 22, f"Expected 22 slides, found {len(prs.slides)}"

    # 16:9 aspect ratio: 13.333 x 7.5 inches
    assert prs.slide_width == SLIDE_WIDTH
    assert prs.slide_height == SLIDE_HEIGHT


def test_every_slide_has_complete_speaker_notes(presentation_path: Path) -> None:
    """Verify every slide has structured speaker notes with presenter, role, and duration."""
    prs = Presentation(str(presentation_path))
    assert len(prs.slides) == 22

    for idx, slide in enumerate(prs.slides, start=1):
        assert slide.has_notes_slide, f"Slide {idx} has no notes slide"
        notes_text = slide.notes_slide.notes_text_frame.text.strip()
        assert len(notes_text) > 80, f"Slide {idx} notes too short ({len(notes_text)} chars)"
        assert "Presenter:" in notes_text, f"Slide {idx} missing 'Presenter:' header"
        assert "Role:" in notes_text, f"Slide {idx} missing 'Role:' header"
        assert "Duration:" in notes_text, f"Slide {idx} missing 'Duration:' header"
        assert "Spoken Script:" in notes_text, f"Slide {idx} missing 'Spoken Script:' header"


def test_content_slides_word_count_limit(presentation_path: Path) -> None:
    """Verify that no content slide (slides 2 to 21) exceeds 90 words on visible shapes."""
    prs = Presentation(str(presentation_path))

    for idx in range(2, 22):
        slide = prs.slides[idx - 1]
        word_count = 0
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    word_count += len(p.text.split())
            elif shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            word_count += len(p.text.split())

        assert word_count <= 90, f"Slide {idx} has {word_count} words (> 90 word limit)"


def test_embedded_images_are_valid(presentation_path: Path) -> None:
    """Verify all picture shapes contain valid, non-empty image blobs."""
    prs = Presentation(str(presentation_path))
    total_pictures = 0

    for idx, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if shape.shape_type == 13:  # MSO_SHAPE_TYPE.PICTURE
                total_pictures += 1
                img = shape.image
                assert len(img.blob) > 1000, (
                    f"Slide {idx} picture blob too small ({len(img.blob)} bytes)"
                )
                assert img.content_type in ("image/png", "image/jpeg")

    # We expect 20 slides to contain images (all except title slide 1 and table slide 14)
    assert total_pictures >= 20, f"Expected at least 20 pictures, found {total_pictures}"


def test_slide_14_table_metrics_match_summary(presentation_path: Path) -> None:
    """Verify that Slide 14 model comparison table cells match summary.json."""
    prs = Presentation(str(presentation_path))
    slide14 = prs.slides[13]  # 0-indexed slide 14

    table = None
    for shape in slide14.shapes:
        if shape.has_table:
            table = shape.table
            break

    assert table is not None, "Slide 14 does not contain a table shape"
    assert len(table.rows) == 5
    assert len(table.columns) == 5

    # Check headers
    headers = [cell.text_frame.text.strip() for cell in table.rows[0].cells]
    assert headers[0] == "Model Architecture"
    assert "RMSE" in headers[1]
    assert "MAE" in headers[2]
    assert "NASA Score" in headers[3]
    assert "Late Rate" in headers[4]

    # Load summary json to verify numbers
    summary = json.loads((METRICS_DIR / "summary.json").read_text(encoding="utf-8"))
    cnn_test = summary["cnn_quantile"]["test_last"]
    lgbm_test = summary["lgbm"]["test_last"]

    # Row 3: LightGBM
    lgbm_row = [cell.text_frame.text.strip() for cell in table.rows[3].cells]
    assert "LightGBM" in lgbm_row[0]
    assert f"{lgbm_test['rmse']:.2f}" in lgbm_row[1]
    assert f"{lgbm_test['late_rate'] * 100:.1f}%" in lgbm_row[4]

    # Row 4: Quantile 1D-CNN
    cnn_row = [cell.text_frame.text.strip() for cell in table.rows[4].cells]
    assert "Quantile 1D-CNN" in cnn_row[0]
    assert f"{cnn_test['rmse']:.2f}" in cnn_row[1]
    assert f"{cnn_test['late_rate'] * 100:.1f}%" in cnn_row[4]


def test_verify_presentation_function(presentation_path: Path) -> None:
    """Verify that verify_presentation() returns all_passed == True."""
    stats = verify_presentation(presentation_path)
    assert stats["all_passed"] is True
    assert stats["slide_count"] == 22
    assert all(stats["has_notes"].values())
