"""Export AeroGuard report and slides to PDF via Microsoft Office COM automation.

This script automates Microsoft Word and PowerPoint via COM to produce:
  - report/AeroGuard_Report.pdf (from report/AeroGuard_Report.docx)
  - slides/AeroGuard_Slides.pdf (from slides/AeroGuard_Slides.pptx)

Requirements:
  - Microsoft Word and PowerPoint installed on Windows host.
  - pywin32 installed in the Python environment.
  - Safe error handling ensuring COM applications are always closed and terminated.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCX = ROOT / "report" / "AeroGuard_Report.docx"
DEFAULT_REPORT_PDF = ROOT / "report" / "AeroGuard_Report.pdf"
DEFAULT_PPTX = ROOT / "slides" / "AeroGuard_Slides.pptx"
DEFAULT_SLIDES_PDF = ROOT / "slides" / "AeroGuard_Slides.pdf"


def count_pdf_pages(pdf_path: Path) -> int:
    """Count pages in a PDF file by inspecting binary page object tokens.

    Args:
        pdf_path: Path to the target PDF file.

    Returns:
        Integer count of detected pages.

    Raises:
        ValueError: If file does not start with %PDF header.
    """
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"File {pdf_path} does not start with '%PDF' header.")
    matches = re.findall(rb"/Type\s*/Page\b", data)
    return len(matches)


def export_word_to_pdf(docx_path: Path, pdf_path: Path) -> tuple[Path, int]:
    """Export a Word DOCX document to PDF using Microsoft Word COM.

    Args:
        docx_path: Absolute path to input DOCX file.
        pdf_path: Absolute path to destination PDF file.

    Returns:
        Tuple of (pdf_path, page_count).
    """
    if not docx_path.is_file():
        raise FileNotFoundError(f"Source DOCX not found: {docx_path}")

    # Ensure parent output directory exists
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    import win32com.client  # type: ignore

    logger.info("Starting Microsoft Word COM instance...")
    word: Any = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    doc = None
    try:
        logger.info("Opening document: %s", docx_path)
        doc = word.Documents.Open(str(docx_path.resolve()))
        logger.info("Exporting to PDF: %s (FileFormat=17)", pdf_path)
        # FileFormat=17 corresponds to wdFormatPDF
        doc.SaveAs2(str(pdf_path.resolve()), FileFormat=17)
        logger.info("Saved PDF successfully.")
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception as e:
                logger.warning("Error closing Word document: %s", e)
        try:
            word.Quit()
            logger.info("Terminated Microsoft Word COM instance.")
        except Exception as e:
            logger.warning("Error terminating Word application: %s", e)

    if not pdf_path.is_file():
        raise RuntimeError(f"Expected PDF file was not created: {pdf_path}")

    pages = count_pdf_pages(pdf_path)
    return pdf_path, pages


def export_powerpoint_to_pdf(pptx_path: Path, pdf_path: Path) -> tuple[Path, int]:
    """Export a PowerPoint PPTX presentation to PDF using PowerPoint COM.

    Args:
        pptx_path: Absolute path to input PPTX file.
        pdf_path: Absolute path to destination PDF file.

    Returns:
        Tuple of (pdf_path, slide_count).
    """
    if not pptx_path.is_file():
        raise FileNotFoundError(f"Source PPTX not found: {pptx_path}")

    # Ensure parent output directory exists
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    import win32com.client  # type: ignore

    logger.info("Starting Microsoft PowerPoint COM instance...")
    ppt: Any = win32com.client.Dispatch("PowerPoint.Application")
    pres = None
    try:
        logger.info("Opening presentation: %s", pptx_path)
        # ppSaveAsPDF = 32
        pres = ppt.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)
        logger.info("Exporting to PDF: %s (Format=32)", pdf_path)
        pres.SaveAs(str(pdf_path.resolve()), 32)
        logger.info("Saved PDF successfully.")
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception as e:
                logger.warning("Error closing PowerPoint presentation: %s", e)
        try:
            ppt.Quit()
            logger.info("Terminated Microsoft PowerPoint COM instance.")
        except Exception as e:
            logger.warning("Error terminating PowerPoint application: %s", e)

    if not pdf_path.is_file():
        raise RuntimeError(f"Expected PDF file was not created: {pdf_path}")

    pages = count_pdf_pages(pdf_path)
    return pdf_path, pages


def main(argv: list[str] | None = None) -> int:
    """CLI driver for exporting AeroGuard report and slides to PDF.

    Args:
        argv: Optional list of command-line arguments.

    Returns:
        Exit code: 0 on success, non-zero on error.
    """
    parser = argparse.ArgumentParser(
        description="Export AeroGuard report and slides to PDF via Microsoft Office COM."
    )
    parser.add_argument(
        "--docx",
        type=Path,
        default=DEFAULT_DOCX,
        help="Input report DOCX path",
    )
    parser.add_argument(
        "--report-pdf",
        type=Path,
        default=DEFAULT_REPORT_PDF,
        help="Output report PDF path",
    )
    parser.add_argument(
        "--pptx",
        type=Path,
        default=DEFAULT_PPTX,
        help="Input slides PPTX path",
    )
    parser.add_argument(
        "--slides-pdf",
        type=Path,
        default=DEFAULT_SLIDES_PDF,
        help="Output slides PDF path",
    )
    args = parser.parse_args(argv)

    print("=" * 70)
    print("AeroGuard Microsoft Office COM PDF Exporter")
    print("=" * 70)

    try:
        # 1. Export Report
        print(f"\n[1/2] Converting Report: {args.docx.name} -> {args.report_pdf.name}")
        report_pdf, report_pages = export_word_to_pdf(args.docx, args.report_pdf)
        report_size = report_pdf.stat().st_size
        header = report_pdf.read_bytes()[:5].decode("ascii", errors="replace")
        print(f"  -> File: {report_pdf}")
        print(f"  -> Size: {report_size:,} bytes")
        print(f"  -> Header check: {header!r} (Valid %PDF)")
        print(f"  -> Page count: {report_pages} pages")

        # 2. Export Slides
        print(f"\n[2/2] Converting Slides: {args.pptx.name} -> {args.slides_pdf.name}")
        slides_pdf, slides_pages = export_powerpoint_to_pdf(args.pptx, args.slides_pdf)
        slides_size = slides_pdf.stat().st_size
        header_slides = slides_pdf.read_bytes()[:5].decode("ascii", errors="replace")
        print(f"  -> File: {slides_pdf}")
        print(f"  -> Size: {slides_size:,} bytes")
        print(f"  -> Header check: {header_slides!r} (Valid %PDF)")
        print(f"  -> Page count: {slides_pages} slides")

        print("\n" + "=" * 70)
        print("PDF EXPORT COMPLETE & VERIFIED")
        print(f"  Report: {report_pdf} ({report_pages} pages, {report_size:,} bytes)")
        print(f"  Slides: {slides_pdf} ({slides_pages} slides, {slides_size:,} bytes)")
        print("=" * 70)
        return 0

    except Exception as exc:
        logger.exception("PDF export failed: %s", exc)
        print(f"\nERROR: PDF export failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
