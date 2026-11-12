"""Report builder: resolves placeholders, validates assets, and compiles report to DOCX.

Reads ``report/report_template.md``, dynamically resolves JSON metric placeholders
(e.g., ``{{summary.cnn_quantile.test_last.rmse}}``,
``{{eda_summary.test_rul_stats.FD001.min|int}}``),
team metadata from ``docs/TEAM.md``, and pre-rendered markdown tables from
``reports/tables/*.md``. Verifies all 39 referenced figures and screenshots exist on disk,
writes the consolidated Markdown to ``report/build/AeroGuard_Report.md``, and invokes
``pypandoc`` to generate the final Word document ``report/AeroGuard_Report.docx`` with
a Table of Contents. Also attempts PDF export via ``docx2pdf`` if Microsoft Word is available.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path for direct script execution
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pypandoc  # noqa: E402

from aeroguard.config import (  # noqa: E402
    METRICS_DIR,
    ROOT,
    TABLES_DIR,
)

logger = logging.getLogger(__name__)

REPORT_DIR: Path = ROOT / "report"
TEMPLATE_PATH: Path = REPORT_DIR / "report_template.md"
BUILD_DIR: Path = REPORT_DIR / "build"
BUILT_MD_PATH: Path = BUILD_DIR / "AeroGuard_Report.md"
OUTPUT_DOCX_PATH: Path = REPORT_DIR / "AeroGuard_Report.docx"
OUTPUT_PDF_PATH: Path = REPORT_DIR / "AeroGuard_Report.pdf"
TEAM_PATH: Path = ROOT / "docs" / "TEAM.md"


class UnresolvedPlaceholdersError(ValueError):
    """Raised when one or more placeholders in the report template cannot be resolved."""


class MissingImagesError(FileNotFoundError):
    """Raised when one or more images referenced in the report template do not exist on disk."""


def load_metrics(metrics_dir: Path = METRICS_DIR) -> dict[str, Any]:
    """Load all JSON metric files in the metrics directory into an in-memory dictionary.

    Args:
        metrics_dir: Directory containing metric JSON files.

    Returns:
        Mapping from filename stem (e.g. 'summary', 'eda_summary') to parsed JSON data.
    """
    metrics: dict[str, Any] = {}
    if not metrics_dir.is_dir():
        logger.warning("Metrics directory does not exist: %s", metrics_dir)
        return metrics

    for json_file in sorted(metrics_dir.glob("*.json")):
        try:
            with open(json_file, encoding="utf-8") as f:
                metrics[json_file.stem] = json.load(f)
        except Exception as exc:
            logger.error("Failed to read JSON metric file %s: %s", json_file, exc)
            raise
    return metrics


def load_team_data(team_path: Path = TEAM_PATH) -> dict[str, str]:
    """Parse team metadata and member roster from docs/TEAM.md.

    Args:
        team_path: Path to the markdown file defining team information.

    Returns:
        Dictionary of field names to string values, including 'Members' for the roster table.
    """
    fields: dict[str, str] = {}
    if not team_path.is_file():
        logger.warning("TEAM.md file does not exist: %s", team_path)
        return fields

    content = team_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    # 1. Parse metadata table: | Field | Value |
    in_members = False
    members_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## Members"):
            in_members = True
            continue
        if in_members:
            if stripped.startswith("## "):
                in_members = False
            elif stripped:
                members_lines.append(stripped)
            continue

        if "|" in line:
            parts = [p.strip() for p in line.split("|")[1:-1]]
            if len(parts) >= 2:
                field_name, field_val = parts[0], parts[1]
                if field_name != "Field" and not field_name.startswith("---"):
                    fields[field_name] = field_val

    if members_lines:
        fields["Members"] = "\n".join(members_lines)

    return fields


def load_tables(tables_dir: Path = TABLES_DIR) -> dict[str, str]:
    """Load pre-rendered markdown tables from reports/tables/*.md.

    Args:
        tables_dir: Directory containing table markdown files.

    Returns:
        Mapping from table stem (e.g. 'model_comparison_fd001') to table markdown content.
    """
    tables: dict[str, str] = {}
    if not tables_dir.is_dir():
        logger.warning("Tables directory does not exist: %s", tables_dir)
        return tables

    for md_file in sorted(tables_dir.glob("*.md")):
        if md_file.name == ".gitkeep":
            continue
        tables[md_file.stem] = md_file.read_text(encoding="utf-8").strip()
    return tables


def format_metric_value(val: Any, fmt: str | None = None) -> str:
    """Format a metric value according to an optional format specifier.

    Supported format specifiers:
      - 'int': rounded integer (e.g. 100).
      - 'pct': percentage with 1 decimal place (e.g. 80.0%).
      - 'f3': 3 decimal places (e.g. 0.123).
      - None / empty: 2 decimal places for floats, otherwise raw string representation.

    Args:
        val: Raw numeric or string value.
        fmt: Optional format modifier string.

    Returns:
        Formatted string representation.

    Raises:
        ValueError: If the format modifier is unrecognized or cannot be applied.
    """
    if fmt == "int":
        return f"{int(round(float(val))):d}"
    if fmt == "pct":
        return f"{float(val) * 100:.1f}%"
    if fmt == "f3":
        return f"{float(val):.3f}"
    if fmt is None or fmt == "":
        if isinstance(val, float):
            return f"{val:.2f}"
        return str(val)
    raise ValueError(f"Unsupported format specifier '{fmt}' for value '{val}'")


def resolve_placeholder_value(
    ph: str,
    metrics: dict[str, Any],
    team: dict[str, str],
    tables: dict[str, str],
) -> str:
    """Resolve a single placeholder expression into its corresponding string content.

    Args:
        ph: Placeholder expression inside '{{' and '}}' (e.g. 'summary.rmse|f3', 'team:Project').
        metrics: Dictionary of metric JSON trees.
        team: Dictionary of team fields.
        tables: Dictionary of markdown tables.

    Returns:
        Resolved string content.

    Raises:
        KeyError: If any component of the placeholder key path cannot be located.
        ValueError: If formatting fails.
    """
    stripped = ph.strip()

    # Category 1: Team metadata
    if stripped.startswith("team:"):
        key = stripped[5:].strip()
        if key not in team:
            raise KeyError(f"Missing team metadata key: '{key}'")
        return team[key]

    # Category 2: Pre-rendered Markdown tables
    if stripped.startswith("table:"):
        table_name = stripped[6:].strip()
        if table_name not in tables:
            raise KeyError(f"Missing table artifact: '{table_name}'")
        return tables[table_name]

    # Category 3: Metrics JSON dot-separated path
    fmt: str | None = None
    key_expr = stripped
    if "|" in stripped:
        key_expr, fmt = stripped.split("|", 1)
        key_expr = key_expr.strip()
        fmt = fmt.strip()

    parts = key_expr.split(".")
    stem = parts[0]
    if stem not in metrics:
        raise KeyError(f"Metric source '{stem}' not found in loaded metrics")

    curr: Any = metrics[stem]
    for part in parts[1:]:
        if isinstance(curr, dict):
            if part in curr:
                curr = curr[part]
            elif part.isdigit() and int(part) in curr:
                curr = curr[int(part)]
            else:
                raise KeyError(f"Key '{part}' not found traversing '{key_expr}'")
        elif isinstance(curr, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(curr):
                curr = curr[idx]
            else:
                raise KeyError(f"Index {idx} out of range traversing '{key_expr}'")
        else:
            raise KeyError(f"Cannot traverse into '{type(curr).__name__}' at '{part}'")

    return format_metric_value(curr, fmt)


def resolve_markdown_placeholders(
    markdown_text: str,
    metrics: dict[str, Any],
    team: dict[str, str],
    tables: dict[str, str],
) -> tuple[str, list[str]]:
    """Scan and replace all placeholder expressions in markdown text.

    Args:
        markdown_text: Template markdown string.
        metrics: Dictionary of metric JSON trees.
        team: Dictionary of team fields.
        tables: Dictionary of markdown tables.

    Returns:
        tuple[str, list[str]]: (resolved_markdown, unresolved_placeholders_list).
    """
    unresolved: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw_ph = match.group(1)
        try:
            return resolve_placeholder_value(raw_ph, metrics, team, tables)
        except Exception as exc:
            logger.warning("Unresolved placeholder '{{%s}}': %s", raw_ph, exc)
            unresolved.append(raw_ph.strip())
            return match.group(0)

    # First pass replacement
    pattern = re.compile(r"\{\{([^}]+)\}\}")
    resolved = pattern.sub(_repl, markdown_text)

    # Detect any remaining unexpanded placeholders
    remaining = pattern.findall(resolved)
    for rem in remaining:
        clean = rem.strip()
        if clean not in unresolved:
            unresolved.append(clean)

    return resolved, sorted(list(set(unresolved)))


def extract_image_references(markdown_text: str) -> list[str]:
    """Extract all referenced image targets from markdown image links.

    Matches standard Markdown image syntax: ``![alt](image_path)``.

    Args:
        markdown_text: Markdown text to scan.

    Returns:
        List of image path strings in order of occurrence.
    """
    pattern = re.compile(r"!\[.*?\]\(([^)\s]+)")
    return pattern.findall(markdown_text)


def validate_images_exist(image_paths: list[str], base_dir: Path = ROOT) -> list[str]:
    """Check that all referenced image paths exist as files on disk.

    Args:
        image_paths: Sequence of image paths (relative or absolute).
        base_dir: Base directory to resolve relative image paths against.

    Returns:
        List of missing image path strings.
    """
    missing: list[str] = []
    for path_str in image_paths:
        p = Path(path_str)
        resolved_path = p if p.is_absolute() else base_dir / p
        if not resolved_path.is_file():
            missing.append(path_str)
    return missing


def are_headings_numbered(markdown_text: str) -> bool:
    """Check whether markdown headings already include numerical prefixes (e.g., '1.', '1.1').

    Args:
        markdown_text: Markdown content to inspect.

    Returns:
        True if at least one heading begins with numeric section numbering.
    """
    return bool(re.search(r"^#{1,6}\s+\d+(\.\d+)*\s", markdown_text, re.MULTILINE))


def count_words_and_images(markdown_text: str) -> dict[str, int]:
    """Compute word count, token count, and image count for a markdown document.

    Args:
        markdown_text: Markdown content to analyze.

    Returns:
        Dictionary with 'words_alnum', 'tokens_split', and 'images' counts.
    """
    words_alnum = len(re.findall(r"\b\w+\b", markdown_text))
    tokens_split = len(markdown_text.split())
    images = len(extract_image_references(markdown_text))
    return {
        "words_alnum": words_alnum,
        "tokens_split": tokens_split,
        "images": images,
    }


def _print_manual_pdf_instructions(docx_path: Path, pdf_path: Path) -> None:
    """Print instructions for exporting the DOCX to PDF using Microsoft Word."""
    print("----------------------------------------------------------------------")
    print("PDF EXPORT INSTRUCTIONS:")
    print("To export the report to PDF manually from Microsoft Word:")
    print(f"  1. Open '{docx_path.resolve()}' in Microsoft Word.")
    print("  2. Click File -> Export -> Create PDF/XPS Document.")
    print(f"  3. Save to '{pdf_path.resolve()}'.")
    print("----------------------------------------------------------------------")


def try_convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> Path | None:
    """Attempt to convert a DOCX document to PDF via docx2pdf if Word is available.

    Args:
        docx_path: Path to the input DOCX file.
        pdf_path: Path to the output PDF file.

    Returns:
        Path to the output PDF file if successful, otherwise None.
    """
    try:
        import docx2pdf  # type: ignore

        print(f"Attempting PDF conversion via docx2pdf: {docx_path.name} -> {pdf_path.name}...")
        docx2pdf.convert(str(docx_path), str(pdf_path))
        if pdf_path.is_file() and pdf_path.stat().st_size > 0:
            print(f"PDF generated successfully: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
            return pdf_path
        print("docx2pdf completed but output PDF was not found or is empty.")
        _print_manual_pdf_instructions(docx_path, pdf_path)
        return None
    except ImportError:
        print("docx2pdf is not installed in the current environment.")
        _print_manual_pdf_instructions(docx_path, pdf_path)
        return None
    except Exception as exc:
        print(f"docx2pdf conversion failed ({exc}). Microsoft Word may not be available.")
        _print_manual_pdf_instructions(docx_path, pdf_path)
        return None


def build_report(
    template_path: Path = TEMPLATE_PATH,
    build_dir: Path = BUILD_DIR,
    output_docx: Path = OUTPUT_DOCX_PATH,
    output_pdf: Path = OUTPUT_PDF_PATH,
    try_pdf: bool = True,
    resource_path: Path = ROOT,
    metrics_dir: Path | None = None,
    team_path: Path | None = None,
    tables_dir: Path | None = None,
) -> tuple[Path, Path, Path | None]:
    """Execute the full report compilation pipeline.

    Resolves template placeholders, validates that all referenced images exist,
    writes the resolved Markdown document to ``report/build/AeroGuard_Report.md``,
    and invokes Pandoc via ``pypandoc`` to generate ``report/AeroGuard_Report.docx``.

    Args:
        template_path: Path to the markdown template source.
        build_dir: Directory where intermediate resolved markdown is stored.
        output_docx: Path to the generated DOCX file.
        output_pdf: Path to the generated PDF file.
        try_pdf: Whether to attempt conversion to PDF via docx2pdf.
        resource_path: Path to the repository root for Pandoc resource lookup.
        metrics_dir: Directory containing metric JSON files (defaults to resource_path
            or METRICS_DIR).
        team_path: Path to TEAM.md (defaults to resource_path or TEAM_PATH).
        tables_dir: Directory containing table markdown files (defaults to resource_path
            or TABLES_DIR).

    Returns:
        tuple[Path, Path, Path | None]: (built_markdown_path, docx_path, pdf_path_or_none).

    Raises:
        FileNotFoundError: If the template file or any referenced image is missing.
        UnresolvedPlaceholdersError: If any template placeholder cannot be resolved.
    """
    if not template_path.is_file():
        raise FileNotFoundError(f"Report template not found: {template_path}")

    print(f"Reading template from {template_path}...")
    template_text = template_path.read_text(encoding="utf-8")

    # 1. Resolve paths for data sources
    m_dir = metrics_dir or (resource_path / "reports" / "metrics")
    if not m_dir.is_dir():
        m_dir = METRICS_DIR

    t_path = team_path or (resource_path / "docs" / "TEAM.md")
    if not t_path.is_file():
        t_path = TEAM_PATH

    tbl_dir = tables_dir or (resource_path / "reports" / "tables")
    if not tbl_dir.is_dir():
        tbl_dir = TABLES_DIR

    metrics = load_metrics(m_dir)
    team = load_team_data(t_path)
    tables = load_tables(tbl_dir)

    # 2. Resolve placeholders
    resolved_md, unresolved_keys = resolve_markdown_placeholders(
        template_text, metrics, team, tables
    )
    if unresolved_keys:
        msg = f"Failed to resolve {len(unresolved_keys)} placeholder(s): {unresolved_keys}"
        raise UnresolvedPlaceholdersError(msg)

    # 3. Check every referenced image exists
    images = extract_image_references(resolved_md)
    missing_images = validate_images_exist(images, base_dir=resource_path)
    if missing_images:
        raise MissingImagesError(
            f"Failed to locate {len(missing_images)} referenced image(s): {missing_images}"
        )

    # 4. Write intermediate Markdown
    build_dir.mkdir(parents=True, exist_ok=True)
    built_md_path = build_dir / "AeroGuard_Report.md"
    built_md_path.write_text(resolved_md, encoding="utf-8")
    print(f"Wrote resolved markdown to {built_md_path} ({built_md_path.stat().st_size:,} bytes)")

    # 5. Open-check: count words and images
    stats = count_words_and_images(resolved_md)
    print("----------------------------------------------------------------------")
    print("REPORT CONTENT SUMMARY:")
    print(f"  Alphanumeric words:       {stats['words_alnum']:,}")
    print(f"  Whitespace tokens:        {stats['tokens_split']:,}")
    print(f"  Referenced figures:       {stats['images']} (all {len(images)} verified on disk)")
    print("  Unresolved placeholders:  0")
    print("----------------------------------------------------------------------")

    # 6. Convert with pypandoc to DOCX
    extra_args: list[str] = [
        "--toc",
        f"--resource-path={resource_path}",
    ]
    if not are_headings_numbered(resolved_md):
        extra_args.append("--number-sections")

    print(f"Compiling DOCX via Pandoc ({output_docx})...")
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    pypandoc.convert_file(
        str(built_md_path),
        "docx",
        format="md",
        extra_args=extra_args,
        outputfile=str(output_docx),
    )

    if not output_docx.is_file() or output_docx.stat().st_size == 0:
        raise RuntimeError(f"DOCX compilation failed: output {output_docx} is missing or empty")

    print(f"DOCX created successfully: {output_docx} ({output_docx.stat().st_size:,} bytes)")

    # 7. Try PDF via docx2pdf
    pdf_result: Path | None = None
    if try_pdf:
        pdf_result = try_convert_docx_to_pdf(output_docx, output_pdf)

    return built_md_path, output_docx, pdf_result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building the AeroGuard DOCX report.

    Args:
        argv: Command-line arguments. Defaults to sys.argv[1:].

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    parser = argparse.ArgumentParser(
        description="Compile AeroGuard report template into final DOCX (and optional PDF)."
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=TEMPLATE_PATH,
        help="Path to report template Markdown file (default: report/report_template.md)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=BUILD_DIR,
        help="Directory to save resolved markdown (default: report/build)",
    )
    parser.add_argument(
        "--output-docx",
        type=Path,
        default=OUTPUT_DOCX_PATH,
        help="Path for generated DOCX (default: report/AeroGuard_Report.docx)",
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=OUTPUT_PDF_PATH,
        help="Path for generated PDF (default: report/AeroGuard_Report.pdf)",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip docx2pdf attempt even if installed",
    )
    args = parser.parse_args(argv)

    try:
        build_report(
            template_path=args.template,
            build_dir=args.build_dir,
            output_docx=args.output_docx,
            output_pdf=args.output_pdf,
            try_pdf=not args.no_pdf,
            resource_path=ROOT,
        )
        return 0
    except Exception as exc:
        logger.exception("Report generation failed: %s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
