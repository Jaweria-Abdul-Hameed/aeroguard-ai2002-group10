"""Build and verify the AeroGuard final submission ZIP archive.

Creates the self-contained course submission archive (AeroGuard_Group<GroupID>.zip)
according to the whitelist specifications in task T058, AI_Project_Statement.md,
and AGENTS.md §12. Verifies the archive by extracting to a temporary folder
outside the repository, running the complete pytest suite, and performing an AppTest
smoke check.

Output:
  - dist/AeroGuard_Group<GroupID>.zip
  - dist/CONTENTS.txt
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import ROOT  # noqa: E402

logger = logging.getLogger(__name__)

MAX_ZIP_BYTES: int = 200 * 1024 * 1024  # 200 MB maximum threshold
DEFAULT_TEAM_FILE: Path = ROOT / "docs" / "TEAM.md"
DEFAULT_OUTPUT_DIR: Path = ROOT / "dist"


def get_group_id(team_file: Path | None = None) -> str:
    """Parse Group ID from docs/TEAM.md.

    Args:
        team_file: Path to TEAM.md. Defaults to ROOT / "docs" / "TEAM.md".

    Returns:
        Group identifier string (e.g., '10').

    Raises:
        FileNotFoundError: If team_file does not exist.
        ValueError: If Group ID field cannot be parsed.
    """
    path = team_file or DEFAULT_TEAM_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Team metadata file not found at: {path}")

    content = path.read_text(encoding="utf-8")
    match = re.search(r"\|\s*Group\s*ID\s*\|\s*([^|]+)\|\s*", content, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not find '| Group ID | <value> |' in {path}")

    group_id = match.group(1).strip()
    if not group_id or group_id.startswith("TODO"):
        raise ValueError(f"Invalid or unfilled Group ID in {path}: '{group_id}'")

    return group_id


def is_whitelisted_file(rel_path: str, root_path: Path) -> bool:
    """Determine whether a file matches the T058 submission whitelist.

    Whitelist items:
      - aeroguard/ (all Python packages & modules)
      - app.py
      - .streamlit/config.toml
      - scripts/ (all pipeline and utility scripts)
      - tests/ (all test suites and fixtures)
      - requirements*.txt
      - packages.txt
      - .gitignore
      - pyproject.toml
      - README.md
      - data/raw/*.txt (raw CMAPSS data files & readme.txt)
      - data/raw/DATA_SOURCE.md
      - data/processed/ (splits JSON files)
      - data/sample/ (sample CSVs & sample README)
      - notebooks/*.ipynb (executed evaluation notebook)
      - video/*.mp4 (exhibition videos)
      - models/ (trained model checkpoints, scalers, metadata)
      - reports/ (figures, metrics, screenshots, tables)
      - report/AeroGuard_Report.docx (+ .pdf)
      - report/report_template.md
      - report/build_report.py
      - slides/AeroGuard_Slides.pptx (+ .pdf)
      - slides/build_slides.py
      - docs/*.md (all core markdown documentation, excluding docs/runs and docs/FINAL_HANDOFF.md)

    Excluded:
      - .venv, caches (__pycache__, .pytest_cache, *.pyc, *.pyo, .coverage)
      - .git, dist, report/build, data/raw/_downloads
      - Course statement file (AI_Project_Statement.md)
      - Internal task/agent meta (AGENTS, CLAUDE, GEMINI, tasklist, proposal)
      - docs/runs/ (agent run logs per AGENTS.md §12)
      - docs/FINAL_HANDOFF.md (handoff document external to submission archive)

    Args:
        rel_path: Forward-slash normalized relative path string.
        root_path: Absolute repository root Path.

    Returns:
        True if the file should be included in the submission archive.
    """
    full_path = root_path / rel_path
    if not full_path.is_file():
        return False

    parts = rel_path.split("/")

    # Explicit directory and cache exclusions
    if any(p in {".venv", "__pycache__", ".pytest_cache", ".git", "dist"} for p in parts):
        return False
    if rel_path.startswith("report/build/") or rel_path == "report/build":
        return False
    if rel_path.startswith("data/raw/_downloads/") or rel_path == "data/raw/_downloads":
        return False
    if rel_path.startswith("docs/runs/") or rel_path == "docs/runs":
        return False

    # Exclude bytecode, coverage, lock/temporary files
    if any(rel_path.endswith(ext) for ext in (".pyc", ".pyo", ".coverage", ".tmp")):
        return False
    if parts[-1].startswith("~$"):  # Word/PowerPoint lock files
        return False

    # Exclude internal orchestrator/agent files & course statement
    if rel_path in {
        "AI_Project_Statement.md",
        "Our-idea-AeroGuard.md",
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "tasklist.md",
        ".coverage",
        "docs/FINAL_HANDOFF.md",
    }:
        return False

    # Positive whitelist matching
    if rel_path.startswith("aeroguard/"):
        return True
    if rel_path == "app.py":
        return True
    if rel_path == ".streamlit/config.toml":
        return True
    if rel_path.startswith("scripts/"):
        return True
    if rel_path.startswith("tests/"):
        return True
    if rel_path.startswith("requirements") and rel_path.endswith(".txt"):
        return True
    if rel_path in {"packages.txt", "pyproject.toml", "README.md", ".gitignore"}:
        return True
    if rel_path.startswith("data/raw/") and (
        rel_path.endswith(".txt") or rel_path == "data/raw/DATA_SOURCE.md"
    ):
        return True
    if rel_path.startswith("data/processed/"):
        return True
    if rel_path.startswith("data/sample/"):
        return True
    if rel_path.startswith("notebooks/") and rel_path.endswith(".ipynb"):
        return True
    if rel_path.startswith("video/") and rel_path.endswith(".mp4"):
        return True
    if rel_path.startswith("models/"):
        return True
    if rel_path.startswith("reports/"):
        return True
    if rel_path in {
        "report/AeroGuard_Report.docx",
        "report/AeroGuard_Report.pdf",
        "report/report_template.md",
        "report/build_report.py",
    }:
        return True
    if rel_path in {
        "slides/AeroGuard_Slides.pptx",
        "slides/AeroGuard_Slides.pdf",
        "slides/build_slides.py",
    }:
        return True
    if rel_path.startswith("docs/") and rel_path.endswith(".md"):
        return True

    return False


def collect_submission_files(root_path: Path = ROOT) -> list[tuple[Path, str]]:
    """Scan the repository and collect all files matching the submission whitelist.

    Args:
        root_path: Repository root directory path. Defaults to ROOT.

    Returns:
        Sorted list of tuples: (absolute_source_path, relative_archive_name).
    """
    entries: list[tuple[Path, str]] = []

    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        rel_str = path.relative_to(root_path).as_posix()
        if is_whitelisted_file(rel_str, root_path):
            entries.append((path, rel_str))

    return entries


def create_submission_zip(
    output_zip: Path,
    files: list[tuple[Path, str]],
) -> tuple[int, int, int]:
    """Create a compressed submission ZIP archive containing the provided files.

    Args:
        output_zip: Destination ZIP file path.
        files: List of (source_path, arcname) tuples to include.

    Returns:
        Tuple of (file_count, uncompressed_bytes, compressed_bytes).
    """
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    uncompressed_total = sum(p.stat().st_size for p, _ in files)

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arcname in files:
            zf.write(src_path, arcname=arcname)

    compressed_total = output_zip.stat().st_size
    return len(files), uncompressed_total, compressed_total


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hexadecimal hash of a file.

    Args:
        path: Path to target file.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def write_contents_file(
    contents_txt_path: Path,
    zip_path: Path,
    files: list[tuple[Path, str]],
    uncompressed_size: int,
    compressed_size: int,
) -> None:
    """Write detailed inventory of archive contents to CONTENTS.txt.

    Args:
        contents_txt_path: Path where CONTENTS.txt should be written.
        zip_path: Path to the generated ZIP archive.
        files: List of (source_path, arcname) tuples.
        uncompressed_size: Total uncompressed size in bytes.
        compressed_size: Archive compressed size in bytes.
    """
    contents_txt_path.parent.mkdir(parents=True, exist_ok=True)
    sha256 = compute_file_sha256(zip_path)
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    uncomp_mb = uncompressed_size / (1024 * 1024)
    comp_mb = compressed_size / (1024 * 1024)
    comp_ratio = compressed_size / max(1, uncompressed_size) * 100

    lines = [
        "=" * 80,
        "AEROGUARD FINAL SUBMISSION ARCHIVE INVENTORY",
        "=" * 80,
        f"Archive Name:       {zip_path.name}",
        f"Generated:          {timestamp}",
        f"File Count:         {len(files)} files",
        f"Uncompressed Size:  {uncompressed_size:,} bytes ({uncomp_mb:.2f} MB)",
        f"Compressed Size:    {compressed_size:,} bytes ({comp_mb:.2f} MB)",
        f"Compression Ratio:  {comp_ratio:.1f}%",
        f"Archive SHA-256:    {sha256}",
        "=" * 80,
        f"{'ARCHIVE PATH':<65} {'BYTES':>12}",
        "-" * 80,
    ]

    for src_path, arcname in files:
        size = src_path.stat().st_size
        lines.append(f"{arcname:<65} {size:>12,}")

    lines.append("=" * 80)
    contents_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_submission_archive(
    zip_path: Path,
    python_exe: Path | None = None,
) -> tuple[int, str, str]:
    """Verify submission archive by extracting to a temporary folder and running tests.

    Extracts archive to an isolated temporary directory outside the repository,
    runs the complete pytest suite, and runs an AppTest smoke check.

    Args:
        zip_path: Path to the submission ZIP archive.
        python_exe: Python executable path. Defaults to sys.executable.

    Returns:
        Tuple of (pytest_exit_code, pytest_summary, apptest_summary).

    Raises:
        FileNotFoundError: If zip_path does not exist.
        RuntimeError: If pytest or AppTest smoke run fails.
    """
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    py_exe = str(python_exe or sys.executable)
    temp_dir = Path(tempfile.mkdtemp(prefix="aeroguard_sub_verify_"))

    try:
        logger.info(f"Extracting archive {zip_path.name} to {temp_dir}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(temp_dir)

        # 1. Run pytest in extracted directory
        logger.info(f"Running pytest test suite in {temp_dir}...")
        pytest_proc = subprocess.run(
            [py_exe, "-m", "pytest", "-q"],
            cwd=str(temp_dir),
            capture_output=True,
            text=True,
        )
        pytest_out = pytest_proc.stdout.strip()
        pytest_err = pytest_proc.stderr.strip()
        pytest_lines = [line for line in pytest_out.splitlines() if line.strip()]
        pytest_summary = pytest_lines[-1] if pytest_lines else "No output"

        if pytest_proc.returncode != 0:
            tail_lines = "\n".join(pytest_lines[-10:])
            msg = (
                f"pytest in extracted folder failed with exit code {pytest_proc.returncode}.\n"
                f"Summary: {pytest_summary}\n"
                f"Stdout tail:\n{tail_lines}\n"
                f"Stderr:\n{pytest_err}"
            )
            raise RuntimeError(msg)

        # 2. Run AppTest smoke check in extracted directory
        logger.info("Running Streamlit AppTest smoke check in extracted directory...")
        apptest_code = (
            "from streamlit.testing.v1 import AppTest\n"
            "at = AppTest.from_file('app.py', default_timeout=120).run()\n"
            "assert not at.exception, f'AppTest exception: {at.exception}'\n"
            "assert len(at.tabs) == 4, f'Expected 4 tabs, found {len(at.tabs)}'\n"
            "print(f'AppTest passed: {len(at.tabs)} tabs, 0 exceptions')"
        )
        apptest_proc = subprocess.run(
            [py_exe, "-c", apptest_code],
            cwd=str(temp_dir),
            capture_output=True,
            text=True,
        )
        apptest_out = apptest_proc.stdout.strip()
        apptest_err = apptest_proc.stderr.strip()

        if apptest_proc.returncode != 0:
            msg = (
                f"AppTest smoke check failed with exit code {apptest_proc.returncode}.\n"
                f"Stdout: {apptest_out}\n"
                f"Stderr: {apptest_err}"
            )
            raise RuntimeError(msg)

        apptest_summary = apptest_out.splitlines()[-1] if apptest_out else "AppTest smoke clean"
        return pytest_proc.returncode, pytest_summary, apptest_summary

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def build_submission(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    team_file: Path = DEFAULT_TEAM_FILE,
    skip_verify: bool = False,
    python_exe: Path | None = None,
) -> tuple[Path, Path, int, int]:
    """Execute complete submission packaging and verification workflow.

    Args:
        output_dir: Directory where ZIP and CONTENTS.txt will be saved.
        team_file: Path to docs/TEAM.md.
        skip_verify: If True, skip post-build extraction & test verification.
        python_exe: Python executable to use for verification.

    Returns:
        Tuple of (zip_path, contents_txt_path, uncompressed_size, compressed_size).

    Raises:
        ValueError: If ZIP size exceeds MAX_ZIP_BYTES.
        RuntimeError: If verification checks fail.
    """
    group_id = get_group_id(team_file)
    zip_name = f"AeroGuard_Group{group_id}.zip"
    output_zip = output_dir / zip_name
    contents_txt = output_dir / "CONTENTS.txt"

    logger.info(f"Packaging submission for Group {group_id} -> {output_zip}...")
    files = collect_submission_files(ROOT)
    logger.info(f"Collected {len(files)} whitelisted files.")

    count, uncompressed_size, compressed_size = create_submission_zip(output_zip, files)
    logger.info(
        f"Archive created: {count} files, "
        f"{uncompressed_size / (1024 * 1024):.2f} MB uncompressed, "
        f"{compressed_size / (1024 * 1024):.2f} MB compressed."
    )

    # Size limit check (< 200 MB)
    if compressed_size >= MAX_ZIP_BYTES:
        raise ValueError(
            f"Submission ZIP size ({compressed_size:,} bytes, "
            f"{compressed_size / (1024 * 1024):.2f} MB) exceeds maximum allowed limit of "
            f"{MAX_ZIP_BYTES / (1024 * 1024):.0f} MB."
        )

    # Write CONTENTS.txt
    write_contents_file(contents_txt, output_zip, files, uncompressed_size, compressed_size)
    logger.info(f"Saved contents listing to {contents_txt}")

    # Run extraction and test verification
    if not skip_verify:
        logger.info("Verifying archive in isolated environment...")
        _, pytest_sum, apptest_sum = verify_submission_archive(output_zip, python_exe=python_exe)
        logger.info(f"Verification successful: {pytest_sum} | {apptest_sum}")
    else:
        logger.info("Verification skipped (--skip-verify).")

    return output_zip, contents_txt, uncompressed_size, compressed_size


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for scripts/make_submission.py."""
    parser = argparse.ArgumentParser(
        description="Build and verify AeroGuard course submission ZIP."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Target output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--team-file",
        type=Path,
        default=DEFAULT_TEAM_FILE,
        help=f"Path to TEAM.md (default: {DEFAULT_TEAM_FILE})",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip extraction and test verification step.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        zip_path, contents_path, _uncomp, compressed = build_submission(
            output_dir=args.output_dir,
            team_file=args.team_file,
            skip_verify=args.skip_verify,
        )
        comp_mb = compressed / (1024 * 1024)
        print("=" * 80)
        print("SUBMISSION BUILD AND VERIFICATION COMPLETE")
        print(f"Archive:       {zip_path} ({compressed:,} bytes, {comp_mb:.2f} MB)")
        print(f"Contents file: {contents_path}")
        print(f"Size limit:    < 200 MB (PASS: {comp_mb:.2f} MB)")
        print("=" * 80)
        return 0
    except Exception as exc:
        logger.error(f"Submission build failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
