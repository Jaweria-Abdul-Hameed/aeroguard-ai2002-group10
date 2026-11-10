"""Download and verify the NASA C-MAPSS turbofan degradation dataset.

Fetches the 12 raw C-MAPSS text files (``FD001``–``FD004`` train, test, and RUL)
into ``data/raw/`` from public mirrors, prevents archive path traversal by
whitelisting basenames, and validates column counts, row counts, and engine counts
against ``aeroguard.config.EXPECTED_ROWS`` (matching ``docs/SPEC.md`` §4).
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aeroguard.config import DATA_RAW, EXPECTED_ROWS, RAW_COLUMNS, SUBSETS  # noqa: E402

DOWNLOAD_TIMEOUT_SECONDS = 60
MAX_ARCHIVE_DEPTH = 5
USER_AGENT = "AeroGuard-DataFetcher/1.0"

S3_ARCHIVE_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
GITHUB_BRANCH_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master",
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/main",
)


@dataclass(frozen=True)
class FileCheckResult:
    """Verification summary for a single C-MAPSS data file."""

    filename: str
    subset: str
    kind: str
    rows: int | None
    expected_rows: int
    engines: int | None
    expected_engines: int
    cols: int | None
    expected_cols: int
    status: str
    error: str = ""


def expected_filenames() -> list[str]:
    """Return the 12 required C-MAPSS text filenames derived from ``SUBSETS``.

    Returns:
        Ordered list of expected filenames (train, test, and RUL per subset).
    """
    filenames: list[str] = []
    for subset in SUBSETS:
        filenames.extend(
            [
                f"train_{subset}.txt",
                f"test_{subset}.txt",
                f"RUL_{subset}.txt",
            ]
        )
    return filenames


def _verify_single_file(
    data_dir: Path,
    subset: str,
    kind: str,
) -> FileCheckResult:
    """Validate one train, test, or RUL file against ``EXPECTED_ROWS`` and schema."""
    filename = f"{kind}_{subset}.txt"
    path = data_dir / filename
    expected_cols = 1 if kind == "RUL" else len(RAW_COLUMNS)
    if kind == "RUL":
        expected_rows = EXPECTED_ROWS[subset]["test_engines"]
        expected_engines = EXPECTED_ROWS[subset]["test_engines"]
    else:
        expected_rows = EXPECTED_ROWS[subset][kind]
        expected_engines = EXPECTED_ROWS[subset][f"{kind}_engines"]

    if not path.is_file():
        return FileCheckResult(
            filename=filename,
            subset=subset,
            kind=kind,
            rows=None,
            expected_rows=expected_rows,
            engines=None,
            expected_engines=expected_engines,
            cols=None,
            expected_cols=expected_cols,
            status="MISSING",
            error=f"File not found: {path}",
        )

    try:
        df = pd.read_csv(path, sep=r"\s+", header=None)
    except Exception as exc:
        return FileCheckResult(
            filename=filename,
            subset=subset,
            kind=kind,
            rows=None,
            expected_rows=expected_rows,
            engines=None,
            expected_engines=expected_engines,
            cols=None,
            expected_cols=expected_cols,
            status="FAIL",
            error=f"Failed to parse {filename}: {exc}",
        )

    rows, cols = df.shape
    if df.isna().any().any():
        return FileCheckResult(
            filename=filename,
            subset=subset,
            kind=kind,
            rows=rows,
            expected_rows=expected_rows,
            engines=None,
            expected_engines=expected_engines,
            cols=cols,
            expected_cols=expected_cols,
            status="FAIL",
            error=f"{filename} contains NaN values after whitespace parsing.",
        )

    if cols != expected_cols:
        return FileCheckResult(
            filename=filename,
            subset=subset,
            kind=kind,
            rows=rows,
            expected_rows=expected_rows,
            engines=None,
            expected_engines=expected_engines,
            cols=cols,
            expected_cols=expected_cols,
            status="FAIL",
            error=f"{filename}: expected {expected_cols} columns, got {cols}.",
        )

    if rows != expected_rows:
        return FileCheckResult(
            filename=filename,
            subset=subset,
            kind=kind,
            rows=rows,
            expected_rows=expected_rows,
            engines=None,
            expected_engines=expected_engines,
            cols=cols,
            expected_cols=expected_cols,
            status="FAIL",
            error=f"{filename}: expected {expected_rows} rows, got {rows}.",
        )

    if kind == "RUL":
        engines = rows
    else:
        engine_series = df[0]
        if not pd.api.types.is_integer_dtype(engine_series):
            return FileCheckResult(
                filename=filename,
                subset=subset,
                kind=kind,
                rows=rows,
                expected_rows=expected_rows,
                engines=None,
                expected_engines=expected_engines,
                cols=cols,
                expected_cols=expected_cols,
                status="FAIL",
                error=f"{filename}: engine_id column is not integer typed.",
            )
        engines = int(engine_series.nunique())
        if engines != expected_engines:
            return FileCheckResult(
                filename=filename,
                subset=subset,
                kind=kind,
                rows=rows,
                expected_rows=expected_rows,
                engines=engines,
                expected_engines=expected_engines,
                cols=cols,
                expected_cols=expected_cols,
                status="FAIL",
                error=f"{filename}: expected {expected_engines} engines, got {engines}.",
            )
        expected_ids = set(range(1, expected_engines + 1))
        actual_ids = {int(val) for val in engine_series.unique()}
        if actual_ids != expected_ids:
            return FileCheckResult(
                filename=filename,
                subset=subset,
                kind=kind,
                rows=rows,
                expected_rows=expected_rows,
                engines=engines,
                expected_engines=expected_engines,
                cols=cols,
                expected_cols=expected_cols,
                status="FAIL",
                error=f"{filename}: engine_id set does not match 1..{expected_engines}.",
            )

    return FileCheckResult(
        filename=filename,
        subset=subset,
        kind=kind,
        rows=rows,
        expected_rows=expected_rows,
        engines=engines,
        expected_engines=expected_engines,
        cols=cols,
        expected_cols=expected_cols,
        status="OK",
    )


def verify_dataset(data_dir: Path = DATA_RAW) -> tuple[bool, list[FileCheckResult]]:
    """Verify all 12 C-MAPSS files in ``data_dir`` against ``SPEC.md`` §4.

    Args:
        data_dir: Directory containing the raw C-MAPSS ``.txt`` files.

    Returns:
        Tuple of ``(all_ok, results)`` where ``all_ok`` is ``True`` only if all
        12 files exist and match expected columns, row counts, and engine counts.
    """
    results: list[FileCheckResult] = []
    for subset in SUBSETS:
        for kind in ("train", "test", "RUL"):
            results.append(_verify_single_file(data_dir, subset, kind))
    all_ok = all(item.status == "OK" for item in results)
    return all_ok, results


def print_verification_table(results: list[FileCheckResult]) -> None:
    """Print a formatted verification table for the 12 C-MAPSS files.

    Args:
        results: Per-file verification records returned by :func:`verify_dataset`.
    """
    header = (
        f"{'File':<16} {'Subset':<6} {'Rows':>8} {'ExpRows':>8} "
        f"{'Engines':>8} {'ExpEng':>8} {'Cols':>5} {'Status':<7}"
    )
    print(header)
    print("-" * len(header))
    for item in results:
        rows_str = str(item.rows) if item.rows is not None else "-"
        eng_str = str(item.engines) if item.engines is not None else "-"
        cols_str = str(item.cols) if item.cols is not None else "-"
        print(
            f"{item.filename:<16} {item.subset:<6} {rows_str:>8} {item.expected_rows:>8} "
            f"{eng_str:>8} {item.expected_engines:>8} {cols_str:>5} {item.status:<7}"
        )


def _fetch_bytes(url: str, timeout: int = DOWNLOAD_TIMEOUT_SECONDS) -> bytes:
    """Download URL content into memory with a bounded timeout."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _extract_whitelisted_from_zip(
    archive_bytes: bytes,
    allowed_names: set[str],
    dest_dir: Path,
    depth: int = 0,
) -> list[str]:
    """Recursively extract only whitelisted filenames by basename from a zip archive.

    Never joins archive member paths directly onto ``dest_dir``, preventing path
    traversal vulnerabilities.
    """
    if depth > MAX_ARCHIVE_DEPTH:
        return []

    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            posix_path = PurePosixPath(info.filename.replace("\\", "/"))
            if "__MACOSX" in posix_path.parts:
                continue
            basename = posix_path.name
            if not basename or basename in {".", ".."} or basename.startswith("._"):
                continue

            if basename.lower().endswith(".zip"):
                nested_bytes = archive.read(info)
                extracted.extend(
                    _extract_whitelisted_from_zip(
                        nested_bytes,
                        allowed_names=allowed_names,
                        dest_dir=dest_dir,
                        depth=depth + 1,
                    )
                )
            elif basename in allowed_names:
                dest_path = dest_dir / basename
                dest_path.write_bytes(archive.read(info))
                extracted.append(basename)
            elif basename.lower() == "readme.txt":
                dest_path = dest_dir / "readme.txt"
                dest_path.write_bytes(archive.read(info))
                extracted.append("readme.txt")

    return extracted


def _promote_verified_files(staging_dir: Path, data_dir: Path) -> None:
    """Copy verified dataset files (and optional readme.txt) into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename in expected_filenames():
        shutil.copy2(staging_dir / filename, data_dir / filename)
    readme_src = staging_dir / "readme.txt"
    if readme_src.is_file():
        shutil.copy2(readme_src, data_dir / "readme.txt")


def _try_s3_source(downloads_dir: Path, data_dir: Path) -> bool:
    """Attempt to download, extract, verify, and install the dataset from S3."""
    print(f"Trying source (a): {S3_ARCHIVE_URL}")
    archive_path = downloads_dir / "cmapss_s3.zip"
    staging_dir = downloads_dir / "staging_s3"
    shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        payload = _fetch_bytes(S3_ARCHIVE_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        archive_path.write_bytes(payload)
        allowed = set(expected_filenames())
        _extract_whitelisted_from_zip(payload, allowed_names=allowed, dest_dir=staging_dir)
    except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError) as exc:
        print(f"Source (a) failed: {exc}")
        return False

    ok, results = verify_dataset(staging_dir)
    if not ok:
        errors = [item.error for item in results if item.error]
        print(f"Source (a) verification failed: {'; '.join(errors[:3])}")
        return False

    _promote_verified_files(staging_dir, data_dir)
    print(f"Source (a) succeeded: {S3_ARCHIVE_URL}")
    return True


def _try_github_mirror(downloads_dir: Path, data_dir: Path) -> bool:
    """Attempt to download and verify the 12 raw files from GitHub mirror branches."""
    for branch_idx, base_url in enumerate(GITHUB_BRANCH_URLS):
        branch_name = base_url.rsplit("/", maxsplit=1)[-1]
        print(f"Trying source (b) [{branch_name}]: {base_url}")
        staging_dir = downloads_dir / f"staging_github_{branch_name}"
        shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        failed = False
        for filename in expected_filenames():
            file_url = f"{base_url}/{filename}"
            try:
                content = _fetch_bytes(file_url, timeout=DOWNLOAD_TIMEOUT_SECONDS)
                (staging_dir / filename).write_bytes(content)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"Source (b) [{branch_name}] failed on {filename}: {exc}")
                failed = True
                break

        if failed:
            continue

        for readme_name in ("readme.txt", "README.txt"):
            try:
                readme_bytes = _fetch_bytes(
                    f"{base_url}/{readme_name}",
                    timeout=DOWNLOAD_TIMEOUT_SECONDS,
                )
                (staging_dir / "readme.txt").write_bytes(readme_bytes)
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                continue

        ok, results = verify_dataset(staging_dir)
        if ok:
            _promote_verified_files(staging_dir, data_dir)
            print(f"Source (b) [{branch_name}] succeeded (attempt {branch_idx + 1}): {base_url}")
            return True

        errors = [item.error for item in results if item.error]
        print(f"Source (b) [{branch_name}] verification failed: {'; '.join(errors[:3])}")

    return False


def _print_manual_instructions(data_dir: Path) -> None:
    """Print fallback manual download instructions when all automated mirrors fail."""
    print(
        "\nERROR: Unable to download and verify the C-MAPSS dataset automatically.\n"
        "Manual recovery steps:\n"
        "  1. Download the dataset from Kaggle (`behrad3d/nasa-cmaps`) or the NASA\n"
        "     Prognostics Data Repository portal.\n"
        f"  2. Place all 12 .txt files in: {data_dir}\n"
        "  3. Re-run: .\\.venv\\Scripts\\python.exe scripts\\download_data.py --verify-only",
        file=sys.stderr,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for dataset download and verification.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Download and verify the 12 NASA C-MAPSS dataset files."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download all files even if they already exist and pass verification.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files in data/raw/ without downloading.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dataset verification and, when required, download from mirrors.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` if all 12 files verify, ``1`` otherwise).
    """
    args = build_arg_parser().parse_args(argv)
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        ok, results = verify_dataset(DATA_RAW)
        print_verification_table(results)
        if ok:
            print("DATA OK")
            return 0
        for item in results:
            if item.error:
                print(f"ERROR: {item.error}", file=sys.stderr)
        return 1

    if not args.force:
        ok, results = verify_dataset(DATA_RAW)
        if ok:
            print_verification_table(results)
            print("DATA OK")
            return 0

    downloads_dir = DATA_RAW / "_downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    downloaded = _try_s3_source(downloads_dir, DATA_RAW) or _try_github_mirror(
        downloads_dir, DATA_RAW
    )
    if not downloaded:
        _print_manual_instructions(DATA_RAW)
        return 1

    ok, results = verify_dataset(DATA_RAW)
    print_verification_table(results)
    if ok:
        print("DATA OK")
        return 0

    for item in results:
        if item.error:
            print(f"ERROR: {item.error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
