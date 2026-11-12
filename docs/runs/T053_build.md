# T053 build report · round 1

## Files changed
- `report/build_report.py`: created report compiler CLI and library module (`build_report`, `resolve_markdown_placeholders`, `resolve_placeholder_value`, `load_metrics`, `load_team_data`, `load_tables`, `format_metric_value`, `extract_image_references`, `validate_images_exist`, `are_headings_numbered`, `count_words_and_images`, `try_convert_docx_to_pdf`).
- `tests/test_build_report.py`: created 13 unit tests covering default/int/pct/f3 formatters, metric traversal, team metadata, markdown table embedding, missing key exception handling, image reference validation, heading numbering detection, word/token counting, and toy end-to-end DOCX build with zip packaging verification.
- `report/build/AeroGuard_Report.md`: generated resolved intermediate Markdown (73,837 bytes, 0 unresolved placeholders).
- `report/AeroGuard_Report.docx`: compiled final Word document (8,493,109 bytes) with TOC, 39 embedded figures, and 5 markdown tables.

## Acceptance criteria (each: met / not met + evidence)
- [x] **DOCX produced with TOC, figures and tables:** **met**
  - `report/AeroGuard_Report.docx` exists and is 8,493,109 bytes (8.49 MB, below the 50 MB threshold).
  - Validated via `zipfile`: contains `word/document.xml`, TOC field definitions (`w:sdt`), and all 39 embedded figures in `word/media/` (`rId1.png` through `rId39.png`).
  - All 5 pre-rendered markdown tables (`model_comparison_fd001`, `cnn_seeds_fd001`, `interval_comparison_fd001`, `decision_fd001`, `policy_fd001`) are inserted and formatted.
- [x] **Zero unresolved placeholders:** **met**
  - All 267 template placeholders (178 unique) resolved with 0 missing keys.
  - Intermediate markdown `report/build/AeroGuard_Report.md` has 0 unresolved `{{...}}` expressions.
  - Resolver raises `UnresolvedPlaceholdersError` listing missing keys if any are unresolvable (verified by `tests/test_build_report.py`).
- [x] **Tests pass:** **met**
  - Full test suite: `245 passed in 56.07s` (including 13 new unit tests in `tests/test_build_report.py`).
  - Linter: `ruff check .` ("All checks passed!").
  - Formatter: `ruff format --check .` ("81 files already formatted").
- [x] **Open-check: count words and images in the built Markdown and print them:** **met**
  - Alphanumeric words: 10,614
  - Whitespace tokens: 9,969
  - Referenced figures: 39 (all 39 verified present on disk)
  - Unresolved placeholders: 0

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T053` → `0` → Displayed task T053 steps and verification commands.
- `.\.venv\Scripts\python.exe report\build_report.py` (Verify) → `0` → Compiled `report/build/AeroGuard_Report.md` (73,837 bytes) and `report/AeroGuard_Report.docx` (8,493,109 bytes), 0 unresolved placeholders, 39 images verified, printed Word/token stats and PDF export instructions.
- `Get-Item report\AeroGuard_Report.docx | Select-Object Name, Length` (Verify) → `0` → `AeroGuard_Report.docx 8493109`.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_build_report.py` → `0` → `13 passed in 0.27s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `245 passed in 56.07s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `81 files already formatted`.
- `Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit|chromium|chrome|pytest' }` → `0` → 0 lingering background processes.

## Decisions/deviations (also in DECISIONS.md)
None. Implemented strictly to `docs/SPEC.md` and task instructions: Pandoc invoked with `--toc`, `--resource-path=.`, omitting `--number-sections` because markdown headings are already explicitly numbered. `docx2pdf` gracefully attempts conversion and falls back to clear manual export instructions when Word/docx2pdf is unavailable.

## Fixes to earlier work
None.

## Notes for next agent
- Task T054 (`slides/build_slides.py`) can read metrics from `reports/metrics/summary.json` and figures from `reports/figures/` and `reports/screenshots/`.
- `report/AeroGuard_Report.docx` is ready in `report/` and contains the full university project report with all embedded figures and tables.
