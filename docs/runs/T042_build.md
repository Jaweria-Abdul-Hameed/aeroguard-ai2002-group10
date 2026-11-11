# T042 build report · round 1

## Files changed
- `aeroguard/inference.py`: Hardened `validate_upload` against empty/header-only DataFrames, added 5 MB memory ceiling check, and introduced detection for wrong delimiters (semicolon, tab, pipe) parsed as single composite columns.
- `aeroguard/ui/inspector.py`: Added pure upload handling function `handle_uploaded_dataframe` supporting `pd.DataFrame`, `UploadedFile`, `bytes`, `str`, and stream buffers with 5 MB size validation, CSV parsing error trapping, and delimiter detection; integrated into `render()`.
- `aeroguard/ui/fleet.py`: Integrated `handle_uploaded_dataframe` to standardize upload validation across both tabs.
- `tests/test_upload_cases.py`: Created test suite covering all 6 sample files in `data/sample/` (asserting documented outcomes from `data/sample/README.md`), in-memory edge cases (empty file, header-only, 1 row, > 5 MB, wrong delimiter, duplicate cycles, multiple engines, < 30 cycles), and direct unit tests for `handle_uploaded_dataframe`.

## Acceptance criteria (each: met / not met + evidence)
- [x] All edge cases produce readable messages, no tracebacks; tests pass: MET.
  - Evidence: `tests/test_upload_cases.py` defines 16 tests covering empty file, only header, 1 row, > 5 MB payload, wrong delimiter (`;`, `\t`), duplicate/descending cycles, multi-engine uploads, short sequences (< 30 cycles), and varied upload stream types. All 16 tests pass with 0 errors and zero unhandled tracebacks.
- [x] Every sample file behaves as documented in `data/sample/README.md`: MET.
  - Evidence: `sample_healthy_engine.csv` predicts `SAFE TO FLY` (decision RUL 97.45 cyc), `sample_degrading_engine.csv` predicts `PLAN SOON` (decision RUL 21.57 cyc), `sample_near_failure_engine.csv` predicts `PULL NOW` (decision RUL 0.00 cyc), `sample_short_sequence.csv` issues replicate-padding warning and predicts `SAFE TO FLY` (decision RUL 108.92 cyc), `sample_fleet_5_engines.csv` yields fleet breakdown `{SAFE TO FLY: 3, PULL NOW: 1, PLAN SOON: 1}`, and `sample_malformed.csv` fails validation with missing `sensor_11` error.
- [x] Pure function `aeroguard/ui/inspector.py::handle_uploaded_dataframe` implemented and tested: MET.
  - Evidence: `handle_uploaded_dataframe` encapsulates size checks, CSV syntax parsing, delimiter checks, and schema validation. Tested across DataFrames, raw bytes, strings, `BytesIO`, `StringIO`, `None`, and malformed payloads.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T042` → 0 → Retrieved T042 task specification.
- `.\.venv\Scripts\python.exe -m ruff check aeroguard/` → 0 → All checks passed!
- `.\.venv\Scripts\python.exe -m pytest tests/test_app.py -q` → 0 → 15 passed in 19.68s
- `.\.venv\Scripts\python.exe -m pytest tests\test_upload_cases.py -q` (Task Verify command) → 0 → 16 passed in 4.53s
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → All checks passed!
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → 219 passed in 54.21s
- `git status --short` → 0 → clean diff with expected files modified and test added.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- Standardized CSV upload handling in `aeroguard/ui/fleet.py` to reuse `handle_uploaded_dataframe` from `aeroguard/ui/inspector.py`, ensuring consistent size limits (5 MB) and delimiter detection across both application tabs.

## Notes for next agent
- The upload pipeline is fully hardened and tested. All 6 sample datasets produce exact matches to `data/sample/README.md`.
- Next task T043 is "End-to-end integration & viva demo rehearsal". All 4 app tabs and test suites are green and ready for end-to-end rehearsal.
