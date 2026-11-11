# T035 build report · round 1

## Files changed
- `scripts/make_samples.py`: CLI and helper script generating 6 representative C-MAPSS sample CSV datasets for the upload flow, live demonstrations, and automated test suites:
  - `sample_healthy_engine.csv`: Holdout engine 7 (val split), first 60 cycles (`SAFE TO FLY`).
  - `sample_degrading_engine.csv`: Test engine 40 (true last RUL = 28 in [16, 40]), all 133 cycles (`PLAN SOON`).
  - `sample_near_failure_engine.csv`: Holdout engine 12 (val split, full run-to-failure 170 cycles, `PULL NOW`).
  - `sample_short_sequence.csv`: Holdout engine 15 (calib split), first 12 cycles (< 30 cycles, replicate-padded, `SAFE TO FLY`).
  - `sample_fleet_5_engines.csv`: 5 test engines (1, 2, 3, 20, 40; 523 cycles) spanning all three maintenance actions (`SAFE TO FLY`: 3, `PLAN SOON`: 1, `PULL NOW`: 1).
  - `sample_malformed.csv`: Negative test sample (missing `sensor_11` column and non-numeric value in `sensor_2`).
  - Evaluates all samples through `validate_upload` and `AeroGuardPredictor.from_artifacts("fd001")` at R = 5.0, dynamically generating comprehensive schema and outcome documentation in `data/sample/README.md`.
- `data/sample/README.md`: Comprehensive documentation detailing the 26 raw C-MAPSS column schema, ingestion constraints, file inventory table, and per-sample validation status and model inference outcomes at R = 5.0.
- `data/sample/sample_healthy_engine.csv`: 60 rows, 26 raw columns.
- `data/sample/sample_degrading_engine.csv`: 133 rows, 26 raw columns.
- `data/sample/sample_near_failure_engine.csv`: 170 rows, 26 raw columns.
- `data/sample/sample_short_sequence.csv`: 12 rows, 26 raw columns.
- `data/sample/sample_fleet_5_engines.csv`: 523 rows, 26 raw columns across 5 engines.
- `data/sample/sample_malformed.csv`: 31 rows, 25 columns.
- `tests/test_samples.py`: 8 unit and integration tests verifying sample file persistence, raw column schemas, validation outputs (5 valid with 1 warning on short sequence, 1 invalid on malformed), CPU inference predictions, and action thresholds.

## Acceptance criteria (each: met / not met + evidence)
- [x] 6 files; malformed file produces errors, others validate; README documents actual outcomes: met.
  - All 6 CSV sample files created in `data/sample/` with expected row and column counts.
  - `sample_malformed.csv` fails `validate_upload` with `is_valid == False` and error `'Missing required column(s): sensor_11.'`. Restoring `sensor_11` triggers the secondary error for `'sensor_2'`.
  - The other 5 sample files pass `validate_upload` (`is_valid == True`). `sample_short_sequence.csv` issues the expected replicate-padding warning without validation errors.
  - `data/sample/README.md` documents schema, purpose, and actual run outcomes (decision RUL, median RUL, 80% intervals, operational actions).
  - All 8 unit tests in `tests/test_samples.py` pass; full test suite passes with 185 tests; `ruff check .` clean.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts\make_samples.py` (Task Verify 1) → 0 → `Done. All sample datasets generated and verified successfully.`
- `Get-ChildItem data\sample | Select-Object Name, Length` (Task Verify 2) → 0 → 8 entries listed (6 CSVs + README.md + .gitkeep).
- `.\.venv\Scripts\python.exe -m pytest tests\test_samples.py -q` → 0 → `8 passed in 3.74s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `185 passed in 37.49s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Sample datasets in `data/sample/` are ready for Streamlit UI upload flows (T036, T037, T038):
  - `sample_healthy_engine.csv` demonstrates `SAFE TO FLY` (decision RUL 97.45 at R=5).
  - `sample_degrading_engine.csv` demonstrates `PLAN SOON` (decision RUL 21.57 at R=5).
  - `sample_near_failure_engine.csv` demonstrates `PULL NOW` (decision RUL 0.00 at R=5).
  - `sample_short_sequence.csv` demonstrates replicate-padding warning handling.
  - `sample_fleet_5_engines.csv` demonstrates fleet table and metric cards with all 3 actions represented.
  - `sample_malformed.csv` demonstrates schema error display with `st.error`.
