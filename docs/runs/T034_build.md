# T034 build report · round 1

## Files changed
- `aeroguard/inference.py`: Implemented unified inference layer and high-level prediction API matching SPEC §13 and §14:
  - `AeroGuardPredictor`: Core predictor class loading trained Quantile 1D-CNN (CPU mode), LightGBM booster, cached `shap.TreeExplainer`, calibration parameters, and feature scalers (single-condition standard scaler or per-regime estimators). Implements `predict_engine`, `decide`, `predict_fleet`, and `explain_window`.
  - `available_tags`: Scans `models/` directory and returns tag identifiers whose artifacts are completely present (`['fd001', 'fd002_regime']`).
  - `load_demo_fleet`: Loads test or holdout trajectories along with per-cycle ground truth (`rul`, `rul_raw`).
  - `validate_upload`: Validates uploaded CSV DataFrames against C-MAPSS schema (header normalisation, required columns, numeric coercion, positive strictly increasing integer cycles, max 500 engines) and issues replicate-padding warnings for short engines (< 30 cycles).
  - `ValidationMessages`: Specialized `list[str]` subclass exposing `.errors`, `.warnings`, and `.is_valid` properties.
- `tests/test_inference.py`: Comprehensive test suite containing 17 unit and behavioral tests covering tag discovery, offline prediction reproduction (< 0.01 cycles diff across all 100 test engines), Bayes-optimal decision rule equivalence at R=1 (`decision_rul == q50`), operational action thresholds, fleet prediction performance (< 3 s) and sorting, window explainability attribution dictionaries, demo fleet loading, and upload schema error/warning handling.

## Acceptance criteria (each: met / not met + evidence)
- [x] Tests pass; `predict_fleet` for 100 engines runs in < 3 s: met.
  - `tests/test_inference.py` passed all 17 tests in 5.20s.
  - `predict_fleet` executed on all 100 engines of test FD001 in 0.08 s (far below 3.0 s requirement).
  - Offline quantile predictions in `reports/metrics/cnn_test_predictions_fd001.csv` reproduced by CPU `predict_engine` within 0.00003 cycles (well below 0.01 tolerance).
  - Global test gate passed: 177 tests passed in 35.58s.
  - Ruff lint gate passed: `All checks passed!`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_inference.py -q` (Task Verify 1) → 0 → `17 passed in 4.89s`.
- `.\.venv\Scripts\python.exe -c "import time; from aeroguard.inference import AeroGuardPredictor, load_demo_fleet; p=AeroGuardPredictor.from_artifacts('fd001'); df,_=load_demo_fleet('fd001','test'); t=time.time(); f=p.predict_fleet(df, 5.0); print(f.head(), round(time.time()-t,2), 's')"` (Task Verify 2) → 0 → `[5 rows x 18 columns] 0.08 s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `177 passed in 35.58s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`.
- `git status --short` → 0 → clean status showing only `aeroguard/inference.py`, `tests/test_inference.py`, and `docs/runs/T034_build.md`.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T035 (`scripts/make_samples.py`) and UI tasks (T036–T040) can import and use `aeroguard.inference`:
  - `AeroGuardPredictor.from_artifacts(tag)` supports both `"fd001"` and `"fd002_regime"`.
  - `predict_fleet(df, R)` returns a DataFrame sorted ascending by `decision_rul` with all quantile, interval, and decision columns.
  - `validate_upload(df)` returns `(cleaned_df, messages)` with `messages.warnings` and `messages.errors` helper properties.
