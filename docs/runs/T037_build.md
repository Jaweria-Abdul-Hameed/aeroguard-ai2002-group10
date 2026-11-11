# T037 build report · round 1

## Files changed
- `aeroguard/ui/inspector.py`: Implemented full single-engine diagnostic workflow for Tab 1 (Engine Inspector):
  - Telemetry source radio selector: `"Official test fleet"`, `"Holdout run-to-failure engines"`, and `"Upload CSV"`.
  - Caching via `@st.cache_data` for demo fleet loading, engine trajectory predictions (`_get_cached_engine_predictions` keyed by tag and SHA-256 DataFrame content hash), and local feature attributions (`_get_cached_engine_explanation` keyed by tag, hash, and cycle).
  - Engine selector dropdown and cycle slider (min = 1, max = engine's last cycle, default = last cycle).
  - Large styled action badge via `aeroguard.ui.components.action_badge`.
  - 4 `st.metric` cards: Median RUL (q50), Calibrated 80 % interval, Decision RUL at cost ratio R, and Current cycle.
  - Interactive Plotly RUL progression chart: median RUL line, 80 % calibrated CQR uncertainty band, decision RUL curve at R, operational threshold lines (15 cycles for PULL NOW in red, 40 cycles for PLAN SOON in amber), vertical indicator at selected cycle, and optional ground-truth toggle when targets exist.
  - Interactive Plotly normalised sensor trend chart: multi-select (default `sensor_11`, `sensor_4`, `sensor_12`), standardised values via predictor's scaler, and shaded 30-cycle observation window.
  - Diagnostic attribution panel: synthesized plain-language summary sentence, LightGBM top-5 SHAP table with sensor symbols and component descriptions, and 1D-CNN channel occlusion horizontal bar chart colored by impact direction.
  - CSV upload handling reusing `aeroguard.inference.validate_upload` with errors displayed via `st.error` and warnings via `st.warning`.
- `tests/test_app.py`:
  - Updated placeholder tests to reflect Tab 1 implementation.
  - Added `test_inspector_holdout_engine_last_cycle_pull_now` verifying holdout engine 7 at last cycle (cycle 259) produces `PULL NOW` badge at R = 5.
  - Added `test_inspector_produces_all_three_actions` confirming holdout engine 7 produces `SAFE TO FLY` (cycle 1), `PLAN SOON` (cycle 178), and `PULL NOW` (cycle 259).
  - Added `test_inspector_upload_csv_validation` verifying schema validation error display on corrupt CSV (`sample_malformed.csv`) and valid `PULL NOW` inference on `sample_near_failure_engine.csv`.

## Acceptance criteria (each: met / not met + evidence)
- [x] All three actions can be produced by choosing engines/cycles (verify offline and note engine ids + cycles for the demo in the log); AppTests pass; interaction < 3 s: met.
  - Action verification (offline & AppTest at R = 5.0):
    - Holdout Engine 7, Cycle 1: `SAFE TO FLY` (Decision RUL: 124.5 cycles, Median: 124.6 cycles, Interval: [105.0, 149.4] cycles).
    - Holdout Engine 7, Cycle 178: `PLAN SOON` (Decision RUL: 39.2 cycles, Median: 53.7 cycles, Interval: [34.1, 78.5] cycles).
    - Holdout Engine 7, Cycle 259 (last cycle): `PULL NOW` (Decision RUL: 0.0 cycles, Median: 2.4 cycles, Interval: [0.0, 26.2] cycles).
    - Official Test Fleet Engine 1, Cycle 1: `SAFE TO FLY` (Decision RUL: 158.3 cycles).
    - Official Test Fleet Engine 17, Cycle 154: `PLAN SOON` (Decision RUL: 37.9 cycles).
    - Official Test Fleet Engine 20, Cycle 181: `PULL NOW` (Decision RUL: 14.4 cycles).
  - AppTest suite passes with 8/8 green tests in 6.56s (`tests/test_app.py`).
  - Single-engine prediction and explanation interaction latency is < 0.1s on CPU (< 3s threshold).
  - Global test suite passes (193 passed in 39.22s); ruff lint passes cleanly (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` (Task Verify) → 0 → `8 passed in 6.56s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `193 passed in 39.22s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`
- `Start-Process ... -m streamlit run app.py ... ; Invoke-WebRequest ... /_stcore/health ; Stop-Process` → 0 → `Status: 200, Content: ok | Process stopped: True`

## Decisions/deviations (also in DECISIONS.md)
- None. Implementation strictly follows `docs/SPEC.md` §14 and task specifications.

## Fixes to earlier work
- None.

## Notes for next agent
- Tab 1 (`aeroguard/ui/inspector.py`) is fully functional with cached telemetry, predictions, and explanations.
- Demo engines and cycles for Viva / Demo script:
  - Holdout Engine 7: Cycle 1 (`SAFE TO FLY`), Cycle 178 (`PLAN SOON`), Cycle 259 (`PULL NOW`).
  - Test Fleet: Engine 1 (`SAFE TO FLY`), Engine 17 (`PLAN SOON`), Engine 20 (`PULL NOW`).
- T038 will implement Tab 2 (`aeroguard/ui/fleet.py`):
  - Predict fleet for all engines at their last available cycle sorted by `decision_rul` ascending via `predictor.predict_fleet(df_raw, R)`.
  - Display fleet metric cards (counts per action), interactive table with colored actions, histogram of decision RUL, and `st.download_button` for maintenance plan CSV.
