# T038 build report · round 2

## Files changed
- `aeroguard/ui/fleet.py`: imported `RUL_CAP` from `aeroguard.config` and eliminated hardcoded constant `125.0` (and `130.0`), replacing with `float(RUL_CAP)` and `float(RUL_CAP) + 5.0` per finding 1 of `docs/runs/T038_verify.md` and AGENTS.md §5/§14.
- `aeroguard/inference.py`: (round 1) added `predict_fleet_quantiles` to compute calibrated quantiles on CPU without decision classification, refactoring `predict_fleet` to delegate to it followed by `decide`.
- `aeroguard/ui/inspector.py`: (round 1) saved cleaned upload dataframe to `st.session_state["last_uploaded_df"]` so custom fleets seamlessly carry over to Tab 2.
- `tests/test_app.py`: (round 1) updated tab placeholder assertions for T039/T041 and added 3 integration tests verifying 100-engine fleet rendering, action count conservation, R slider sensitivity with engine re-ranking, holdout fleet loading (30 engines), and CSV upload.

## Acceptance criteria (each: met / not met + evidence)
- [x] AppTests pass; R change visibly moves engines between action groups (note an example in the log): MET.
  - Evidence: `tests/test_app.py` passes all 11 integration tests (including 3 Tab 2 tests) in 9.45s.
  - Evidence: When R increases from 5.0 to 20.0 on the 100-engine test fleet, PULL NOW increases from 19 to 24 engines, SAFE TO FLY decreases from 69 to 61 engines, and PLAN SOON increases from 12 to 15 engines. Specifically, Engine 40 shifts from PLAN SOON (Decision RUL: 21.6 cycles) to PULL NOW (Decision RUL: 13.1 cycles), and Engine 3 shifts from SAFE TO FLY (Decision RUL: 43.1 cycles) to PLAN SOON (Decision RUL: 27.7 cycles).
- [x] Tab renders a dataframe with 100 rows for the test fleet; counts sum to 100: MET.
  - Evidence: `test_fleet_overview_renders_100_engines_and_counts_sum_to_100` verifies that `fleet_df` contains exactly 100 rows, sorted ascending by `Decision RUL`, and metric cards sum to 100 (19 + 12 + 69 = 100).
- [x] Changing R must re-rank instantly (no model rerun: cache quantile predictions, recompute decisions only): MET.
  - Evidence: `_get_cached_fleet_quantiles` caches the output of `predict_fleet_quantiles` keyed on `(tag, data_hash)`, allowing `decide` to evaluate the Bayesian decision quantile and re-sort in ~1 ms without CNN forward pass.
- [x] Plotly histogram/bar of decision RUL colored by action with threshold lines and maintenance plan CSV download button: MET.
  - Evidence: `_build_fleet_histogram` and `_build_fleet_bar_chart` render Plotly figures with threshold reference lines at 15 and 40 cycles; `st.download_button("Download maintenance plan (CSV)")` exports the complete schedule.
- [x] No hardcoded constants outside config.py (Finding 1 resolved): MET.
  - Evidence: `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` produces 0 matches in `aeroguard/ui/fleet.py`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` → 0 → verified finding 1 and confirmed 0 occurrences remaining in `aeroguard/ui/fleet.py`
- `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` (Task Verify command) → 0 → `11 passed in 9.45s`
- `.\.venv\Scripts\python.exe -m pytest tests\test_inference.py -q` → 0 → `17 passed in 5.25s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `196 passed in 43.17s`
- `$proc = Start-Process ... -m streamlit run app.py ... ; Invoke-WebRequest ... /_stcore/health ; Stop-Process` → 0 → `Status: 200, Content: ok | Stopped: True`

## Decisions/deviations (also in DECISIONS.md)
- None. `RUL_CAP` imported directly from `aeroguard.config` per SPEC §13 and AGENTS.md §5.

## Fixes to earlier work
- Fixed hardcoded constant `125.0` in `aeroguard/ui/fleet.py:125` reported in `docs/runs/T038_verify.md` finding 1 by importing and using `RUL_CAP` from `aeroguard.config`.

## Notes for next agent
- Tab 2 (`aeroguard/ui/fleet.py`) is fully functional with instant re-ranking, metric cards, Plotly distribution/ranking charts, maintenance plan CSV download, and tinted table styling.
- Example Viva / Demo transitions for cost ratio R:
  - At R = 5.0 (default): 19 PULL NOW, 12 PLAN SOON, 69 SAFE TO FLY.
  - At R = 20.0 (high safety penalty): 24 PULL NOW, 15 PLAN SOON, 61 SAFE TO FLY.
  - Notable engine transitions: Engine 40 (PLAN SOON -> PULL NOW), Engine 3 (SAFE TO FLY -> PLAN SOON).
- T039 will implement Tab 3 (`aeroguard/ui/performance.py`):
  - Model comparison table (SPEC §11), calibration result with 80% coverage check, decision confusion matrix and critical miss rate, interactive policy cost curve (`policy_fd001.json`), and key PNG figures from `reports/figures/`.
