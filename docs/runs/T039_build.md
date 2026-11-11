# T039 build report · round 1

## Files changed
- `aeroguard/ui/performance.py`: full implementation of Tab 3 (Model Performance) containing 6 evaluation sections (Benchmark Model Comparison, Uncertainty Calibration, Maintenance Decision Quality, Policy Simulation, Cross-Condition Generalization, and Model Explainability) with dynamic JSON metric extraction, interactive Plotly charts, saved figure integration, and graceful missing-file fallback warnings.
- `tests/test_app.py`: updated tab placeholder assertions for T039/T041 and metric counts; added integration tests `test_performance_tab_renders_all_sections_and_evidence` and `test_performance_tab_graceful_missing_files`.

## Acceptance criteria (each: met / not met + evidence)
- [x] Every number shown traces to a metrics JSON: MET.
  - Evidence: All metrics, tables, and charts are loaded dynamically via `_load_metrics_json` from `reports/metrics/summary.json`, `calibration_fd001.json`, `decision_fd001.json`, `policy_fd001.json`, `cross_condition.json`, and `explain_fd001.json`. Zero hardcoded performance metrics exist in `aeroguard/ui/performance.py` (`git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard/ui/performance.py` returned 0 matches).
- [x] AppTests pass: MET.
  - Evidence: `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` returned exit code 0 with 13 passed in 15.29s.
- [x] Tab renders without exception and contains at least one dataframe/table: MET.
  - Evidence: `test_performance_tab_renders_all_sections_and_evidence` confirms `at.exception` is empty and at least 5 evaluation dataframes are rendered across all sections.
- [x] Interactive Plotly line charts and selectable failure cost: MET.
  - Evidence: Policy simulation section provides dual-axis trade-off chart (mean wasted cycles vs in-service failures), selectable failure cost penalty dropdown ($C_{\text{fail}} \in \{50, 150, 500\}$), and cost curve with horizontal benchmarks for Oracle and LightGBM point baseline.
- [x] Graceful missing file handling: MET.
  - Evidence: `test_performance_tab_graceful_missing_files` verifies that if any metrics file is missing, informative warnings (`st.warning("Run python -m aeroguard.summarize")`) are rendered without unhandled exceptions.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard/ui/performance.py` → 1 (0 matches) → no hardcoded constants outside config
- `.\.venv\Scripts\python.exe -m ruff check aeroguard\ui\performance.py tests\test_app.py` → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` (Task Verify command) → 0 → `13 passed in 15.29s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `198 passed in 52.47s`
- `$proc = Start-Process ... -m streamlit run app.py ... ; Invoke-WebRequest ... /_stcore/health ; Stop-Process` → 0 → `Status: 200, Content: ok | Stopped: True`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- Updated `test_app_test_harness_renders_and_updates_slider` in `tests/test_app.py` to assert that Tab 3 is no longer a placeholder (`not any("Coming in T039" in text)`) and updated metric count check to `>= 7` to account for Tab 3 explainability metrics.

## Notes for next agent
- Tab 3 (`aeroguard/ui/performance.py`) is fully functional and tested:
  1. Section 1 (Benchmark Model Comparison): Model comparison table across M0, M1, M2, M2b, M3, M3-Ablation on `test_last` from `summary.json`, plus predicted vs true scatter figure.
  2. Section 2 (Uncertainty Calibration): Raw vs CQR calibrated coverage and width comparison table from `calibration_fd001.json`, CQR interval correction parameter $s = 1.8597$ cycles caption, plus coverage reliability figure.
  3. Section 3 (Decision Quality): Action classification metrics table (accuracy, macro F1, PULL NOW recall, critical miss rate) across $R \in \{1, 5, 20\}$ and LightGBM point baseline from `decision_fd001.json`, callout confirming 0.0% critical miss rate, plus 3x3 confusion matrix figure.
  4. Section 4 (Policy Simulation): Interactive Plotly dual-axis trade-off chart (wasted cycles vs failures), failure penalty selector $C_{\text{fail}} \in \{50, 150, 500\}$, total operational cost curve with Oracle (15.0) and LightGBM (15.8) reference lines from `policy_fd001.json`.
  5. Section 5 (Cross-Condition Generalization): Zero-shot vs Regime-aware K-Means clustering transfer table from `cross_condition.json` across FD001..FD004, plus cross-condition comparison figure.
  6. Section 6 (Model Explainability): Spearman rank correlation ($\rho = 0.0901, p = 0.7593$) metric callouts, consensus #1 sensor callout (sensor_4 / T50), Top 5 sensor ranking table with descriptions from `SENSOR_INFO`, plus consensus feature importance figure.
