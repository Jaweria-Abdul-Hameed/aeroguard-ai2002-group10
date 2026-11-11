VERDICT: PASS
SUMMARY: Tab 3 (Model Performance) fully verified with all 6 evaluation sections loading dynamically from metrics JSONs, interactive Plotly charts, graceful missing-file fallback warnings, and 13 passing AppTests (198 passed in full test suite).

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` (Task Verify command) → exit code 0 → `13 passed in 14.58s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → exit code 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → exit code 0 → `198 passed in 47.39s`
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard/ui/performance.py` → exit code 1 → 0 matches
- Live Streamlit health probe: `$proc = Start-Process ... -m streamlit run app.py ... ; Invoke-WebRequest ... /_stcore/health ; Stop-Process` → exit code 0 → `Health check status: 200 ok`
- Figure assets verification: `Test-Path reports\figures\*.png` → exit code 0 → All 5 evaluation figures exist on disk
- Metrics JSON assets verification: `Test-Path reports\metrics\*.json` → exit code 0 → All 6 required metrics JSON files exist on disk

## Acceptance criteria (each: PASS/FAIL + evidence)
- Every number shown traces to a metrics JSON: PASS. All numerical tables, metric callouts, and chart data points are dynamically loaded via `_load_metrics_json` from `summary.json`, `calibration_fd001.json`, `decision_fd001.json`, `policy_fd001.json`, `cross_condition.json`, and `explain_fd001.json`. Zero performance figures are hard-coded in UI code.
- AppTests pass: PASS. `tests/test_app.py` passes all 13 tests, including comprehensive tests for Tab 3 (`test_performance_tab_renders_all_sections_and_evidence` and `test_performance_tab_graceful_missing_files`), verifying subheaders, tables, charts, images, and selectbox responsiveness.
- All 6 evaluation sections present with "How to read this" guidance: PASS. The tab renders:
  1. Benchmark Model Comparison: Table comparing M0, M1, M2, M2b, M3, and M3-Ablation on `test_last` plus `cnn_pred_vs_true_fd001.png`.
  2. Uncertainty Calibration: Raw vs CQR calibrated coverage and width comparison table, CQR interval correction parameter caption ($s = 1.8597$), plus `calibration_coverage_fd001.png`.
  3. Decision Quality: Action classification metrics across $R \in \{1, 5, 20\}$ and LightGBM baseline, critical-miss rate callout confirming 0.0% critical miss rate, plus `decision_confusion_fd001.png`.
  4. Policy Simulation: Interactive Plotly dual-axis trade-off chart (mean wasted cycles vs in-service failures), selectable failure cost penalty dropdown ($C_{\text{fail}} \in \{50, 150, 500\}$), total cost curve with Oracle and LightGBM point baseline benchmarks, and summary table.
  5. Cross-Condition Generalization: Table comparing Zero-Shot Direct Transfer vs Regime-Aware Normalisation across FD001..FD004 plus `cross_condition_comparison.png`.
  6. Model Explainability: Spearman rank correlation ($\rho = 0.0901, p = 0.7593$) metric callouts, consensus #1 sensor callout (`sensor_4` / T50), Top-5 sensor ranking comparison table with descriptions from `SENSOR_INFO`, plus `importance_comparison_fd001.png`.
- Graceful handling of missing files: PASS. Helper functions check for `None` and display `st.warning("Metrics file '...' not found. Run python -m aeroguard.summarize")`. Verified without unhandled exceptions by `test_performance_tab_graceful_missing_files`.
- Tab renders without exception and contains at least one dataframe/table: PASS. AppTest confirms 0 exceptions and renders at least 5 evaluation dataframes across the performance sections.

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
