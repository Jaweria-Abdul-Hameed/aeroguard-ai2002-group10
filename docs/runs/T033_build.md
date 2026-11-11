# T033 build report · round 1

## Files changed
- `aeroguard/explain_report.py`: Created explainability reporting CLI pipeline and plotting routines (`generate_explain_report`, `plot_shap_summary`, `plot_shap_sensor_importance`, `plot_cnn_permutation_importance`, `plot_importance_comparison`, `update_results_notes_explainability`, `parse_args`, `main`).
- `tests/test_explain_report.py`: Created behavioral test suite for explainability CLI and reporting (7 tests: argument parsing, metric schema, 150-dpi figure validation, RESULTS_NOTES.md update/replace, plotting helpers, end-to-end execution).
- `reports/metrics/explain_fd001.json`: Persisted explainability metrics artifact.
- `reports/tables/RESULTS_NOTES.md`: Updated with `## Explainability` section explaining consensus degradation indicators and HPC thermodynamics.
- `reports/metrics/summary.json`: Synchronized summary metrics JSON including `explain_fd001` block.
- `reports/figures/shap_summary_fd001.png`: Generated beeswarm summary plot for top 15 tabular features at 150 dpi.
- `reports/figures/shap_sensor_importance_fd001.png`: Generated sensor-aggregated LightGBM mean |SHAP| attribution bar chart at 150 dpi.
- `reports/figures/cnn_permutation_importance_fd001.png`: Generated Quantile 1D-CNN channel permutation importance bar chart at 150 dpi.
- `reports/figures/importance_comparison_fd001.png`: Generated side-by-side ranking comparison figure at 150 dpi.
- `docs/HUMAN_REVIEW.md`: Appended review item for visual inspection of the 4 generated 150-dpi figures.

## Acceptance criteria (each: met / not met + evidence)
- [x] 4 figures + JSON; notes updated; runtime < 5 min: met.
  - 4 figures generated at 150 dpi in `reports/figures/`: `shap_summary_fd001.png` (248 KB), `shap_sensor_importance_fd001.png` (121 KB), `cnn_permutation_importance_fd001.png` (120 KB), `importance_comparison_fd001.png` (188 KB).
  - JSON generated in `reports/metrics/explain_fd001.json` with keys `lgbm_sensor_importance`, `cnn_sensor_importance`, `spearman_rho`, `spearman_p`, `top5_lgbm`, `top5_cnn`.
  - `reports/tables/RESULTS_NOTES.md` updated with `## Explainability` section detailing top physical degradation indicators (T50 / sensor_4 consensus Rank 1, LightGBM HPC backpressure Ps30 and outlet temp T30, Quantile 1D-CNN core speed NRc/NRf and bleed enthalpy htBleed/W32, Spearman rho = 0.0901, p = 0.7593).
  - Workflow runtime: ~2.03 seconds (well below 5 minutes).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m aeroguard.explain_report` → 0 → Generated 4 figures, saved `explain_fd001.json`, updated `RESULTS_NOTES.md`, synchronized `summary.json` in 2.03 s.
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/explain_fd001.json')); print(d['spearman_rho'], d['top5_lgbm'], d['top5_cnn'])"` → 0 → `0.0901 ['sensor_4', 'sensor_11', 'sensor_3', 'sensor_17', 'sensor_9'] ['sensor_4', 'sensor_14', 'sensor_17', 'sensor_21', 'sensor_13']`.
- `.\.venv\Scripts\python.exe -m pytest tests/test_explain_report.py -v` → 0 → `7 passed in 6.66s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `160 passed in 35.70s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`.
- `git status --short` → 0 → Clean status showing only expected project files.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T034 (`aeroguard/inference.py` / `AeroGuardPredictor`) can leverage the explainability components:
  - `explain_window(df_engine_raw, cycle)` can call `lgbm_shap_values`, `top_k_contributions`, and `cnn_occlusion` from `aeroguard.explain`.
  - Global attribution metrics in `reports/metrics/explain_fd001.json` are synchronized and available in `summary.json` under `summary["explain_fd001"]`.
