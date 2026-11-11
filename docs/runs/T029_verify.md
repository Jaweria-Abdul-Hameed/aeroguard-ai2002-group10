VERDICT: PASS
SUMMARY: Verified cross-condition zero-shot transfer evaluation (SPEC §11 X1) across FD001-FD004 with honest reporting of operating regime collapse (FD002 CNN RMSE 7563.06 cycles vs. FD001 17.32 cycles, LightGBM 48.57 cycles vs. 13.30 cycles), valid metrics JSON, two 150-dpi figures, RESULTS_NOTES.md updates, and 132/132 passing tests.

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m aeroguard.cross_condition` → exit code 0 → `Cross-condition evaluation complete in 1.84 seconds.`
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code 0 → `132 passed in 27.02s`
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m pytest tests/test_cross_condition.py -v` → exit code 0 → `6 passed in 3.93s`
- `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard/cross_condition.py` → exit code 1 → `(no hits)`
- `git status --short` → exit code 0 → clean scoped file list (7 files: `aeroguard/cross_condition.py`, `docs/runs/T029_build.md`, `reports/figures/cross_condition_zero_shot.png`, `reports/figures/domain_shift_sensor11.png`, `reports/metrics/cross_condition.json`, `reports/tables/RESULTS_NOTES.md`, `tests/test_cross_condition.py`)
- `git diff HEAD -- tests` → exit code 0 → `(no modifications to existing tests; only new tests/test_cross_condition.py added)`

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1 (JSON + 2 figures; results reported honestly even if catastrophic): PASS.
  - Metrics JSON at `reports/metrics/cross_condition.json` exists (2,818 bytes) and contains 8 valid records on `test_last` with `track="zero_shot"`.
  - FD001 baseline: LightGBM RMSE 13.3045 (mean NASA score 2.7779), Quantile 1D-CNN RMSE 17.3194 (mean NASA score 4.9308, CQR coverage 0.8600).
  - FD003 (single condition, 2 fault modes): LightGBM RMSE 23.5077 (mean NASA score 19.4039), Quantile 1D-CNN RMSE 40.1149 (mean NASA score 1602.1506, CQR coverage 0.6400).
  - FD002 (6 operating conditions, 1 fault mode): LightGBM RMSE 48.5692 (mean NASA score 1680.8760), Quantile 1D-CNN RMSE 7563.0602 (mean NASA score Infinity, CQR coverage 0.0000).
  - FD004 (6 operating conditions, 2 fault modes): LightGBM RMSE 47.4097 (mean NASA score 1286.8982), Quantile 1D-CNN RMSE 7548.3704 (mean NASA score Infinity, CQR coverage 0.0000).
  - Both figures exist at 150 dpi (`cross_condition_zero_shot.png`: 116,787 bytes, 1725x750; `domain_shift_sensor11.png`: 82,638 bytes, 1320x750).
  - Grouped bar chart accurately displays RMSE and mean NASA score on log scale, clearly flagging CNN overflow with red hatch and `inf (overflow)` annotation.
  - Domain shift plot demonstrates severe covariate shift on standardised `sensor_11` (HPC outlet static pressure Ps30) under FD001 scaler: FD001 test data centered at mean -0.0487 (range [-2.48, 2.70]), while FD002 shifts to mean -17.0093 (range [-42.62, 2.77]).
  - `reports/tables/RESULTS_NOTES.md` updated with "## Cross-Condition Transfer (X1 Zero-Shot)" section containing 5 bullet points with 100% precision matching JSON numbers.
- Global gates: PASS. All 132 tests pass (0 failed, 0 errors); Ruff check clean ("All checks passed!").
- Code quality & SPEC compliance: PASS.
  - Module `aeroguard/cross_condition.py` adheres to SPEC §11 X1 and SPEC §13 CLI conventions (`python -m aeroguard.cross_condition --help`).
  - `load_merge_cross_condition_records` safely preserves other evaluation tracks (e.g., `regime_aware` from T032).
  - All constants imported from `aeroguard.config` (no magic numbers).
  - Full type hints and Google-style docstrings throughout.
- Process hygiene: PASS. No background processes running.

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
