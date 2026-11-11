# T029 build report · round 1

## Files changed
- `aeroguard/cross_condition.py` (created): Cross-condition zero-shot transfer evaluation and domain shift diagnostic CLI/module implementing SPEC §11 X1.
- `tests/test_cross_condition.py` (created): 6 unit and behavioral tests for record merging, zero-shot evaluation, figure generation, and notes updating.
- `reports/metrics/cross_condition.json` (created): Zero-shot evaluation records (`track="zero_shot"`) across FD001, FD002, FD003, and FD004 on `test_last` for CNN and LightGBM point.
- `reports/figures/cross_condition_zero_shot.png` (created): Grouped bar chart comparing RMSE and mean NASA score across subsets on log scale.
- `reports/figures/domain_shift_sensor11.png` (created): Histograms of standardised `sensor_11` (Ps30 static pressure) showing the severe covariate shift from FD001 to FD002.
- `reports/tables/RESULTS_NOTES.md` (modified): Appended "Cross-Condition Transfer (X1 Zero-Shot)" section with 5 verifiable, factual bullets directly traceable to `cross_condition.json`.

## Acceptance criteria (each: met / not met + evidence)
- [x] JSON + 2 figures; results reported honestly even if catastrophic: Met.
  - JSON at `reports/metrics/cross_condition.json` contains 8 evaluation records (4 subsets x 2 models) on `test_last` with `track="zero_shot"`.
  - FD001 baseline: LightGBM RMSE 13.3045 (NASA mean 2.7779), Quantile 1D-CNN RMSE 17.3194 (NASA mean 4.9308, cal cov 0.8600).
  - FD003 (single condition, 2 fault modes): LightGBM RMSE 23.5077 (NASA mean 19.4039), Quantile 1D-CNN RMSE 40.1149 (NASA mean 1602.1506, cal cov 0.6400).
  - FD002 (6 operating conditions, 1 fault mode): LightGBM RMSE 48.5692 (NASA mean 1680.8760), Quantile 1D-CNN RMSE 7563.0602 (NASA mean inf, cal cov 0.0000).
  - FD004 (6 operating conditions, 2 fault modes): LightGBM RMSE 47.4097 (NASA mean 1286.8982), Quantile 1D-CNN RMSE 7548.3704 (NASA mean inf, cal cov 0.0000).
  - Both figures generated at 150 dpi (`cross_condition_zero_shot.png` 118,509 bytes, `domain_shift_sensor11.png` 82,638 bytes) and visually verified.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T029` → 0 → Task T029 details displayed
- `.\.venv\Scripts\python.exe -m pytest tests/test_cross_condition.py -q` → 0 → `6 passed in 3.95s`
- `.\.venv\Scripts\python.exe -m aeroguard.cross_condition` (Verify block) → 0 → `Cross-condition evaluation complete in 1.75 seconds.`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `132 passed in 26.91s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T029 completes Phase 5 Task 1 (X1 zero-shot transfer).
- Task T030 (`aeroguard/regime.py`) follows: K-Means operating regime clustering and per-regime standardization on FD002 to address the domain shift documented in this task.
- `cross_condition.json` currently contains all 8 `zero_shot` records; `load_merge_cross_condition_records` in `aeroguard/cross_condition.py` is designed to preserve other tracks (such as `regime_aware` from T032) when updated.
