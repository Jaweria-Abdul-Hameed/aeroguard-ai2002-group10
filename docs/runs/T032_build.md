# T032 build report · round 1

## Files changed
- `aeroguard/explain.py`: Created explainability module implementing `lgbm_shap_values`, `aggregate_by_sensor`, `top_k_contributions`, `cnn_permutation_importance`, and `cnn_occlusion` (SPEC §11, §13).
- `tests/test_explain.py`: Created behavioral test suite covering LightGBM SHAP ranking, sensor feature aggregation across statistics, top-k contribution extraction with direction metadata, CNN permutation importance on untrained model, and CNN occlusion zero-change on ignored channels.

## Acceptance criteria (each: met / not met + evidence)
- [x] Implement `lgbm_shap_values`, `aggregate_by_sensor`, `cnn_permutation_importance`, `cnn_occlusion` (SPEC §13), plus `top_k_contributions(shap_row, feature_columns, k=5) -> list[dict]` (feature, sensor, symbol, value, direction text): met. All 5 functions implemented with exact SPEC signatures, complete type hints, Google-style docstrings, and input validation.
- [x] `tests/test_explain.py`: on a tiny synthetic LightGBM where only feature 0 matters, SHAP ranks it first: met. Verified via `test_lgbm_shap_ranks_informative_feature_first` (feature 0 mean absolute SHAP value is > 5x the remaining noise features; works identically with `LGBMRegressor` and `Booster`).
- [x] aggregate sums columns by sensor: met. Verified via `test_aggregate_by_sensor_sums_columns` for 1D and 2D arrays, summing all 4 window summary statistics (`_mean`, `_std`, `_slope`, `_last`) per sensor.
- [x] permutation importance of an untrained CNN returns one value per sensor (finite): met. Verified via `test_cnn_permutation_importance_untrained_finite` on 14 sensors with 2 repeats (all 14 values finite).
- [x] occlusion of a channel the model ignores (zero weights) gives ≈ 0 change: met. Verified via `test_cnn_occlusion_ignored_channel_gives_zero_change` where zeroing channel 2 weights produces absolute change < 1e-5.
- [x] Tests pass in < 60 s: met. `pytest tests/test_explain.py -q` completed in 3.92 s (6 passed).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T032` → 0 → Task T032 details displayed.
- `.\.venv\Scripts\python.exe -m pytest tests\test_explain.py -v` → 0 → `6 passed in 3.79s`.
- `.\.venv\Scripts\python.exe -m pytest tests\test_explain.py -q` (Verify command) → 0 → `6 passed in 3.92s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 1) → 0 → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 2) → 0 → `153 passed in 34.20s`.
- `git status --short` → 0 → Clean working tree showing only untracked `aeroguard/explain.py` and `tests/test_explain.py`.

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T033 (`aeroguard/explain_report.py`) can directly import:
  - `lgbm_shap_values`, `aggregate_by_sensor`, `top_k_contributions`, `cnn_permutation_importance`, and `cnn_occlusion` from `aeroguard.explain`.
- `aggregate_by_sensor` accepts both 1D feature arrays and 2D matrices (taking mean absolute value across samples when 2D), returning a `pd.Series` indexed by base sensor name.
- `cnn_occlusion` uses batched forward evaluation `(F + 1, W, F)` for sub-second execution on single windows.
- All 153 tests in the repository pass cleanly and ruff checks pass with 0 errors.
