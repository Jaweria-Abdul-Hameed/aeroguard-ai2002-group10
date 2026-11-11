# T031 build report · round 1

## Files changed
- `aeroguard/datasets.py`: Implemented `build_regime_dataset(subset="FD002", fit_on="FD002", regime_bundle=None) -> PreparedData` and helper `build_regime_test_dataset(subset="FD004", fit_on="FD002", regime_bundle=None) -> PreparedData` matching SPEC §13.
- `aeroguard/regime.py`: Fixed `apply_regime_scalers` to pre-cast feature columns to `float32` before per-regime masking, preventing pandas `LossySetitemError` on integer columns like `sensor_17`.
- `aeroguard/train_regime.py`: Created complete training CLI for regime-aware Quantile 1D-CNN (M3), LightGBM point regressor (M2), CQR interval calibration on FD002 calib, evaluation on FD002 and FD004 `test_last`, metrics logging, dual-panel figure generation, and RESULTS_NOTES updating.
- `aeroguard/summarize.py`: Updated `generate_results_notes` regex to preserve `Cross-Condition` case-insensitively.
- `tests/test_datasets.py`: Extended test suite with `test_regime_dataset_fd002_shapes_and_splits` verifying shapes, engine counts, disjoint splits, and FD004 test set building.
- `tests/test_regime.py`: Added regression test `test_apply_regime_scalers_handles_integer_columns`.
- `tests/test_train_regime.py`: Created unit test suite verifying CLI defaults, record schema, figure creation, and notes updating.
- `models/fd002_regime/settings_scaler.joblib`: Persisted settings StandardScaler.
- `models/fd002_regime/kmeans.joblib`: Persisted 6-cluster KMeans estimator.
- `models/fd002_regime/regime_scalers.joblib`: Persisted per-regime sensor StandardScalers.
- `models/fd002_regime/cnn.pt`: Saved Quantile 1D-CNN checkpoint on CPU (41,447 params).
- `models/fd002_regime/lgbm_point.txt`: Saved LightGBM booster text model.
- `models/fd002_regime/calibration.json`: Saved CQR conformal calibration shifts (`s_interval=0.0226`).
- `models/fd002_regime/metadata.json`: Persisted split sizes, hyper-parameters, and library versions.
- `reports/metrics/regime_fd002.json`: Preserved `clustering` block and updated with 4 regime evaluation records.
- `reports/metrics/cross_condition.json`: Merged 4 `track="regime_aware"` records (12 total records).
- `reports/metrics/summary.json`: Synchronised via `summarize.py` containing `cross_condition` and `regime_fd002`.
- `reports/figures/cross_condition_comparison.png`: Saved 150-dpi dual-panel comparison figure.
- `reports/tables/RESULTS_NOTES.md`: Updated with factual, cited bullets under `## Cross-Condition Transfer (X2 Regime-Aware)`.

## Acceptance criteria (each: met / not met + evidence)
- [x] Artifacts, JSON, figure exist; FD004 result reported honestly (expected worse than FD002 because of the second fault mode):
  - `models/fd002_regime/`: All 7 required artifacts exist (`settings_scaler.joblib`, `kmeans.joblib`, `regime_scalers.joblib`, `cnn.pt`, `lgbm_point.txt`, `calibration.json`, `metadata.json`).
  - `reports/metrics/regime_fd002.json` contains `clustering` block (silhouette 0.9971, 6 clusters) and 4 `records`.
  - `reports/metrics/cross_condition.json` contains all 12 records with both `zero_shot` and `regime_aware` tracks.
  - `reports/figures/cross_condition_comparison.png` exists at 150 dpi (124,988 bytes).
  - Honest reporting of FD004:
    - FD002 CNN RMSE is 16.9555 cycles with 0.8958 coverage (down from 7563.0602 cycles zero-shot); LightGBM RMSE is 14.2331 cycles (down from 48.5692 cycles).
    - FD004 CNN RMSE is 38.6602 cycles with 0.6573 coverage (down from 7548.3704 cycles zero-shot); LightGBM RMSE is 22.3160 cycles (down from 47.4097 cycles).
    - Error is honestly higher on FD004 than on FD002 (38.66 vs 16.96 cycles for CNN; 22.32 vs 14.23 cycles for LightGBM) because FD004 includes the unseen high-pressure compressor degradation fault mode absent from FD002 training data.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T031` → 0 → Task T031 details displayed
- `.\.venv\Scripts\python.exe -m pytest tests/test_regime.py -q` → 0 → `10 passed in 5.06s`
- `.\.venv\Scripts\python.exe -m pytest tests/test_datasets.py -q` → 0 → `6 passed in 5.06s`
- `.\.venv\Scripts\python.exe -m pytest tests/test_train_regime.py -q` → 0 → `4 passed in 3.49s`
- `.\.venv\Scripts\python.exe -m aeroguard.train_regime` (Verify command 1) → 0 → `AeroGuard Regime-Aware Training & Evaluation Complete (13.18 s)`
- `.\.venv\Scripts\python.exe -m aeroguard.summarize` (Verify command 2) → 0 → `AeroGuard Summary Generation Complete`
- `Get-ChildItem models\fd002_regime | Select-Object Name, Length` (Verify command 3) → 0 → 8 items listed (7 artifacts + .gitkeep)
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `147 passed in 31.23s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- Fixed `aeroguard/regime.py:apply_regime_scalers`: feature columns are now cast to `float32` before slicing and applying per-regime scalers, resolving a pandas `LossySetitemError` when raw datasets have integer-typed sensor columns (e.g., `sensor_17` in NASA C-MAPSS).
- Fixed `aeroguard/summarize.py:generate_results_notes`: regex for section preservation now matches `Cross-Condition` / `Cross-condition` case-insensitively.

## Notes for next agent
- Task T031 completes Phase 5 Task 3 (Cross-condition X2: regime-aware model on FD002 → FD002/FD004).
- Artifacts in `models/fd002_regime/` are ready for Streamlit app sidebar model selection (`FD002 – regime-aware (CNN)`).
- `cross_condition.json` contains full comparison data across all 4 C-MAPSS subsets for both zero-shot and regime-aware tracks.
