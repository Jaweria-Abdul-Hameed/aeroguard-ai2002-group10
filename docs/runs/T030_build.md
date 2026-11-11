# T030 build report · round 1

## Files changed
- `aeroguard/regime.py` (created): Operating-regime detection, canonical centroid ordering, regime assignment, per-regime StandardScaler pipeline, model persistence, and CLI report generator implementing SPEC §7.4, §12, §13.
- `tests/test_regime.py` (created): 9 unit, integration, and behavioral tests verifying 6 synthetic blobs clustering, per-regime zero-mean unit-variance scaling, unseen row assignment, deterministic sorting stability, model serialization roundtrip, and CLI generation.
- `reports/metrics/regime_fd002.json` (created): Clustering metrics block containing 6-cluster sizes, raw/scaled centroids, silhouette score on a 20,000-row sample (`0.9971`), and FD004 transfer distance statistics (`mean=0.0018`, `max=0.0049`).
- `reports/figures/regime_clusters_fd002.png` (created): 150-dpi scatter plot of operational setting 1 vs operational setting 2 colored by regime, displaying centroids R0–R5 and sample counts.

## Acceptance criteria (each: met / not met + evidence)
- [x] Silhouette score recorded (expect high, > 0.8, for these clean clusters — report the real value): Met.
  - Recorded in `reports/metrics/regime_fd002.json` under `clustering.silhouette_score`: `0.9971` evaluated on a 20,000-row sample of FD002 train split settings.
  - Six distinct operational clusters detected with canonical sorted centroids:
    - Regime 0: setting_1 =  0.0015, setting_2 = 0.0005, setting_3 = 100.0 (n = 5,621)
    - Regime 1: setting_1 = 10.0030, setting_2 = 0.2505, setting_3 = 100.0 (n = 5,679)
    - Regime 2: setting_1 = 20.0030, setting_2 = 0.7005, setting_3 = 100.0 (n = 5,641)
    - Regime 3: setting_1 = 25.0030, setting_2 = 0.6205, setting_3 =  60.0 (n = 5,618)
    - Regime 4: setting_1 = 35.0030, setting_2 = 0.8405, setting_3 = 100.0 (n = 5,599)
    - Regime 5: setting_1 = 42.0030, setting_2 = 0.8405, setting_3 = 100.0 (n = 9,365)
  - Transfer distances to FD004 settings demonstrate identical operating regimes: min = 0.0000, mean = 0.0018, max = 0.0049.
  - Figure `reports/figures/regime_clusters_fd002.png` generated at 150 dpi (78,137 bytes) and visually verified.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T030` → 0 → Task T030 details displayed
- `.\.venv\Scripts\python.exe -m pytest tests/test_regime.py -q` (Verify command 1) → 0 → `9 passed in 4.89s`
- `.\.venv\Scripts\python.exe -m aeroguard.regime --report` (Verify command 2) → 0 → `Updated reports/metrics/regime_fd002.json with clustering block.`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `141 passed in 28.78s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T030 completes Phase 5 Task 2 (Operating-regime clustering).
- Task T031 (`aeroguard/train_regime.py` and `aeroguard/datasets.py:build_regime_dataset`) follows to train the regime-aware Quantile 1D-CNN and LightGBM models on FD002 and evaluate on FD002/FD004.
- `aeroguard/regime.py` includes `save_regime_models` and `load_regime_models` helpers saving/loading `settings_scaler.joblib`, `kmeans.joblib`, and `regime_scalers.joblib` to/from `models/fd002_regime/` as specified in SPEC §12.
- `reports/metrics/regime_fd002.json` currently contains the `clustering` block; `update_json` preserves it when T031 appends the evaluation `records` block.
