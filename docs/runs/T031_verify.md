VERDICT: PASS
SUMMARY: Task T031 is verified; regime-aware Quantile 1D-CNN and LightGBM models trained on FD002 successfully resolve zero-shot collapse (FD002 CNN RMSE drops from 7563.06 to 16.96 cycles, LightGBM from 48.57 to 14.23 cycles) and generalise honestly to FD004 compound shift (CNN RMSE 38.66 cycles, LightGBM 22.32 cycles) with all 7 artifacts saved in models/fd002_regime/, 150-dpi dual-panel comparison figure generated, and global test gates passing (147 passed, ruff clean).

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m aeroguard.train_regime` → 0 → `AeroGuard Regime-Aware Training & Evaluation Complete (13.20 s)`
- `.\.venv\Scripts\python.exe -m aeroguard.summarize` → 0 → `AeroGuard Summary Generation Complete`
- `Get-ChildItem models\fd002_regime | Select-Object Name, Length` → 0 → 8 items listed (7 model artifacts + .gitkeep)
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `147 passed in 31.13s`
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`

## Acceptance criteria (each: PASS/FAIL + evidence)
- [x] Artifacts, JSON, figure exist; FD004 result reported honestly (expected worse than FD002 because of the second fault mode): PASS
  - `models/fd002_regime/`: All 7 required model artifacts exist and verified:
    - `settings_scaler.joblib` (927 bytes, StandardScaler)
    - `kmeans.joblib` (301,055 bytes, KMeans 6 clusters)
    - `regime_scalers.joblib` (5,809 bytes, dict with 6 StandardScalers)
    - `cnn.pt` (174,300 bytes, QuantileCNN CPU checkpoint with 41,447 parameters)
    - `lgbm_point.txt` (234,559 bytes, 152 booster trees)
    - `calibration.json` (353 bytes, `s_interval=0.0226`, 8,070 calib rows)
    - `metadata.json` (2,490 bytes, complete metadata, split sizes, and library versions)
  - `reports/metrics/regime_fd002.json`: Verified to retain `clustering` block (silhouette 0.9971, 6 clusters) and contain 4 evaluation records.
  - `reports/metrics/cross_condition.json`: Merged 4 `regime_aware` records alongside earlier `zero_shot` records (12 records total).
  - `reports/metrics/summary.json`: Synchronised via `summarize.py` containing `cross_condition` and `regime_fd002`.
  - `reports/figures/cross_condition_comparison.png`: Generated at 150.01 dpi with dimensions (1950, 825) showing dual log/linear comparison.
  - Honest reporting of FD004:
    - FD002: CNN RMSE 16.9555 cycles (coverage 0.8958); LightGBM RMSE 14.2331 cycles.
    - FD004: CNN RMSE 38.6602 cycles (coverage 0.6573); LightGBM RMSE 22.3160 cycles.
    - Performance degrades on FD004 compared to FD002 due to the unseen HPC degradation fault mode, honestly reported in metrics, figures, and RESULTS_NOTES.md.

## Additional Checks
- SPEC Compliance: All constants (`FEATURES_14`, `N_REGIMES`, `RUL_CAP`, `SEED`, `WINDOW`) imported from `config.py`. Signatures for `build_regime_dataset` and `build_regime_test_dataset` match SPEC §13.
- Scientific Integrity: Training and scaling strictly fitted on train splits only; test sets used only for final evaluation. Checkpoint tensors saved on CPU.
- Tests & Scope: 147 tests pass. Added tests in `test_datasets.py`, `test_regime.py`, and `test_train_regime.py` assert concrete behaviours and run in under 20 seconds.
- Decisions: No new entries in `docs/DECISIONS.md`.
- No lingering processes.
