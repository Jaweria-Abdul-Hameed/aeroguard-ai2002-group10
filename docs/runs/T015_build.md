# T015 build report · round 1

## Files changed
- `aeroguard/models/baselines.py`: created `MeanBaseline` (M0 constant predictor storing sample mean of training `y`, supporting both `fit(X, y)` and `fit(y)` with input validation) and `fit_ridge` (M1 L2-regularized linear regressor selecting `alpha` from `DEFAULT_RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)` by validation RMSE, returning `(best_model, grid_results)`).
- `aeroguard/train_baselines.py`: created CLI (`python -m aeroguard.train_baselines`) using `build_standard_dataset(subset="FD001", fit_on="FD001")`, persisting `models/fd001/scaler.joblib` and `models/fd001/ridge.joblib`, updating `models/fd001/metadata.json` via `update_json` (subset, features, tabular features, window, cap, split sizes, engine split sizes, library versions, best Ridge alpha, timestamp), evaluating both models on `val`, `test_last` (with `y_uncapped`), and `test_all` (with `y_uncapped`) into `reports/metrics/baselines_fd001.json`, and printing formatted Markdown tables.
- `tests/test_baselines.py`: created 5 unit/integration tests covering `MeanBaseline` hand-computed mean and validation errors, `fit_ridge` coefficient/prediction recovery on a toy linear problem, validation-based alpha selection against overfitting on collinear noisy features, end-to-end artifact persistence and `update_json` merge behavior in `tmp_path`, and CLI `--help`.
- `models/fd001/scaler.joblib`, `models/fd001/ridge.joblib`, `models/fd001/metadata.json`, `reports/metrics/baselines_fd001.json`: generated FD001 baseline artifacts and metrics.
- `docs/runs/T015_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Files exist; FD001 `test_last` RMSE values printed and stored. Compare with SPEC §11 sanity ranges and comment in the log (do not tune on test).
  - Status: met.
  - Evidence: `models/fd001/scaler.joblib` (1,335 B), `models/fd001/ridge.joblib` (2,185 B), `models/fd001/metadata.json` (2,163 B), and `reports/metrics/baselines_fd001.json` all exist and were produced by `.\.venv\Scripts\python.exe -m aeroguard.train_baselines` (which printed full Markdown tables for all splits and the Ridge validation grid).
  - SPEC §11 sanity-range comparison (honest test-set evaluation, no test-set tuning):
    - `mean_baseline` FD001 `test_last` RMSE = `41.9148` (`mae=34.83`, `rmse_uncapped=43.043`, `nasa_score_sum=33055.1562`, `late_rate=0.5`), cleanly inside the SPEC §11 sanity range (`35–50`).
    - `ridge` (best `alpha=0.1` chosen strictly by `val` RMSE = `16.0502`) FD001 `test_last` RMSE = `16.1956` (`mae=13.2928`, `rmse_uncapped=17.3962`, `nasa_score_sum=448.0277`, `late_rate=0.56`), just below the lower edge of the SPEC §11 indicative range (`17–26`). Leakage checks confirm no bug: `scaler.joblib` matches the 70-engine train-split scaler, `val` (15 engines) and `calib` (15 engines) are disjoint from `train`, `alpha=0.1` was chosen purely on `val` RMSE (`0.1 → 16.0502`, `1.0 → 16.1782`, `10.0 → 17.4672`, `100.0 → 18.4873`), and `val`/`test_last`/`test_all` RMSEs (`16.0502` / `16.1956` / `16.3287`) are tightly consistent because the 56 engineered `(mean, std, slope, last)` window summary features capture FD001's smooth single-regime linear degradation well.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T015` → 0 → read T015 specification and verification requirements
- `.\.venv\Scripts\python.exe -c "import sklearn, joblib, numpy, pandas; ..."` → 1 (`Select-Object -First 40` early pipe close on `help(Ridge)`) → verified `sklearn: 1.9.1 joblib: 1.6.0 numpy: 2.5.4 pandas: 3.1.1` and `Ridge` constructor signature
- `.\.venv\Scripts\python.exe -c "import importlib.metadata as md, platform; ..."` → 0 → verified installed package versions in `.venv` (`Python 3.14.6`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `torch 2.11.0+cu128`)
- `.\.venv\Scripts\python.exe -m aeroguard.train_baselines` (Verify) → 0 → saved `models/fd001/{scaler.joblib,ridge.joblib,metadata.json}` and `reports/metrics/baselines_fd001.json`; `mean_baseline test_last RMSE=41.9148`, `ridge (alpha=0.1) test_last RMSE=16.1956`
- `.\.venv\Scripts\python.exe -m pytest tests\test_baselines.py -q` (Verify) → 0 → `5 passed in 6.59s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `59 passed in 8.73s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m aeroguard.train_baselines --help` → 0 → verified `--subset` CLI help output
- `Select-String -Path aeroguard\models\baselines.py,aeroguard\train_baselines.py -Pattern '\b(125|30|0\.05|0\.95|15|40|0\.10|0\.90|0\.20)\b'` → 0 → no hard-coded SPEC constants outside `aeroguard/config.py`
- `.\.venv\Scripts\python.exe -c "import joblib, numpy as np, pandas as pd; ..."` → 0 → independently verified saved `scaler.joblib` matches train-split scaler and `ridge.joblib` reproduces `test_last_rmse: 16.1956`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `models/fd001/scaler.joblib` and `models/fd001/metadata.json` are now persisted; `metadata.json` uses `"subset"`, `"features"`, `"tabular_features"`, `"window"`, `"cap"`, `"split_sizes"`, `"engine_split_sizes"`, `"library_versions"`, `"ridge_best_alpha"`, and `"timestamp"`, and is safe to extend via `aeroguard.utils.update_json` in T020 (`cnn_selected_seed`) and subsequent tasks.
- `reports/metrics/baselines_fd001.json` uses SPEC §12 model IDs `"mean_baseline"` and `"ridge"` across `"val"`, `"test_last"`, and `"test_all"`, with `"rmse_uncapped"` populated on test splits (`test_last`, `test_all`) and omitted on `"val"`.
