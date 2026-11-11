# T016 build report · round 1

## Files changed
- `aeroguard/models/lgbm.py`: created LightGBM point regression module implementing `fit_lgbm_point(Xtr, ytr, Xval, yval, params, early_stopping_rounds)` using `lightgbm.early_stopping(100, verbose=False)` and SPEC §8 defaults (`objective="regression"`, `learning_rate=0.05`, `n_estimators=3000`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `random_state=SEED`, `verbose=-1`), `grid_search_lgbm(...)` over `num_leaves ∈ {15, 31}` × `min_child_samples ∈ {20, 50}` selected by validation RMSE, plus `save_booster` / `load_booster` (`lightgbm.Booster`).
- `aeroguard/train_lgbm.py`: created CLI (`python -m aeroguard.train_lgbm`) building the FD001 dataset via `build_standard_dataset`, extracting the 56 tabular window features, running validation-RMSE grid search, persisting `models/fd001/lgbm_point.txt`, evaluating `val`, `test_last`, and `test_all` into `reports/metrics/lgbm_fd001.json` (`{"subset", "best_params", "best_iteration", "grid", "records", "created"}`), and saving 150-dpi figures `reports/figures/lgbm_pred_vs_true_fd001.png` and `reports/figures/lgbm_feature_importance_fd001.png` (top 20 by gain).
- `tests/test_lgbm.py`: created 5 tests covering synthetic `fit_lgbm_point` + exact prediction equivalence after `save_booster`/`load_booster`, SPEC grid selection by lowest `val_rmse` + validation errors, top-20 gain feature importance PNG creation, end-to-end `run_lgbm` artifact/metric/figure generation in `tmp_path` with offline RMSE verification, and CLI `--help`.
- `models/fd001/lgbm_point.txt`, `reports/metrics/lgbm_fd001.json`, `reports/figures/lgbm_pred_vs_true_fd001.png`, `reports/figures/lgbm_feature_importance_fd001.png`: generated FD001 LightGBM point artifacts, metrics, and figures.
- `docs/runs/T016_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Model + JSON + 2 figures exist; runtime < 5 min; test RMSE logged vs sanity range.
  - Status: met.
  - Evidence:
    - Model: `models/fd001/lgbm_point.txt` (176,417 B, 115 trees, selected by `val` RMSE = `12.5136` with `num_leaves=15`, `min_child_samples=50`).
    - Metrics JSON: `reports/metrics/lgbm_fd001.json` (1,976 B) contains `best_params`, `best_iteration` (`115`), 4-entry `grid`, and 3 `records` (`val`, `test_last`, `test_all` with `model="lgbm"`).
    - Figures (both visually inspected via `read_file` after final generation): `reports/figures/lgbm_pred_vs_true_fd001.png` (72,628 B, unclipped title, legend, diagonal reference, 150 dpi) and `reports/figures/lgbm_feature_importance_fd001.png` (131,348 B, top 20 features by split gain, colored by window statistic with legend, axis labels with units, 150 dpi).
    - Runtime: `1.60 s` (well below the 5 min limit).
    - Sanity-range comparison (SPEC §11 FD001 `test_last` RMSE range `13–18`): observed `test_last` RMSE = `13.3045` (`mae=9.963`, `rmse_uncapped=14.4129`, `nasa_score_sum=277.794`, `nasa_score_mean=2.7779`, `late_rate=0.62`), squarely inside the `13–18` sanity range and beating both `mean_baseline` (`41.9148`) and `ridge` (`16.1956`). (`val` RMSE = `12.5136`, `test_all` RMSE = `12.5881`.)
- Criterion 2: `tests/test_lgbm.py` verifies synthetic fit + identical prediction on reload, plus global `pytest` and `ruff` gates pass.
  - Status: met (`5 passed in 8.96s` for `tests/test_lgbm.py`, `64 passed in 14.41s` for full `pytest -q`, `All checks passed!` for `ruff check .`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T016; Get-ChildItem docs/runs/*_build.md | ...` → 0 → read T016 specification and previous build report paths
- `.\.venv\Scripts\python.exe -c "import lightgbm as lgb; ..."` → 0 → inspected `lightgbm==4.7.0` `LGBMRegressor`, `fit` (`eval_X`/`eval_y` in 4.7.0), `early_stopping`, `Booster`, `save_model`, and `feature_importance` signatures
- `.\.venv\Scripts\python.exe -c "import lightgbm as lgb, shap, ..."` → 0 → verified `Booster` reload exact prediction equality (`max abs diff: 0.0`) and `shap.TreeExplainer` compatibility
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm` (initial run) → 0 → trained FD001 LightGBM (`test_last RMSE=13.3045`, `1.64 s`); visual inspection of `lgbm_pred_vs_true_fd001.png` caught slight right-edge clipping of the closing `)` in the title, so shortened the title in `aeroguard/train_lgbm.py`
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm` (Verify, post-edit) → 0 → completed in `1.60 s`; selected `num_leaves=15, min_child_samples=50, best_iteration=115`; `val RMSE=12.5136`, `test_last RMSE=13.3045`, `test_all RMSE=12.5881`; saved model, JSON, and 2 figures
- `.\.venv\Scripts\python.exe -m pytest tests\test_lgbm.py -q` (Verify) → 0 → `5 passed in 8.96s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `64 passed in 14.41s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm --help; Get-Item ...` → 0 → verified `--subset` CLI help and non-empty model, JSON, and PNG file sizes
- `Select-String -Path aeroguard\models\lgbm.py,aeroguard\train_lgbm.py -Pattern '\b(125|30|0\.05|0\.95|15|40|0\.10|0\.90|0\.20)\b'; .\.venv\Scripts\python.exe -m ruff check .; git status --short` → 0 → confirmed no misused SPEC constants outside `config.py` (only LightGBM `learning_rate=0.05`, `num_leaves=(15, 31)`, and plot `alpha=0.90`), `All checks passed!`, and clean git status

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard/models/lgbm.py` uses `lightgbm.LGBMRegressor.fit(..., eval_X=Xval, eval_y=yval, eval_metric="rmse", callbacks=[lgb.early_stopping(100, verbose=False)])` (the non-deprecated LightGBM 4.7.0 API). For T017 (`fit_lgbm_quantiles`), reuse `DEFAULT_LGBM_PARAMS` / `EARLY_STOPPING_ROUNDS` and pass `eval_X`/`eval_y` with `eval_metric="quantile"` and `objective="quantile"`.
- `reports/metrics/lgbm_fd001.json` stores `best_params` as the complete LightGBM parameter dictionary (`num_leaves=15`, `min_child_samples=50`, etc.), `best_iteration=115`, `grid`, and `records` (`model="lgbm"` on `val`, `test_last`, `test_all`). T017 should extend `train_lgbm.py` with `--quantile` (default on) while preserving these point records alongside `model="lgbm_quantile"` records.
