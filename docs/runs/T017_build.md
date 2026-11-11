# T017 build report · round 1

## Files changed
- `aeroguard/models/lgbm.py`: added `DEFAULT_LGBM_QUANTILES` sourced from `aeroguard.config` (`INTERVAL_LOW_Q`, `QUANTILES[MEDIAN_INDEX]`, `INTERVAL_HIGH_Q`), `fit_lgbm_quantiles(Xtr, ytr, Xval, yval, params=None, alphas=DEFAULT_LGBM_QUANTILES, early_stopping_rounds=EARLY_STOPPING_ROUNDS)` using `objective="quantile"` and `eval_metric="quantile"` early stopping, and `predict_lgbm_quantiles(models, X) -> np.ndarray` returning row-wise sorted `(N, K)` predictions (`(N, 3)` for q10/q50/q90) supporting both `LGBMModel` and reloaded `Booster`.
- `aeroguard/train_lgbm.py`: extended `run_lgbm(..., quantile=True)` and CLI `--quantile` / `--no-quantile` (`argparse.BooleanOptionalAction`, default enabled) to fit and save `models/<subset>/lgbm_q10.txt`, `lgbm_q50.txt`, and `lgbm_q90.txt`, evaluate `model="lgbm_quantile"` (`q50` point metrics + raw `[q10, q90]` `coverage` and `mean_width`) on `val`, `test_last`, and `test_all` into `reports/metrics/lgbm_fd001.json` while keeping all `model="lgbm"` point records, and print a quantile Markdown table in CLI output.
- `tests/test_lgbm.py`: added `test_fit_and_predict_lgbm_quantiles_sorted_and_ordered` (synthetic quantile training, `q10 <= q50 <= q90` and `q10 <= q90`, reload exact equivalence, explicit crossing resolution, and input validation), updated `test_run_lgbm_persists_artifacts_metrics_and_figures_in_tmp` for both `lgbm` and `lgbm_quantile` artifacts/metrics, and added `test_run_lgbm_no_quantile_keeps_point_only` plus `--quantile`/`--no-quantile` CLI flag checks.
- `models/fd001/lgbm_q10.txt`, `models/fd001/lgbm_q50.txt`, `models/fd001/lgbm_q90.txt`, `reports/metrics/lgbm_fd001.json`, `reports/figures/lgbm_pred_vs_true_fd001.png`, `reports/figures/lgbm_feature_importance_fd001.png`: generated FD001 LightGBM quantile models (`best_iterations`: `q10=233`, `q50=417`, `q90=585`), updated metrics JSON with both `lgbm` and `lgbm_quantile` records, and verified regenerated figures.
- `docs/runs/T017_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion: 3 quantile model files exist; JSON contains both model ids; tests pass.
  - Status: met.
  - Evidence:
    - Model files in `models/fd001/`: `lgbm_q10.txt` (`355,033` B, 233 trees), `lgbm_q50.txt` (`631,814` B, 417 trees), `lgbm_q90.txt` (`850,901` B, 585 trees), alongside `lgbm_point.txt` (`176,417` B, 115 trees).
    - `reports/metrics/lgbm_fd001.json` contains both model ids `['lgbm', 'lgbm_quantile']`, each across `val` (`n=3160`), `test_last` (`n=100`), and `test_all` (`n=13096`).
    - Observed `lgbm_quantile` metrics (`q50` point + raw `[q10, q90]` interval):
      - `val`: `rmse=13.1291`, `mae=8.9298`, `coverage=0.6472`, `mean_width=26.6465`.
      - `test_last`: `rmse=13.7154`, `mae=10.1064`, `rmse_uncapped=14.4932`, `nasa_score_sum=323.1926`, `nasa_score_mean=3.2319`, `late_rate=0.65`, `coverage=0.73`, `mean_width=30.2976`.
      - `test_all`: `rmse=12.4125`, `mae=8.2678`, `rmse_uncapped=56.0648`, `coverage=0.6201`, `mean_width=25.6245`.
      - Point `lgbm` `test_last` remains `rmse=13.3045` (`mae=9.963`, `nasa_score_sum=277.794`).
    - Tests & lint: `tests/test_lgbm.py` (`7 passed in 12.65s`), full `pytest -q` (`66 passed in 17.70s`), `ruff check .` (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -c "import lightgbm as lgb, inspect; ..."` → 0 → checked `lightgbm==4.7.0` `LGBMRegressor.__init__` and `fit(..., eval_X, eval_y, eval_metric="quantile")` behavior
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm` (Verify) → 0 → trained `lgbm` (`best_iter=115`, `test_last RMSE=13.3045`) and `lgbm_quantile` (`q10=233`, `q50=417`, `q90=585`, `test_last q50 RMSE=13.7154`, raw `coverage=0.73`, `mean_width=30.2976`) in `4.60 s`
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/lgbm_fd001.json')); print(sorted({r['model'] for r in d['records']}))"` (Verify) → 0 → `['lgbm', 'lgbm_quantile']`
- `.\.venv\Scripts\python.exe -m pytest tests\test_lgbm.py -q` (initial test run after edit) → 1 → `1 failed, 6 passed` (`test_fit_and_predict_lgbm_quantiles_sorted_and_ordered` hit `250 < 250` because `alpha=0.9` with `lr=0.05` had not triggered early stopping within `250` trees; updated synthetic test parameters to `learning_rate=0.08, n_estimators=500, early_stopping_rounds=20`)
- `.\.venv\Scripts\python.exe -m pytest tests\test_lgbm.py -q` (post-fix) → 0 → `7 passed in 12.65s`
- `.\.venv\Scripts\python.exe -m ruff check .; Get-Item models\fd001\lgbm_*.txt | Select-Object Name, Length` (Gate + artifact check) → 0 → `All checks passed!`; verified `lgbm_point.txt` (176417 B), `lgbm_q10.txt` (355033 B), `lgbm_q50.txt` (631814 B), `lgbm_q90.txt` (850901 B)
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `66 passed in 17.70s`
- `Select-String -Path aeroguard\models\lgbm.py,aeroguard\train_lgbm.py -Pattern ...; git status --short` → 0 → verified no hard-coded SPEC constants outside `config.py` and clean git status of modified/new task files
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm --help` → 0 → verified `--subset` and `--quantile | --no-quantile` CLI options

## Decisions/deviations (also in DECISIONS.md)
- None. (`DEFAULT_LGBM_QUANTILES` derives `(0.10, 0.50, 0.90)` directly from `INTERVAL_LOW_Q`, `QUANTILES[MEDIAN_INDEX]`, and `INTERVAL_HIGH_Q` in `aeroguard/config.py`, and `--quantile` uses `argparse.BooleanOptionalAction` with `default=True`.)

## Fixes to earlier work
- None.

## Notes for next agent
- T017a is Audit checkpoint 1 (Phases 0–2). All Phase 0–2 artifacts are up to date (`66` pytest tests passing, `ruff check .` clean).
- For T024 (`calibrate.py`), `models/fd001/lgbm_q10.txt`, `lgbm_q50.txt`, `lgbm_q90.txt` can be loaded with `aeroguard.models.lgbm.load_booster` into `{0.10: ..., 0.50: ..., 0.90: ...}` and scored with `predict_lgbm_quantiles(models, X)` (returns sorted `(N, 3)` `[q10, q50, q90]` columns) before applying two-sided CQR (`fit_cqr_interval` / `apply_cqr_interval`). Note that raw `lgbm_quantile` under-covers on FD001 (`val=0.6472`, `test_last=0.73`, `test_all=0.6201`), which gives CQR clear room to calibrate in T024.
