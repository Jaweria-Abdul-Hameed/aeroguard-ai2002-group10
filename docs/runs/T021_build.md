# T021 build report · round 1

## Files changed
- `aeroguard/evaluate_cnn.py` (created): CLI and evaluation runner (`run_evaluate_cnn`, `plot_holdout_trajectories`, `parse_args`, `main`) that loads `models/fd001/cnn.pt` (`QuantileCNN`, selected seed `7`), evaluates `val`, `calib`, `test` (`test_last`), and `test_all` on CPU with `model="cnn_quantile"`, computes q50 point metrics, raw `[q10, q90]` `coverage`/`mean_width`, 7-quantile `pinball`, and `rmse_uncapped` on test splits, writes `reports/metrics/cnn_fd001.json` and `reports/metrics/cnn_test_predictions_fd001.csv`, and generates the three 150-dpi figures.
- `tests/test_evaluate_cnn.py` (created): 2 unit tests (`test_run_evaluate_cnn_persists_records_csv_and_figures`, `test_evaluate_cnn_validation_errors_and_cli`) covering 4-split metric accuracy against hand-computed `metrics.*` helpers, `rmse_uncapped` placement, CSV columns/row count/monotonic quantiles, checkpoint validation errors, 2×2 trajectory plotting (including `< 4` engines), and CLI `parse_args`/`main`.
- `reports/metrics/cnn_fd001.json` (created): 1,711 bytes; 4 evaluation records (`val`, `calib`, `test_last`, `test_all`) for `model="cnn_quantile"` (`seed=7`, `best_epoch=6`, `val_loss=0.0305`).
- `reports/metrics/cnn_test_predictions_fd001.csv` (created): 14,723 bytes; 100 rows × 11 columns (`engine_id, cycle, y, y_uncapped, q05, q10, q25, q50, q75, q90, q95`).
- `reports/figures/cnn_pred_vs_true_fd001.png` (created): 112,274 bytes; 150-dpi `test_last` predicted vs. true RUL with `[q10, q90]` error bars and `y = x` line (visually inspected via `read_file`).
- `reports/figures/cnn_error_hist_fd001.png` (created): 44,360 bytes; 150-dpi `test_last` prediction error histogram (`d = q50 - y`) with zero line and `late →` annotation (visually inspected via `read_file`).
- `reports/figures/cnn_engine_trajectories_fd001.png` (created): 516,734 bytes; 150-dpi 2×2 grid of four holdout engines (`[91, 35, 75, 67]`) over full life showing true RUL, `q50`, raw `[q10, q90]` band, and `PULL NOW` / `PLAN SOON` thresholds (visually inspected via `read_file`).
- `docs/runs/T021_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Records for 4 splits (`val`, `calib`, `test_last`, `test_all`) with `model="cnn_quantile"`, q50 point metrics, raw `[q10, q90]` `coverage`/`mean_width`, 7-quantile `pinball`, and `rmse_uncapped` on test splits → `reports/metrics/cnn_fd001.json`.
  - Status: met.
  - Evidence: `reports/metrics/cnn_fd001.json` contains 4 records for `model="cnn_quantile"`:
    - `val` (`n=3160`): `rmse=18.3518`, `mae=14.5016`, `nasa_score_sum=15267.344`, `nasa_score_mean=4.8314`, `late_rate=0.3665`, `coverage=0.8203`, `mean_width=43.6131`, `pinball=3.818`.
    - `calib` (`n=3064`): `rmse=20.1967`, `mae=15.4293`, `nasa_score_sum=26996.3257`, `nasa_score_mean=8.8108`, `late_rate=0.3727`, `coverage=0.7595`, `mean_width=41.1752`, `pinball=4.2771`.
    - `test_last` (`n=100`): `rmse=17.3194`, `mae=14.0618`, `rmse_uncapped=18.8593`, `nasa_score_sum=493.0772`, `nasa_score_mean=4.9308`, `late_rate=0.44`, `coverage=0.82`, `mean_width=45.9967`, `pinball=3.9648` (matches T020 seed `7` `test_last` record exactly).
    - `test_all` (`n=13096`): `rmse=19.6152`, `mae=16.1928`, `rmse_uncapped=62.5224`, `nasa_score_sum=107348.8657`, `nasa_score_mean=8.1971`, `late_rate=0.239`, `coverage=0.837`, `mean_width=44.1291`, `pinball=4.0324`.
- Criterion 2: 3 figures (`cnn_pred_vs_true_fd001.png`, `cnn_error_hist_fd001.png`, `cnn_engine_trajectories_fd001.png`).
  - Status: met.
  - Evidence: All 3 PNG files exist under `reports/figures/` at 150 dpi and were opened directly with `read_file`; each displays clear titles (no clipping), axis labels with units, legends, and expected data (`test_last` error bars and error histogram, plus 2×2 trajectories for holdout engines `[91, 35, 75, 67]` spanning lifetimes 135–313 cycles).
- Criterion 3: CSV (`reports/metrics/cnn_test_predictions_fd001.csv`) with 100 rows and columns `(engine_id, cycle, y, y_uncapped, q05…q95)`.
  - Status: met.
  - Evidence: Verified shape `(100, 11)` and exact columns `['engine_id', 'cycle', 'y', 'y_uncapped', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95']`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -m aeroguard.evaluate_cnn` (Verify) → 0 → `Completed CNN evaluation on FD001 in 0.98 s (test_last RMSE=17.3194, coverage=0.8200)`; saved `cnn_fd001.json`, `cnn_test_predictions_fd001.csv`, and 3 PNGs
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_fd001.json')); print([(r['split'], r['rmse'], r.get('coverage')) for r in d['records']])"` (Verify) → 0 → `[('val', 18.3518, 0.8203), ('calib', 20.1967, 0.7595), ('test_last', 17.3194, 0.82), ('test_all', 19.6152, 0.837)]`
- `.\.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_csv('reports/metrics/cnn_test_predictions_fd001.csv'); print('shape:', df.shape, 'cols:', list(df.columns))"` → 0 → `shape: (100, 11) cols: ['engine_id', 'cycle', 'y', 'y_uncapped', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95']`
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50)\b" -- aeroguard/evaluate_cnn.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`)
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `84 passed in 23.56s`

## Decisions/deviations (also in DECISIONS.md)
- None (selected the 4 holdout engines `[91, 35, 75, 67]` deterministically by evenly spacing indices across `(lifetime, engine_id)` of the `val ∪ calib` holdout engines so short-, medium-, and long-lived trajectories are all shown without touching the test set).

## Fixes to earlier work
- None.

## Notes for next agent
- T022 (MSE ablation) should check `reports/metrics/cnn_fd001.json` for the quantile `q50` `test_last` RMSE (`17.3194`) when comparing `cnn_quantile` vs `cnn_mse`, and remember `train_cnn --kind mse` already writes `models/fd001/cnn_mse.pt` without touching `cnn.pt`.
- `reports/metrics/cnn_test_predictions_fd001.csv` is saved with full-precision CPU predictions from `models/fd001/cnn.pt` (`engine_id, cycle, y, y_uncapped, q05..q95`, 100 rows) for T034's `tests/test_inference.py` consistency check.
- `aeroguard/evaluate_cnn.py` runs in `0.98 s` on CPU and is ready to be invoked in `scripts/run_all.py` (T044).
