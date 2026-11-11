VERDICT: PASS
SUMMARY: Full FD001 Quantile 1D-CNN evaluation passes all checks (`test_last` RMSE=17.3194, raw [q10, q90] coverage=0.8200, NASA sum=493.0772, 100-row CSV and 3 150-dpi figures verified; 84/84 pytest tests and ruff clean).

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m aeroguard.evaluate_cnn --help` → 0 → displayed `--subset {FD001,FD002,FD003,FD004}` and `--checkpoint` CLI options.
- `.\.venv\Scripts\python.exe -m aeroguard.evaluate_cnn` → 0 → `INFO: Completed CNN evaluation on FD001 in 1.03 s (test_last RMSE=17.3194, coverage=0.8200)` and wrote `cnn_fd001.json`, `cnn_test_predictions_fd001.csv`, and 3 PNGs.
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/cnn_fd001.json')); print([(r['split'], r['rmse'], r.get('coverage')) for r in d['records']])"` → 0 → `[('val', 18.3518, 0.8203), ('calib', 20.1967, 0.7595), ('test_last', 17.3194, 0.82), ('test_all', 19.6152, 0.837)]`.
- `.\.venv\Scripts\python.exe -m pytest -v tests/test_evaluate_cnn.py` → 0 → `2 passed in 4.03s`.
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `84 passed in 22.63s` (up from 82 in T020; zero tests deleted, skipped, or weakened).
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`.
- Independent CSV, metric, and PNG verification (`aeroguard.metrics` + `PIL.Image` on `cnn_test_predictions_fd001.csv` and the 3 PNGs) → 0 → CSV shape `(100, 11)`, 0 NaNs, monotonic quantiles, exact metric match to `cnn_fd001.json` `test_last` (`rmse=17.3194`, `mae=14.0618`, `nasa_score_sum=493.0772`, `nasa_score_mean=4.9308`, `late_rate=0.44`, `rmse_uncapped=18.8593`, `coverage=0.82`, `mean_width=45.9967`, `pinball=3.9648`), and all 3 PNGs at 150 dpi.
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50)\b" -- aeroguard/evaluate_cnn.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`).
- `git status --short` / `git diff` / `git diff -- tests` → 0 → only T021 files added (`aeroguard/evaluate_cnn.py`, `tests/test_evaluate_cnn.py`, `reports/metrics/cnn_fd001.json`, `reports/metrics/cnn_test_predictions_fd001.csv`, `reports/figures/cnn_*.png`, `docs/runs/T021_build.md`); zero tracked files or existing tests modified.
- `Get-Process -Name python,streamlit -ErrorAction SilentlyContinue` → 1 → no background python or streamlit processes running.

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1 (Records for 4 splits in `reports/metrics/cnn_fd001.json` with `model="cnn_quantile"`, q50 point metrics, raw `[q10, q90]` `coverage`/`mean_width`, 7-quantile `pinball`, and `rmse_uncapped` on test splits): **PASS**.
  - `reports/metrics/cnn_fd001.json` records `seed=7`, `best_epoch=6`, `val_loss=0.0305`, and 4 `cnn_quantile` records:
    - `val` (`n=3160`): `rmse=18.3518`, `mae=14.5016`, `nasa_score_sum=15267.344`, `nasa_score_mean=4.8314`, `late_rate=0.3665`, `coverage=0.8203`, `mean_width=43.6131`, `pinball=3.818` (no `rmse_uncapped`).
    - `calib` (`n=3064`): `rmse=20.1967`, `mae=15.4293`, `nasa_score_sum=26996.3257`, `nasa_score_mean=8.8108`, `late_rate=0.3727`, `coverage=0.7595`, `mean_width=41.1752`, `pinball=4.2771` (no `rmse_uncapped`).
    - `test_last` (`n=100`): `rmse=17.3194`, `mae=14.0618`, `rmse_uncapped=18.8593`, `nasa_score_sum=493.0772`, `nasa_score_mean=4.9308`, `late_rate=0.44`, `coverage=0.82`, `mean_width=45.9967`, `pinball=3.9648` (matches T020 `cnn_seeds_fd001.json` seed 7 identically; `nasa_score_sum=493.0772` is inside SPEC §11 `200–800`, and `rmse=17.3194` matches the honest T020 result already verified against SPEC §11).
    - `test_all` (`n=13096`): `rmse=19.6152`, `mae=16.1928`, `rmse_uncapped=62.5224`, `nasa_score_sum=107348.8657`, `nasa_score_mean=8.1971`, `late_rate=0.239`, `coverage=0.837`, `mean_width=44.1291`, `pinball=4.0324`.
- Criterion 2 (3 figures: `cnn_pred_vs_true_fd001.png`, `cnn_error_hist_fd001.png`, `cnn_engine_trajectories_fd001.png`): **PASS**.
  - All 3 PNG files were opened visually and checked via PIL:
    - `reports/figures/cnn_pred_vs_true_fd001.png` (`1020x930`, 150 dpi): `test_last` predictions with `[q10, q90]` vertical error bars, `Ideal (y = x)` diagonal, title with `RMSE=17.32, Raw [q10, q90] Cov=82.0%`, labeled axes with `(cycles)`, legend, no overlapping text.
    - `reports/figures/cnn_error_hist_fd001.png` (`1170x750`, 150 dpi): `test_last` error histogram (`n=100`), vertical dashed line at `0`, red `"late →"` annotation, title with `Late=44.0%`, labeled axes, non-overlapping legend.
    - `reports/figures/cnn_engine_trajectories_fd001.png` (`2025x1380`, 150 dpi): 2x2 grid of 4 holdout engines (`[91, 35, 75, 67]`, verified in `splits_fd001.json` `val ∪ calib`, zero test engines touched) showing true RUL, `q50`, shaded `[q10, q90]` interval, and `PULL NOW` / `PLAN SOON` thresholds with clear titles, units, and legends.
- Criterion 3 (CSV `reports/metrics/cnn_test_predictions_fd001.csv` with 100 rows and columns `engine_id, cycle, y, y_uncapped, q05…q95`): **PASS**.
  - Verified shape `(100, 11)`, exact columns `['engine_id', 'cycle', 'y', 'y_uncapped', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95']`, 0 NaNs, monotonic quantiles across all 100 rows, and exact metric agreement with `cnn_fd001.json` `test_last`.
- Scope, SPEC compliance, code quality, tests, and decisions: **PASS**.
  - `aeroguard/evaluate_cnn.py` runs on CPU, uses `Agg` backend, imports all constants/paths from `aeroguard.config`, includes module and Google-style public docstrings with type hints, uses `logging` in library code (`print` only in `main()`), and never uses `test`/`test_all` for fitting, calibration, or selection.
  - `tests/test_evaluate_cnn.py` adds 2 behavioral tests verifying metric accuracy against `aeroguard.metrics`, CSV structure/monotonicity/predictions, PNG creation/150-dpi/handle cleanup, validation errors, `< 4` holdout trajectories, and CLI parsing/output.
  - `docs/DECISIONS.md` has no new entries (none required).
