# AeroGuard Audit Log

Independent re-verification checkpoints (`T017a`, `T028a`, `T043a`) conducted per `AGENTS.md` §14.

## T017a · Audit checkpoint 1 (Phases 0–2 · `T001`–`T017`)

- **Date:** 11 Nov 2026
- **Scope audited:** All 16 `[x]` `AGENT` tasks in `T001`–`T017` (`T001`–`T003`, `T005`–`T017`). (`T004` is a `HUMAN` task; spot-check of `docs/TEAM.md` confirmed only the 3 deferred `T048`/`T056` `TODO` lines remain.)
- **Global gates (re-run after all Verify commands):**
  - `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `66 passed in 17.76s`
  - `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`
- **Cross-cutting spot checks (`AGENTS.md` §14 step 4):**
  - **Hard-coded constants:** `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` returned only `aeroguard/config.py` definitions (`WINDOW = 30`, `RUL_CAP = 125`, `QUANTILES = ...`) plus `aeroguard/models/lgbm.py` (`learning_rate = 0.05` from SPEC §8, not a SPEC §3 constant). No hard-coded SPEC §3 constants or paths outside `aeroguard/config.py`.
  - **Docstrings:** Every module in `aeroguard/` and `scripts/` has a module docstring; every public class and function has type hints and Google-style docstrings (`ruff` `D` rules pass cleanly).
  - **Test-set integrity:** Official `test_FD00k` data is never used for training, scaling, hyperparameter selection, early stopping, or feature selection (`StandardScaler` fitted strictly on train-split rows; Ridge `alpha` and LightGBM grid/early-stopping use `val` only; `eda.py` computes sensor stds and correlations on `train`-split rows only).
  - **Test quality:** All 11 test files (`66` tests) assert real behavior (hand-computed metrics/features, shape/dtype invariants, leakage checks, deterministic splits, reload equivalence, error handling).
  - **Visual figure check:** All 8 generated PNGs (`6` `eda_*.png`, `2` `lgbm_*.png`) inspected directly; all are 150-dpi, readable, and properly labeled.
- **Reopened tasks:** None.

| Task | Verify re-run | Matches note? | Scope OK? | Issues | Action |
|---|---|---|---|---|---|
| `T001` | PASS (`true`, branch `main`, 15 `.gitignore` patterns, skeleton dirs present) | Yes | Yes (`2c67394`) | None | Keep `[x]` |
| `T002` | PASS (`Python 3.14.6`, `check_env.py` → `ENV OK (device: cuda)`, `torch==2.11.0+cu128` on RTX 5060 `sm_120`, exact pins match) | Yes | Yes (`4617af5`) | None | Keep `[x]` |
| `T003` | PASS (`config.py` matches SPEC §3–§4, `test_config.py` + `test_utils.py` `13 passed`, `ruff` clean) | Yes | Yes (`ca94de2`) | None | Keep `[x]` |
| `T005` | PASS (`README.md` has all 9 `## ` sections, valid PowerShell commands, 0 metric numbers, matches §12 tree) | Yes | Yes (`342ff45`) | None | Keep `[x]` |
| `T006` | PASS (`download_data.py --verify-only` → `DATA OK`, all 12 files match `EXPECTED_ROWS`, `git status --short data` clean) | Yes | Yes (`d823136`) | None | Keep `[x]` |
| `T007` | PASS (`test_data.py` `7 passed`, FD001 train shape `(20631, 28)`, max capped RUL `125`, lifetimes `128–362`, mean `206.31`) | Yes | Yes (`0bd77e0`) | None | Keep `[x]` |
| `T008` | PASS (`test_splits.py` `6 passed`, `get_splits('FD001')` → `70/15/15`, FD002 `182/39/39`) | Yes | Yes (`38efc83`) | None | Keep `[x]` |
| `T009` | PASS (`test_preprocessing.py` `6 passed`, `(20631, 30, 14)` `float32` windows `< 5 s`) | Yes | Yes (`632e669`) | None | Keep `[x]` |
| `T010` | PASS (`test_features.py` `5 passed`, 56 feature-major summary columns `< 2 s`) | Yes | Yes (`ee2936d`) | None | Keep `[x]` |
| `T011` | PASS (`test_datasets.py` `5 passed`, `train=(14407,30,14)`, `val=(3160,30,14)`, `calib=(3064,30,14)`, `test=(100,30,14)`, `test_all=(13096,30,14)`) | Yes | Yes (`a019879`) | None | Keep `[x]` |
| `T012` | PASS (`eda.py` → drop check `[1, 5, 6, 10, 16, 18, 19] == config` `match=True`, 6 PNGs 150 dpi, `eda_summary.json` matches `DATASET.md`) | Yes | Yes (`fc37b5e`) | None | Keep `[x]` |
| `T013` | PASS (`test_metrics.py` `7 passed`, all 10 SPEC §11/§13 metrics verified) | Yes | Yes (`95902d7`) | None | Keep `[x]` |
| `T014` | PASS (`test_evaluation.py` `5 passed`, SPEC §12 records/tables and Agg plotting verified) | Yes | Yes (`329efce`) | None | Keep `[x]` |
| `T015` | PASS (`train_baselines` → `mean_baseline test_last RMSE=41.9148`, `ridge alpha=0.1 test_last RMSE=16.1956`; `test_baselines.py` `5 passed`) | Yes | Yes (`b393616`) | None | Keep `[x]` |
| `T016` | PASS (`train_lgbm` → `num_leaves=15, min_child_samples=50, best_iter=115`, `val RMSE=12.5136`, `test_last RMSE=13.3045`; `test_lgbm.py` `7 passed`) | Yes | Yes (`cc48a37`) | None | Keep `[x]` |
| `T017` | PASS (`train_lgbm` → `['lgbm', 'lgbm_quantile']`, `q10/q50/q90` `233/417/585` trees, `test_last q50 RMSE=13.7154`, raw coverage `0.7300`, width `30.2976`) | Yes | Yes (`8b28598`) | None | Keep `[x]` |

## T028a · Audit checkpoint 2 (Phases 3–4 · `T018`–`T028`)

- **Date:** 11 Nov 2026
- **Scope audited:** All 11 `[x]` `AGENT` tasks in `T018`–`T028` (`T018`–`T028`).
- **Global gates (re-run after all Verify commands):**
  - `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `126 passed in 27.54s`
  - `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`
- **Independent numerical reproduction (T028a requirement):**
  - Re-derived 4 numbers from raw prediction files using an independent script without importing `aeroguard.metrics`:
    1. `cnn_quantile.test_last.rmse`: `17.3194` (from `reports/metrics/cnn_test_predictions_fd001.csv`, $\sqrt{\frac{1}{N}\sum (q_{50} - y)^2}$)
    2. `cnn_quantile.test_last.coverage`: `0.8200` (from `reports/metrics/cnn_test_predictions_fd001.csv`, $\frac{1}{N}\sum \mathbf{1}(q_{10} \le y \le q_{90})$)
    3. `cnn_quantile.test_last.nasa_score_sum`: `493.0772` (from `reports/metrics/cnn_test_predictions_fd001.csv`, asymmetric NASA exponential loss)
    4. `policy.by_r.1.mean_wasted_cycles`: `16.1667` (from `reports/metrics/policy_fd001.json`, `total_wasted_cycles / n_engines = 485.0 / 30`)
  - All 4 numbers independently computed match `reports/metrics/summary.json` exactly to 4 decimal places.
- **Test-set integrity check (T028a requirement):**
  - Comprehensive scan of all Python files in `aeroguard/` (`Select-String -Path aeroguard\*.py -Pattern "test"`) confirmed that **no code path fits, tunes, early-stops, or calibrates on `test` or `test_all`**:
    - `aeroguard/datasets.py`: `StandardScaler` is fitted strictly on `train` split rows; test splits are transformed only.
    - `aeroguard/train_baselines.py`: Ridge `alpha` grid is tuned strictly on `val` RMSE; test splits are evaluated only post-fit.
    - `aeroguard/train_lgbm.py`: LightGBM hyperparameter grid search and early stopping evaluate `val` loss only; test splits are evaluated only post-fit.
    - `aeroguard/train_cnn.py`: CNN training loop, learning rate scheduling, early stopping, and seed selection evaluate `val_loss` only; test splits are evaluated only post-selection.
    - `aeroguard/calibrate.py`: Conformal nonconformity scores and lower-quantile shifts are fitted strictly on `calib` split rows; test splits are evaluated only post-calibration.
    - `aeroguard/evaluate_decisions.py`: Fixed decision rule evaluation over a pre-defined R grid; no parameters fitted or tuned on test splits.
    - `aeroguard/run_policy.py`: Policy simulation is executed exclusively on `holdout` engines (the 30 `val` + `calib` engines from training data); test engines are never touched.
- **Cross-cutting spot checks (`AGENTS.md` §14 step 4):**
  - **Hard-coded constants:** `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` returned only `aeroguard/config.py` definitions (`WINDOW = 30`, `RUL_CAP = 125`, `QUANTILES = ...`), docstrings/comments, and LightGBM default `learning_rate = 0.05` from SPEC §8. Zero hard-coded magic constants or paths outside `aeroguard/config.py`.
  - **Docstrings:** All modules and public functions have Google-style docstrings and type hints; `ruff` clean.
  - **Test quality:** All 18 test files (`126` tests) assert real behavior (hand-computed metrics, pinball loss equations, CQR coverage invariance, monotonic quantile outputs, early-stopping checks, policy cost equations).
  - **Visual figure check:** All 11 generated PNGs (`cnn_training_curves_fd001.png`, `cnn_pred_vs_true_fd001.png`, `cnn_error_hist_fd001.png`, `cnn_engine_trajectories_fd001.png`, `cnn_mse_training_curves_fd001.png`, `calibration_coverage_fd001.png`, `quantile_reliability_fd001.png`, `decision_confusion_fd001.png`, `decision_vs_R_fd001.png`, `policy_tradeoff_fd001.png`, `policy_cost_fd001.png`) inspected directly; all are 150-dpi, properly labeled, and legible.
- **Reopened tasks:** None.

| Task | Verify re-run | Matches note? | Scope OK? | Issues | Action |
|---|---|---|---|---|---|
| `T018` | PASS (`pytest tests/test_cnn.py` `8 passed`, `count_parameters(QuantileCNN(14))` → `41447`) | Yes | Yes (`55c04a0`) | None | Keep `[x]` |
| `T019` | PASS (`train_cnn --seeds 42 --max-epochs 2 --no-save` → final/best `val_loss=0.035568/0.035449` on `cuda`, `test_train_cnn.py` `8 passed`, `models/` clean) | Yes | Yes (`919d2fe`) | None | Keep `[x]` |
| `T020` | PASS (`cnn.pt` 174,428 bytes, `cnn_seeds_fd001.json` seeds `[42, 7, 2026]`, best seed `7` `test_last RMSE=17.3194`, aggregate `18.1719`) | Yes | Yes (`75aa446`) | None | Keep `[x]` |
| `T021` | PASS (`cnn_test_predictions_fd001.csv` 100 rows, `cnn_fd001.json` `test_last RMSE=17.3194`, raw cov `0.8200`, NASA sum `493.0772`, 3 PNGs) | Yes | Yes (`cbfe9eb`) | None | Keep `[x]` |
| `T022` | PASS (`cnn.pt` SHA256 `150742FA...6021` unchanged, `cnn_mse.pt` seed 42 `test_last RMSE=22.1918` vs `17.3194`, delta `+4.8724`) | Yes | Yes (`5edddee`) | None | Keep `[x]` |
| `T023` | PASS (`test_calibration.py` `6 passed`, N(0,1) CQR coverage `0.7961`, lower-quantile rates `0.0457/0.0945/0.2530`) | Yes | Yes (`7c7a70f`) | None | Keep `[x]` |
| `T024` | PASS (`calibrate` → `n_calib=3064`, CNN `s_interval=1.8597`, LGBM `s_interval=2.2063`, both models `test_last` cal cov `0.8600`, 2 PNGs) | Yes | Yes (`e773c16`) | None | Keep `[x]` |
| `T025` | PASS (`test_decision.py` `14 passed`, cost-aware decision rules and thresholds verified) | Yes | Yes (`196f730`) | None | Keep `[x]` |
| `T026` | PASS (`evaluate_decisions` → `test_last` late rate `0.4400 -> 0.1700 -> 0.0200` across `R = 1, 5, 20`, `critical_miss_rate = 0.0000`, 2 PNGs) | Yes | Yes (`761b5b8`) | None | Keep `[x]` |
| `T027` | PASS (`test_policy.py` `10 passed`, `run_policy` → 0 holdout failures across all R, mean wasted `16.1667` at R=1 vs Oracle `15.00`, R*=1 optimal, 2 PNGs) | Yes | Yes (`4e5ce75`) | None | Keep `[x]` |
| `T028` | PASS (`summarize` → `summary.json` generated for 6 models, 5 Markdown tables in `reports/tables/`, `RESULTS_NOTES.md` with 14 bullets and 55 citations) | Yes | Yes (`f5ac5ed`) | None | Keep `[x]` |

