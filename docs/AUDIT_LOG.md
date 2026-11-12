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

## T043a · Audit checkpoint 3 (Phases 5–6 · `T029`–`T043`)

- **Date:** 12 Nov 2026
- **Scope audited:** All 15 `[x]` `AGENT` tasks in Phases 5–6 (`T029`–`T043`).
- **Global gates (re-run after all Verify commands):**
  - `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `219 passed in 58.68s`
  - `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`
- **Independent numerical reproduction & cross-verification (T043a requirement):**
  - **Model Performance Tab audit:** All 6 evaluation sections in Tab 3 verified against underlying metrics JSON artifacts (`summary.json`, `calibration_fd001.json`, `decision_fd001.json`, `policy_fd001.json`, `cross_condition.json`, `explain_fd001.json`) using automated end-to-end AppTest harness (`scratch/verify_model_perf_tables.py`). 0 discrepancies found across 42 tabular cells and metrics:
    1. *Section 1 (Benchmark Models):* All 6 models match `summary.json` (CNN RMSE 17.32, LGBM 13.30, Ridge 16.20, Mean Baseline 41.91, LGBM Quantile 13.72, CNN MSE Ablation 22.19).
    2. *Section 2 (Uncertainty Calibration):* All 12 rows match `calibration_fd001.json` (CNN val/test_last/test_all raw coverage 82.0%/82.0%/83.7% -> calibrated 85.5%/86.0%/87.0%; LGBM raw 64.7%/73.0%/62.0% -> calibrated 84.5%/86.0%/83.7%).
    3. *Section 3 (Decision Quality):* All rows match `decision_fd001.json` (Accuracy 88.0%/86.0%/75.0%, F1 0.7615/0.7292/0.5827, PULL NOW Recall 70.0%/100.0%/100.0%, Critical Miss Rate 0.00% across all R).
    4. *Section 4 (Policy Simulation):* All 5 strategies match `policy_fd001.json` (Oracle 15.00 cycles, LGBM 15.80 cycles, 1D-CNN R=1 16.17 cycles, R=5 26.57 cycles, R=20 37.60 cycles, 0 failures across all policies).
    5. *Section 5 (Cross-Condition Transfer):* All 12 rows match `cross_condition.json` (FD002 zero-shot CNN RMSE 7563.06 cycles -> regime-aware 16.96 cycles; FD004 zero-shot 7548.37 cycles -> regime-aware 38.66 cycles; LGBM FD002 48.57 -> 14.23 cycles, FD004 47.41 -> 22.32 cycles).
    6. *Section 6 (Explainability Consensus):* Spearman $\rho = 0.0901$ ($p = 0.7593$); Top-5 sensors match `explain_fd001.json` (CNN `sensor_4, 14, 17, 21, 13`; LGBM `sensor_4, 11, 3, 17, 9`; consensus top sensor is `sensor_4` [T50]).
  - **Multi-tab R-sweep audit:** Exercised all 4 tabs across cost ratios $R \in \{1.0, 5.0, 20.0\}$ (`scratch/verify_all_tabs_r_sweep.py`). Verified fleet action re-ranking and monotonically increasing PULL NOW allocations (10 -> 19 -> 24 engines) matching decision theory and `decision_fd001.json`.
  - **Live Streamlit server verification:** Launched background app on port 8501, verified HTTP 200 OK and `/_stcore/health` response, verified demo engines, and terminated background process cleanly with 0 lingering processes.
- **Cross-cutting spot checks (`AGENTS.md` §14 step 4):**
  - **Hard-coded constants:** `git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard` confirmed 0 hard-coded magic constants or paths outside `aeroguard/config.py`. Hits correspond exclusively to config definitions, docstrings, LightGBM learning rate hyperparameter (SPEC §8), figure layout widths, or UI styling attributes.
  - **Docstrings:** All modules and public functions across `aeroguard/`, `scripts/`, and `tests/` contain type hints and Google-style docstrings (`ruff` docstring checks pass).
  - **Test-set integrity:** Verified zero leakage or tuning on test sets across `cross_condition.py`, `regime.py`, `train_regime.py`, `explain.py`, `explain_report.py`, `inference.py`, and `app.py`. Scalers fitted strictly on training data; evaluation on `test_last` is read-only post-fit.
  - **Test quality:** All 219 tests assert concrete behavior (numerical bounds, exact formulas, invariants, edge cases). No trivial assertions.
  - **Visual figure check:** All 10 Phase 5 figures and diagrams (`cross_condition_zero_shot.png`, `domain_shift_sensor11.png`, `regime_clusters_fd002.png`, `cross_condition_comparison.png`, `shap_summary_fd001.png`, `shap_sensor_importance_fd001.png`, `cnn_permutation_importance_fd001.png`, `importance_comparison_fd001.png`, `pipeline_diagram.png`, `cnn_architecture.png`, `decision_flow.png`) inspected directly; all are 150-dpi, properly labeled, legible, and uncorrupted.
- **Reopened tasks:** None.

| Task | Verify re-run | Matches note? | Scope OK? | Issues | Action |
|---|---|---|---|---|---|
| `T029` | PASS (`cross_condition` → FD002 CNN RMSE 7563.06 cycles vs FD001 17.32 cycles, LGBM 48.57 cycles vs 13.30 cycles; 2 PNGs, JSON) | Yes | Yes (`29ca9db`) | None | Keep `[x]` |
| `T030` | PASS (`test_regime.py` 10 passed, `regime --report` → silhouette score 0.9971 on FD002, transfer dist 0.0018 on FD004) | Yes | Yes (`479f316`) | None | Keep `[x]` |
| `T031` | PASS (`train_regime` in 13.01s on cuda, `summarize` updated, 7 artifacts in `models/fd002_regime`, FD002 CNN RMSE 16.96, FD004 38.66 cycles) | Yes | Yes (`e929a2b`) | None | Keep `[x]` |
| `T032` | PASS (`test_explain.py` 6 passed in 3.27s, TreeSHAP + CNN permutation importance verified) | Yes | Yes (`ec294b4`) | None | Keep `[x]` |
| `T033` | PASS (`explain_report` in 1.83s, rho=0.0901, top-5 sensors match: CNN sensor_4/14/17/21/13, LGBM sensor_4/11/3/17/9; 4 PNGs) | Yes | Yes (`1418847`) | None | Keep `[x]` |
| `T034` | PASS (`test_inference.py` 17 passed, `predict_fleet` 100 engines in 0.08s << 3.0s threshold) | Yes | Yes (`b546b3e`) | None | Keep `[x]` |
| `T035` | PASS (`make_samples.py` generated 6 CSVs + README.md in `data/sample/`, valid actions at R=5.0 match documented outcomes) | Yes | Yes (`c034c49`) | None | Keep `[x]` |
| `T036` | PASS (`test_app.py` 15 passed in 21.29s, theme and 4 tabs verified) | Yes | Yes (`8c7e0b9`) | None | Keep `[x]` |
| `T037` | PASS (`test_app.py` Tab 1 tests pass, all 3 actions verified on Holdout Eng 7 cycles 1/178/259) | Yes | Yes (`a23b4c6`) | None | Keep `[x]` |
| `T038` | PASS (`test_app.py` Tab 2 tests pass, 100-engine fleet ranking and CSV export verified) | Yes | Yes (`9db69b7`) | None | Keep `[x]` |
| `T039` | PASS (`test_app.py` Tab 3 tests pass, all 6 evaluation sections match metrics JSONs) | Yes | Yes (`6d2a9c5`) | None | Keep `[x]` |
| `T040` | PASS (`make_diagrams.py` generated 3 publication-quality PNG diagrams at 150 dpi, > 400 KB each) | Yes | Yes (`78483e9`) | None | Keep `[x]` |
| `T041` | PASS (`test_app.py` Tab 4 tests pass, diagrams, LaTeX formulas, TEAM.md parsing verified) | Yes | Yes (`a047f40`) | None | Keep `[x]` |
| `T042` | PASS (`test_upload_cases.py` 16 passed in 4.12s, upload edge cases produce readable errors) | Yes | Yes (`2d502ff`) | None | Keep `[x]` |
| `T043` | PASS (Full test suite 219 passed in 58.68s, `docs/APP_GUIDE.md` complete with verified demo engines) | Yes | Yes (`9cbf62c`) | None | Keep `[x]` |

