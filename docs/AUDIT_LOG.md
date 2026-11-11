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
