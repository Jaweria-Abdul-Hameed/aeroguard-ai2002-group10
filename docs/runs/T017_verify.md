VERDICT: PASS
SUMMARY: LightGBM quantile benchmark (M2q) passes all checks on FD001, persisting lgbm_q10.txt/lgbm_q50.txt/lgbm_q90.txt (233/417/585 trees) and lgbm_fd001.json with both ['lgbm', 'lgbm_quantile'] (test_last q50 RMSE 13.7154, raw coverage 0.7300, width 30.2976; point RMSE 13.3045), 66/66 pytest tests, and ruff clean.

## Re-run evidence
- `python scripts/tasks.py show T017` → `0` → Loaded T017 specification, acceptance criteria, and Verify commands.
- `git status --short; git diff --stat` → `0` → Confirmed only T017 files changed (`aeroguard/models/lgbm.py`, `aeroguard/train_lgbm.py`, `tests/test_lgbm.py`, `reports/metrics/lgbm_fd001.json`, `models/fd001/lgbm_q{10,50,90}.txt`, `docs/runs/T017_build.md`).
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm` (Verify) → `0` → Completed FD001 training in `3.36 s`: point `lgbm` `best_iteration=115`, `test_last RMSE=13.3045`; quantile `lgbm_quantile` `best_iterations={'q10': 233, 'q50': 417, 'q90': 585}`, `val RMSE=13.1291` (`coverage=0.6472`, `mean_width=26.6465`), `test_last RMSE=13.7154` (`mae=10.1064`, `rmse_uncapped=14.4932`, `nasa_score_sum=323.1926`, `coverage=0.73`, `mean_width=30.2976`), `test_all RMSE=12.4125` (`coverage=0.6201`, `mean_width=25.6245`).
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/lgbm_fd001.json')); print(sorted({r['model'] for r in d['records']}))"` (Verify) → `0` → `['lgbm', 'lgbm_quantile']`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `66 passed in 19.63s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m pytest tests\test_lgbm.py -q` → `0` → `7 passed in 13.20s`.
- `.\.venv\Scripts\python.exe -m aeroguard.train_lgbm --help` → `0` → Verified `--subset {FD001,FD002,FD003,FD004}` and `--quantile | --no-quantile` (default enabled).
- `.\.venv\Scripts\python.exe -c "from aeroguard.models.lgbm import load_booster; [print(f, load_booster(f).num_trees()) for f in ('models/fd001/lgbm_point.txt','models/fd001/lgbm_q10.txt','models/fd001/lgbm_q50.txt','models/fd001/lgbm_q90.txt')]"` → `0` → Confirmed saved booster tree counts (`115`, `233`, `417`, `585`).
- `.\.venv\Scripts\python.exe -c "import numpy as np, lightgbm as lgb; ... eval_metric='quantile' ..."` → `0` → Confirmed LightGBM `4.7.0` evaluates `valid_0['quantile']` during early stopping.
- `git grep -n -E "\b(125|30|0\.05|0\.1|0\.10|0\.5|0\.50|0\.9|0\.90|0\.95|15|40)\b" -- aeroguard/models/lgbm.py aeroguard/train_lgbm.py` → `0` → Only `DEFAULT_LGBM_PARAMS["learning_rate"]`, `DEFAULT_LGBM_GRID["num_leaves"]`, matplotlib styling constants, and docstrings matched; quantile defaults come from `aeroguard.config`.
- `Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit' } | Measure-Object | Select-Object -ExpandProperty Count` → `0` → `0` (no background Streamlit servers running).

## Acceptance criteria
- **3 quantile model files exist (`models/fd001/lgbm_q10.txt`, `lgbm_q50.txt`, `lgbm_q90.txt`)**: PASS — Verified on disk (`355,033` B / `233` trees, `631,814` B / `417` trees, `850,901` B / `585` trees) and reloaded cleanly via `load_booster`.
- **JSON (`reports/metrics/lgbm_fd001.json`) contains both model ids (`lgbm` and `lgbm_quantile`) with required metrics on `val`, `test_last`, and `test_all`**: PASS — Verified `sorted({r['model'] for r in d['records']}) == ['lgbm', 'lgbm_quantile']`; all 3 `lgbm` point records (`test_last rmse=13.3045`) are preserved and all 3 `lgbm_quantile` records contain `q50` point metrics plus raw `[q10, q90]` `coverage` (`0.6472` val, `0.73` test_last, `0.6201` test_all) and `mean_width` (`26.6465` val, `30.2976` test_last, `25.6245` test_all).
- **Tests pass (`tests/test_lgbm.py` covers quantile ordering/sorting and CLI integration; global gates pass)**: PASS — `tests/test_lgbm.py` (`7 passed in 13.20s`) tests `fit_lgbm_quantiles`, `predict_lgbm_quantiles` row-wise sorting (`q10 <= q50 <= q90`), crossing resolution, reload parity, validation errors, `run_lgbm` quantile/no-quantile artifacts, and CLI flags without deleting or weakening prior tests; full `pytest -q` (`66 passed in 19.63s`) and `ruff check .` (`All checks passed!`) pass.
- **SPEC compliance, scientific integrity, figures & decisions**: PASS — `DEFAULT_LGBM_QUANTILES` derives `(0.10, 0.50, 0.90)` from `aeroguard.config`, training/early-stopping uses `train`/`val` only (`calib` untouched, `test` evaluation-only), `test_last` RMSE (`13.3045` point, `13.7154` q50) lies within SPEC §11 `13–18` sanity range, both FD001 PNG figures were inspected and are readable 150-dpi plots, and `docs/DECISIONS.md` required no new deviations.

## Findings
None.
