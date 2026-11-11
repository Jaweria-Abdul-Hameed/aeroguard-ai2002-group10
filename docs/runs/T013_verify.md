VERDICT: PASS
SUMMARY: Evaluation metrics module aeroguard/metrics.py implements all 10 SPEC §11/§13 functions accurately, passing all 7 tests in tests/test_metrics.py, all 49 tests in the full suite, and ruff with 0 findings.

## Re-run evidence (command → exit code → summary line)
- `python scripts/tasks.py show T013` → exit code 0 → verified T013 steps, acceptance criteria, and Verify command.
- `git status --short` → exit code 0 → only `aeroguard/metrics.py`, `tests/test_metrics.py`, and `docs/runs/T013_build.md` are untracked/added; `git diff` and `git diff -- tests` are empty.
- `git diff --stat` → exit code 0 → no tracked files modified or deleted.
- `.\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q` → exit code 0 → `7 passed in 0.09s`.
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code 0 → `49 passed in 3.79s`.
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code 0 → `All checks passed!`.
- `.\.venv\Scripts\python.exe -c "import inspect, aeroguard.metrics as m; print({n: str(inspect.signature(getattr(m, n))) for n in m.__all__})"` → exit code 0 → confirmed all 10 exported functions and signatures match `docs/SPEC.md` §13.
- `.\.venv\Scripts\python.exe -c "import math, numpy as np, aeroguard.metrics as m; print('rmse:', m.rmse([0,0],[3,4]) == math.sqrt(12.5)); print('nasa:', round(m.nasa_score_sum([13,25,0],[0,25,10]), 6)); print('pinball_3args:', m.pinball([1.0], np.array([[0.0]]), [0.1])); print('types:', type(m.rmse([1],[2])), type(m.point_metrics([1],[2])['n']))"` → exit code 0 → `rmse: True`, `nasa: 3.436564`, `pinball_3args: 0.1`, `types: <class 'float'> <class 'int'>`.
- `Select-String -Path aeroguard\metrics.py -Pattern '\b(125|30|0\.05|0\.95|15|40|0\.10|0\.90|0\.20)\b'` → exit code 0 → no hard-coded constants found; `QUANTILES` imported from `aeroguard.config`.
- `Get-Process | Where-Object { $_.ProcessName -match 'python|streamlit' }` → exit code 0 → only pre-existing unrelated `pythonw` (PID 10804, `Antigravity CDP\main.py`) running; no AeroGuard or Streamlit processes active.

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1 (`All formulas match SPEC §11 exactly; tests pass.`): PASS.
  - Formulas verified against `docs/SPEC.md` §11 and §8 in `aeroguard/metrics.py`:
    - `rmse` (lines 73–87) and `mae` (lines 90–104): standard RMSE and MAE after `np.asarray(..., dtype=float)`.
    - `nasa_score_sum` and `nasa_score_mean` (lines 61–70, 107–140): computes `d = yhat - y`, evaluates `expm1(-d/13)` when `d < 0` and `expm1(d/10)` when `d >= 0` (branch-masked to avoid overflow), returning sum and mean respectively.
    - `late_rate` (lines 143–159): returns fraction in `[0.0, 1.0]` of strictly late predictions (`yhat - y > 0.0`; `d == 0` is not counted as late).
    - `coverage` and `mean_width` (lines 162–195): inclusive `(y >= lo) & (y <= hi)` fraction and `mean(hi - lo)`.
    - `pinball` (lines 198–245): `max(tau * (y - q), (tau - 1) * (y - q))` averaged over all `(N, K)` entries, defaulting `quantiles=QUANTILES` from `aeroguard.config`, validating finite quantiles in `[0, 1]` and shape `(N, K)`.
    - `point_metrics` (lines 248–282) and `interval_metrics` (lines 285–312): return exact required keys (`n, rmse, mae, nasa_score_sum, nasa_score_mean, late_rate`, plus `rmse_uncapped` when `y_uncapped` is supplied; `coverage, mean_width`), with `ValueError` raised on empty inputs, non-1D arrays (or non-2D `Q`), and shape mismatches.
  - Tests verified in `tests/test_metrics.py` (7 tests, 49 total suite tests, all passing): covers hand-computed `rmse([0,0],[3,4]) = sqrt(12.5)`, `mae`, NASA `d = -13` (`e - 1`), `d = +10` (`e - 1`), `d = 0` (`0`), sum vs mean, `late_rate` on `d = [-1, 0, 2]` (`1/3`, `d = 0` excluded), inclusive `coverage` boundaries and `mean_width`, `pinball` at `tau = 0.1` (`y=1, yhat=0 -> 0.1`; `y=0, yhat=1 -> 0.9`) plus multi-quantile and default `QUANTILES`, `point_metrics`/`interval_metrics` schemas, and `ValueError` validation checks.
- Scope, SPEC §13, code quality, scientific integrity, and decisions check: PASS.
  - All 10 function signatures match `docs/SPEC.md` §13; `aeroguard/metrics.py` has module docstring, type hints, Google-style docstrings, and `logging` (`logger = logging.getLogger(__name__)`); no test-set usage, no figures generated, no new rows in `docs/DECISIONS.md`, and no existing tests modified or skipped.
