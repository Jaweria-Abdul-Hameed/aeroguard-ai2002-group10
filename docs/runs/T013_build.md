# T013 build report · round 1

## Files changed
- `aeroguard/metrics.py`: implemented `rmse`, `mae`, `nasa_score_sum`, `nasa_score_mean`, `late_rate`, `coverage`, `mean_width`, `pinball` (defaulting `quantiles=QUANTILES` from `aeroguard.config`), `point_metrics`, and `interval_metrics` with `np.asarray(..., dtype=float)` conversion, strict 1D / 2D shape and non-empty validation (`ValueError`), module/function Google-style docstrings, type annotations, and `logging`.
- `tests/test_metrics.py`: created 7 unit tests verifying hand-computed `rmse([0,0],[3,4]) = sqrt(12.5)` and `mae`, NASA PHM08 score branches (`d = -13` -> `e - 1`, `d = +10` -> `e - 1`, `d = 0` -> `0`, sum vs. mean), `late_rate` (`d = [-1, 0, 2]` -> `1/3`, `d = 0` not late), inclusive `coverage` boundaries and `mean_width`, `pinball` hand-computed cases (`tau = 0.1`: `y=1, yhat=0 -> 0.1`, `y=0, yhat=1 -> 0.9`, multi-quantile, default `QUANTILES`), `point_metrics`/`interval_metrics` dict schemas (with and without `y_uncapped`), and `ValueError` checks on shape mismatch, wrong dimensions, empty arrays, and out-of-range quantiles.
- `docs/runs/T013_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: All formulas match SPEC §11 exactly; tests pass.
  - Status: met.
  - Evidence: All 10 metric functions in `aeroguard/metrics.py` implement the exact formulas and signatures in `docs/SPEC.md` §11 and §13 (`d = yhat - y` for NASA score and `late_rate`; `max(tau * (y - q), (tau - 1) * (y - q))` for `pinball`; inclusive `lo <= y <= hi` for `coverage`; optional `rmse_uncapped` in `point_metrics`); `.\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q` passed (`7 passed in 0.09s`), `.\.venv\Scripts\python.exe -m pytest -q` passed (`49 passed in 3.82s`), and `.\.venv\Scripts\python.exe -m ruff check .` passed (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T013; Get-ChildItem docs/runs/*_build.md | Sort-Object LastWriteTime -Descending | Select-Object -First 3 Name, LastWriteTime` → 0 → read T013 specification and located recent build reports (`T012_build.md`, `T011_build.md`, `T010_build.md`)
- `.\.venv\Scripts\python.exe -c "import numpy as np, pytest; print('numpy:', np.__version__, 'pytest:', pytest.__version__)"` → 0 → `numpy: 2.5.4 pytest: 9.2.0`
- `.\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q; .\.venv\Scripts\python.exe -m pytest -q; .\.venv\Scripts\python.exe -m ruff check .` → 0 (from trailing `ruff`; earlier `pytest` steps failed before fixture fix) → caught typo in `test_point_metrics_and_interval_metrics_dicts` (`hi` covered all 3 points instead of 2/3; `1 failed, 6 passed` in task suite, `1 failed, 48 passed` full suite, `All checks passed!` in ruff); fixed `lo`/`hi` test fixture in `tests/test_metrics.py`
- `.\.venv\Scripts\python.exe -m pytest tests\test_metrics.py -q` (Verify) → 0 → `7 passed in 0.09s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `49 passed in 3.82s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import inspect; import aeroguard.metrics as m; print({n: str(inspect.signature(getattr(m, n))) for n in m.__all__})"` → 0 → verified all 10 exported signatures match `docs/SPEC.md` §13
- `git status --short` → 0 → verified only `aeroguard/metrics.py` and `tests/test_metrics.py` (plus `docs/runs/T013_build.md`) added

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard/metrics.py` is ready for `aeroguard/evaluation.py` (T014) and `pinball_loss` cross-check in `tests/test_cnn.py` (T018). Note that `metrics.pinball(y, Q, quantiles=QUANTILES)` expects `y` of shape `(N,)` and `Q` of shape `(N, K)` in matching units, and `point_metrics` / `interval_metrics` return unrounded Python floats/int (`evaluation.make_record` handles SPEC §12 4-dp rounding).
