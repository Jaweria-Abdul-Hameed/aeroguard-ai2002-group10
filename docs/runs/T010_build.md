# T010 build report · round 1

## Files changed
- `aeroguard/features.py`: created module implementing `feature_columns(feature_names) -> list[str]` and fully vectorised `window_features(X, feature_names) -> pd.DataFrame` (`mean`, `std` with `ddof=0`, closed-form OLS `slope` over `x = 0..W-1`, and `last`, ordered feature-major; `# noqa: N803` preserves the binding `X` parameter name from `docs/SPEC.md` §13 under ruff rule `N803`).
- `tests/test_features.py`: added 5 tests covering feature-major column ordering and 56-column `FEATURES_14` expansion, hand-computed linear (`2x + 1`) and constant windows, cross-check against `numpy.polyfit` on noisy batches, edge cases (`W=1`, `N=0`, validation errors), and all 20,631 FD001 train windows runtime/shape/finiteness.
- `docs/runs/T010_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Tests pass; features for all FD001 train windows computed in < 2 s.
  - Status: met.
  - Evidence: `.\.venv\Scripts\python.exe -m pytest tests\test_features.py -q` passed (`5 passed in 3.09s`), including `test_fd001_all_train_windows_features_speed_and_shape` asserting `elapsed < 2.0`; standalone benchmark measured `window_features` on all 20,631 FD001 train windows (`shape=(20631, 56)`) in `0.1392s`. Full gates passed (`37 passed in 3.68s`, `ruff check .` → `All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T010; Get-Content docs/AGENT_LOG.md -Tail 40; Get-ChildItem docs/runs/*_build.md | Sort-Object Name | Select-Object -Last 3 Name` → 0 → displayed T010 task spec, recent log entries through T009, and latest build report filenames
- `.\.venv\Scripts\python.exe -c "import numpy, pandas; print('numpy:', numpy.__version__, 'pandas:', pandas.__version__); help(pandas.DataFrame)" | Select-Object -First 25` → 1 (pipe closed by `Select-Object -First 25`) → printed `numpy: 2.5.4 pandas: 3.1.1` and `DataFrame` signature
- `.\.venv\Scripts\python.exe -m ruff --version; ...` → 0 → verified `ruff 0.17.4` behavior on `N803` for uppercase `X`
- `.\.venv\Scripts\python.exe -m pytest tests\test_features.py -q` (Verify) → 0 → `5 passed in 3.09s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `37 passed in 3.68s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "... window_features(X,FEATURES_14) ..."` → 0 → `elapsed=0.1392s shape=(20631, 56) cols=56 first4=['sensor_2_mean', 'sensor_2_std', 'sensor_2_slope', 'sensor_2_last'] sig=(X: 'np.ndarray', feature_names: 'Sequence[str]') -> 'pd.DataFrame' sig_cols=(feature_names: 'Sequence[str]') -> 'list[str]'`
- `git status --short; git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard; Get-CimInstance Win32_Process ...` → 0 → only `aeroguard/features.py` and `tests/test_features.py` untracked; zero hard-coded constants outside `aeroguard/config.py`; zero running AeroGuard python/streamlit processes

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard.features` exports `window_features(X, feature_names)` and `feature_columns(feature_names)` matching `docs/SPEC.md` §7.6 and §13; output DataFrames have `float64` columns in feature-major `<feature>_mean, <feature>_std, <feature>_slope, <feature>_last` order (56 columns for `FEATURES_14`).
- `window_features` centers `X` once in `float64` before computing `std(ddof=0)` and `slope` (returning `0.0` slope when `width == 1`), so `PreparedData.tabular(split)` in T011 can call it directly on any non-empty or empty `(N, W, F)` array from `make_windows`.
