# T009 build report · round 1

## Files changed
- `aeroguard/preprocessing.py`: implemented `fit_scaler`, `apply_scaler`, `make_windows`, plus private helpers `_validate_feature_columns` and `_window_engine`, matching `docs/SPEC.md` §7 (items 3 and 5) and §13, using `WINDOW` from `aeroguard.config` and `numpy.lib.stride_tricks.sliding_window_view` for per-engine replicate-left-padded vectorised windowing.
- `tests/test_preprocessing.py`: added 6 tests covering (a) train-only scaler fitting and shifted test frame mean, (b) 5-cycle / window-3 replicate left-padding and label alignment, (c) multi-engine non-mixing, (d) FD001 train all-cycle window count and `< 5 s` speed, (e) `last_only=True` on toy data and FD001 test engines, and (f) `float32` dtypes, `None`/missing `label_col` NaN behavior, `window=1`, empty inputs, and validation errors.
- `docs/runs/T009_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Building FD001 train windows takes < 5 s; tests pass.
  - Status: met.
  - Evidence: `make_windows` on all 20,631 FD001 train rows (`shape=(20631, 30, 14)`, `float32`) completed in `0.0438s` (`< 5.0 s`), asserted inside `test_fd001_train_all_cycle_windows_count_speed_and_dtype`; `.\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q` passed (`6 passed in 3.02s`), `.\.venv\Scripts\python.exe -m pytest -q` passed (`32 passed in 3.09s`), and `.\.venv\Scripts\python.exe -m ruff check .` printed `All checks passed!`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/tasks.py show T009; Get-ChildItem docs/runs/ | Sort-Object Name` → 0 → displayed T009 task definition and listed `docs/runs/` reports through `T008_verify.md`
- `.\.venv\Scripts\python.exe -c "import sklearn, numpy, pandas; from sklearn.preprocessing import StandardScaler; from numpy.lib.stride_tricks import sliding_window_view; print('sklearn:', sklearn.__version__, 'numpy:', numpy.__version__, 'pandas:', pandas.__version__); help(StandardScaler.transform); help(sliding_window_view)"` → 0 → verified installed APIs (`sklearn: 1.9.1 numpy: 2.5.4 pandas: 3.1.1`)
- `.\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q` (Verify) → 0 → `6 passed in 3.02s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `32 passed in 3.09s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import time, inspect; ... make_windows(scaled, FEATURES_14) ..."` → 0 → `FD001 make_windows: 0.0438s shape=(20631, 30, 14) dtype=float32 y_dtype=float32 meta_cols=['engine_id', 'cycle']` and verified exact §13 signatures
- `git status --short; git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard; Get-CimInstance Win32_Process ...` → 0 → only `aeroguard/preprocessing.py` and `tests/test_preprocessing.py` added; zero hard-coded constants outside `aeroguard/config.py`; zero project Python/Streamlit processes running

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard.preprocessing` exports `fit_scaler`, `apply_scaler`, and `make_windows` with the exact signatures from `docs/SPEC.md` §13; `make_windows` handles `label_col=None` or a missing `label_col` by returning a `float32` NaN array for `y`, which is convenient for unlabeled inference data.
- `fit_scaler` and `apply_scaler` pass `df[list(features)]` directly to `StandardScaler` so scikit-learn validates feature names consistently across train and downstream splits without feature-name warnings.
