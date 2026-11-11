VERDICT: PASS
SUMMARY: Scaling and per-engine vectorised sliding-window preprocessing in `aeroguard/preprocessing.py` matches SPEC §7 and §13, builds all 20,631 FD001 train windows of shape `(20631, 30, 14)` (`float32`) in 0.0512 s (< 5 s), and passes all pytest (6/6 task tests, 32/32 full suite) and ruff checks.

## Re-run evidence (command → exit code → summary line)
- `git status --short` → 0 → `?? aeroguard/preprocessing.py`, `?? docs/runs/T009_build.md`, `?? tests/test_preprocessing.py` (only T009 files added)
- `git diff` and `git diff -- tests` → 0 → no existing tracked files or tests modified, skipped, or weakened
- `.\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q` (Verify) → 0 → `6 passed in 2.95s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `32 passed in 3.05s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import inspect, time; ... make_windows(scaled, FEATURES_14) ..."` → 0 → verified exact SPEC §13 signatures for `fit_scaler`, `apply_scaler`, `make_windows`; FD001 train `make_windows` completed in `0.0512s` with `shape=(20631, 30, 14)`, `X_dtype=float32`, `y_shape=(20631,)`, `y_dtype=float32`, `meta_shape=(20631, 2)`, `meta_cols=['engine_id', 'cycle']`, `meta_dtypes={'engine_id': dtype('int64'), 'cycle': dtype('int64')}`
- `.\.venv\Scripts\python.exe -c "... edge cases ..."` → 0 → verified integer feature scaling to `float32` and 1-row engine windowing (`n1w1_last: (1, 1, 1) float32`, `n1w3_all: (1, 3, 1)`, `n1w3_last: (1, 3, 1)`)
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard` → 0 → all matches only inside `aeroguard/config.py`
- `Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|streamlit' }` → 0 → zero AeroGuard/Streamlit processes running (only external desktop `Antigravity CDP\main.py`)

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1: Building FD001 train windows takes < 5 s; tests pass.
  - Status: PASS
  - Evidence: Re-running `make_windows` on scaled FD001 train data (20,631 rows, 14 features, `WINDOW=30`) took `0.0512s` (< 5.0 s), producing `X` `(20631, 30, 14)` `float32`, `y` `(20631,)` `float32`, and `meta` `['engine_id', 'cycle']`. `.\.venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -q` passed (`6 passed in 2.95s`), covering (a) train-only `fit_scaler` and shifted test-frame means, (b) 5-cycle / window-3 replicate left-padding and last-row labels with out-of-order cycle sorting, (c) multi-engine isolation, (d) FD001 all-cycle count and < 5 s performance, (e) `last_only=True` on toy and FD001 test engines (scaler fitted only on FD001 train split), and (f) `float32` dtypes, `None`/missing `label_col` NaNs, `window=1`, empty DataFrames, and input validation errors. Both global gates (`pytest -q`: `32 passed in 3.05s`; `ruff check .`: `All checks passed!`) passed.

## Compliance & quality checks
- SPEC §7 items 3 & 5 and §13 signatures: PASS — `fit_scaler`, `apply_scaler`, `make_windows` match SPEC §13 exactly, import `WINDOW` from `aeroguard.config`, use `sliding_window_view` per cycle-sorted engine group with replicate left-padding, and return contiguous `float32` arrays plus `meta[engine_id, cycle]`.
- Scientific integrity: PASS — `StandardScaler` in tests is fitted strictly on train-split rows (`splits["train"]`) and never on validation/calibration/test rows; no fabricated metrics or doc/report/app changes.
- Code quality: PASS — module docstring, Google-style docstrings with type hints on all public functions, private helper docstrings, `logging` logger (no `print`), no dead/commented-out code, no hard-coded constants outside `aeroguard/config.py`.
- `docs/DECISIONS.md`: No new entries for T009 (none required).
- `docs/HUMAN_REVIEW.md`: No human-review items needed for T009.

## Findings
None.
