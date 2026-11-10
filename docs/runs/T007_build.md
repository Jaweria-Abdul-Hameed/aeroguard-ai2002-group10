# T007 build report · round 1

## Files changed
- `aeroguard/data.py`: created raw C-MAPSS data loaders (`load_raw`, `load_test_rul`) and RUL target builders (`add_train_targets`, `add_test_targets`) matching `docs/SPEC.md` §5 and §13 signatures, importing `DATA_RAW`, `RAW_COLUMNS`, `RUL_CAP`, and `SUBSETS` from `aeroguard.config`, with input/column validation, `FileNotFoundError` hint pointing to `scripts/download_data.py`, Google-style docstrings, type hints, and `logging`.
- `tests/test_data.py`: created 7 unit tests verifying FD001 train/test shapes and engine counts against `EXPECTED_ROWS`, zero NaNs, cycles starting at 1 and incrementing by 1, FD001 train lifetimes (min 128, max 362), `rul_raw == 0` at each training engine's last cycle, `rul <= RUL_CAP` (125), `load_test_rul` Series schema (`name="rul_last"`, index `engine_id` 1..100), hand-built 3-engine toy train targets, toy and real FD001 test-target alignment, and validation/error handling.
- `docs/runs/T007_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: All functions have docstrings and type hints; tests pass; ruff clean.
  - Status: met
  - Evidence: All public functions (`load_raw`, `load_test_rul`, `add_train_targets`, `add_test_targets`) and private helpers (`_validate_subset`, `_validate_target_inputs`) in `aeroguard/data.py` include type hints and Google-style docstrings; `.\.venv\Scripts\python.exe -m pytest tests\test_data.py -q` passed (`7 passed in 0.68s`); `.\.venv\Scripts\python.exe -m pytest -q` passed (`20 passed in 2.16s`); `.\.venv\Scripts\python.exe -m ruff check .` printed `All checks passed!`.
- Criterion 2: Steps 1–5 (loaders, targets, and tests matching SPEC §5 and §13 except T008 splits).
  - Status: met
  - Evidence: `load_raw` validates subset/split, parses whitespace-separated raw files (`sep=r"\s+"`, `header=None`), assigns `RAW_COLUMNS`, casts `engine_id`/`cycle` to `int`, sorts by `["engine_id", "cycle"]`, and resets index; `load_test_rul` returns integer `pd.Series` indexed `1..N` named `rul_last`; `add_train_targets` and `add_test_targets` compute integer `rul_raw` and capped `rul`; FD001 train verified at shape `(20631, 28)`, `d.rul.max() == 125`, `min == 128.0`, `max == 362.0`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T007; Get-Content docs/AGENT_LOG.md -Tail 60; Get-ChildItem docs/runs/*_build.md | Sort-Object Name | Select-Object -Last 3 -ExpandProperty Name` → 0 → read T007 task specification, recent agent log entries, and identified `T006_build.md` as most recent build report
- `.\.venv\Scripts\python.exe -m pytest tests\test_data.py -q` (Verify) → 0 → `7 passed in 0.68s`
- `.\.venv\Scripts\python.exe -c "from aeroguard.data import *; d=add_train_targets(load_raw('FD001','train')); print(d.shape, d.rul.max(), d.groupby('engine_id').cycle.max().describe())"` (Verify) → 0 → `(20631, 28) 125` with `count 100.000000`, `min 128.000000`, `max 362.000000`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `20 passed in 2.16s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git status --short; git diff; git grep -n -E "\b(125|30|0\.05|0\.95)\b" -- aeroguard; Get-CimInstance Win32_Process -Filter "Name like '%python%' or Name like '%streamlit%'" | Select-Object ProcessId, CommandLine` → 0 → only `aeroguard/data.py` and `tests/test_data.py` untracked, empty `git diff`, zero hard-coded constants outside `aeroguard/config.py`, and zero project Python/Streamlit processes running

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard/data.py` currently defines `__all__ = ["add_test_targets", "add_train_targets", "load_raw", "load_test_rul"]` because `from aeroguard.data import *` is used in CLI verification; when adding `split_engines`, `save_splits`, `load_splits`, `filter_engines`, and `get_splits` in T008, include them in `__all__` as well.
- `add_train_targets` and `add_test_targets` return copies rather than mutating the input DataFrame, with integer `rul_raw` and `rul` columns (`int64` on Windows) and `engine_id`-indexed `rul_last` mapping supporting subsets of engines.
