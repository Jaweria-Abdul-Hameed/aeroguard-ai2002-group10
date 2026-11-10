VERDICT: PASS
SUMMARY: Raw C-MAPSS loaders and RUL target builders in aeroguard/data.py match SPEC §5 and §13, FD001 train returns shape (20631, 28) with max capped RUL 125 and engine lifetimes min 128 / max 362 cycles, and all 20 pytest tests (7 in tests/test_data.py) and ruff checks pass.
## Re-run evidence (command → exit code → summary line)
- `git status --short` and `git diff` and `git diff -- tests` → exit code `0` → `git diff` and `git diff -- tests` are empty; only `aeroguard/data.py`, `tests/test_data.py`, and `docs/runs/T007_build.md` are new/untracked.
- `.\.venv\Scripts\python.exe -m pytest tests\test_data.py -q` → exit code `0` → `7 passed in 0.68s`.
- `.\.venv\Scripts\python.exe -c "from aeroguard.data import *; d=add_train_targets(load_raw('FD001','train')); print(d.shape, d.rul.max(), d.groupby('engine_id').cycle.max().describe())"` → exit code `0` → `(20631, 28) 125` with `count 100.000000`, `mean 206.310000`, `std 46.342749`, `min 128.000000`, `25% 177.000000`, `50% 199.000000`, `75% 229.250000`, `max 362.000000`.
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `20 passed in 2.25s`.
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`.
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40)\b" -- aeroguard` → exit code `0` → all matches are inside `aeroguard/config.py`; zero hard-coded SPEC constants in `aeroguard/data.py`.
- `.\.venv\Scripts\python.exe -c "..."` (FD001–FD004 subset contract, `inspect.signature`, AST docstring/annotation check, and validation edge-case check) → exit code `0` → verified FD001 `(20631, 28)`/`(13096, 28)`/`100`, FD002 `(53759, 28)`/`(33991, 28)`/`259`, FD003 `(24720, 28)`/`(16596, 28)`/`100`, FD004 `(61249, 28)`/`(41214, 28)`/`248` with zero NaNs and `SIGNATURE_AST_EDGECASE_OK`.
- `Get-CimInstance Win32_Process -Filter "Name like '%python%' or Name like '%streamlit%'" | Select-Object ProcessId, CommandLine` → exit code `0` → zero AeroGuard Python or Streamlit processes running (only pre-existing IDE `pythonw.exe` PID 10804).

## Acceptance criteria (each: PASS/FAIL + evidence)
- **Criterion 1 — All functions have docstrings and type hints; tests pass; ruff clean:** PASS. AST and `inspect.signature` checks confirm module docstring, Google-style docstrings, and full parameter/return type annotations on all functions (`load_raw`, `load_test_rul`, `add_train_targets`, `add_test_targets`, `_validate_subset`, `_validate_target_inputs`) in `aeroguard/data.py`; `pytest tests\test_data.py -q` passed (`7 passed in 0.68s`), `pytest -q` passed (`20 passed in 2.25s`), and `ruff check .` returned `All checks passed!`.
- **Criterion 2 — Steps 1–5 (`load_raw`, `load_test_rul`, `add_train_targets`, `add_test_targets`, `tests/test_data.py`) matching SPEC §5 and §13:** PASS.
  - `load_raw(subset: str, split: str) -> pd.DataFrame` validates inputs, raises `FileNotFoundError` with `scripts/download_data.py` hint when missing, reads with `sep=r"\s+"` and `header=None`, checks 26 columns, assigns `RAW_COLUMNS`, casts `engine_id`/`cycle` to `int`, sorts by `["engine_id", "cycle"]`, and resets index.
  - `load_test_rul(subset: str) -> pd.Series` returns integer Series named `"rul_last"` indexed `1..N` (`engine_id`).
  - `add_train_targets(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame` and `add_test_targets(df: pd.DataFrame, rul_last: pd.Series, cap: int = RUL_CAP) -> pd.DataFrame` return copies with integer `rul_raw` and capped `rul` columns matching SPEC §5.
  - `tests/test_data.py` verifies FD001 train/test shapes and engine counts against `EXPECTED_ROWS`, zero NaNs, contiguous `1..T` cycles per engine, `rul_raw == 0` at each training engine's last cycle, `rul <= RUL_CAP` (125), FD001 train lifetimes min 128 / max 362, `load_test_rul` schema, hand-computed 3-engine toy train targets, toy and real FD001 test-target alignment, and validation error handling.

## Additional checks
- **SPEC compliance & scope:** Only `aeroguard/data.py`, `tests/test_data.py`, and `docs/runs/T007_build.md` were created; `aeroguard/data.py` imports `DATA_RAW`, `RAW_COLUMNS`, `RUL_CAP`, `SUBSETS` from `aeroguard/config.py`, uses `logging`, and matches SPEC §12–§13.
- **Integrity & decisions:** No test-set fitting/tuning/calibration; `docs/DECISIONS.md` has no entries for T007 (none needed).

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
