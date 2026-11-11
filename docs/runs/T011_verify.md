VERDICT: PASS
SUMMARY: Prepared dataset builder in `aeroguard/datasets.py` (`PreparedData` and `build_standard_dataset`) matches SPEC §6, §7, and §13, runs in 0.2054 s (< 10 s) producing FD001 splits `train=(14407, 30, 14)`, `val=(3160, 30, 14)`, `calib=(3064, 30, 14)`, `test=(100, 30, 14)`, and `test_all=(13096, 30, 14)`, and passes all pytest (5/5 task tests, 42/42 full suite) and ruff gates.

## Re-run evidence (command → exit code → summary line)
- `git status --short` → 0 → `?? aeroguard/datasets.py`, `?? docs/runs/T011_build.md`, `?? tests/test_datasets.py` (only T011 files untracked)
- `git diff` → 0 → no output (no existing tracked files modified)
- `git diff --cached` → 0 → no output (nothing staged)
- `git diff -- tests` → 0 → no output (no existing tests deleted, skipped, or weakened)
- `.\.venv\Scripts\python.exe -m pytest tests\test_datasets.py -q` (Verify) → 0 → `5 passed in 3.53s`
- `.\.venv\Scripts\python.exe -c "from aeroguard.datasets import build_standard_dataset as b; p=b(); print({k: v['X'].shape for k, v in p.splits.items()})"` (Verify) → 0 → `{'train': (14407, 30, 14), 'val': (3160, 30, 14), 'calib': (3064, 30, 14), 'test': (100, 30, 14), 'test_all': (13096, 30, 14)}`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `42 passed in 4.17s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "... build_standard_dataset() ..."` (independent timing, signature, scaler train-only fit, and row-by-row `X`/`y`/`y_uncapped`/`meta` alignment check across `train`, `val`, `calib`, `test`, and `test_all`) → 0 → `elapsed=0.2054s`, `sig: (subset: 'str' = 'FD001', fit_on: 'str' = 'FD001') -> 'PreparedData'`, `dataclass fields: ['subset', 'fit_on', 'features', 'scaler', 'splits', '_tabular_cache']`, `train_max_abs_mean: 2.0500324353633914e-06`, `train_max_abs_std_diff: 2.4437904357910156e-05`, `val_max_abs_mean: 0.12534086406230927`, `val_min_abs_mean: 0.021935658529400826`, `ALL_INVARIANTS_OK`
- `Select-String -Path aeroguard\*.py -Exclude config.py -Pattern '\b(125|30|0\.05|0\.95|15|40|42)\b'` → 0 → hits only inside `aeroguard\config.py` (zero hard-coded constants in `aeroguard\datasets.py`)
- `Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'streamlit|aeroguard' } | Select-Object ProcessId, Name, CommandLine` → 0 → zero lingering Streamlit or AeroGuard processes

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1: `build_standard_dataset()` runs in < 10 s; tests pass.
  - Status: PASS
  - Evidence: Standalone `build_standard_dataset()` completed in `0.2054s` (< 10 s) and `test_fd001_split_shapes_runtime_and_disjoint_engines` asserts `elapsed < 10.0`. `.\.venv\Scripts\python.exe -m pytest tests\test_datasets.py -q` passed (`5 passed in 3.53s`) with a `scope="module"` `fd001_bundle` fixture verifying: (1) split keys (`train`, `val`, `calib`, `test`, `test_all`), array keys (`X`, `y`, `y_uncapped`, `meta`), `float32` dtypes, shapes summing to `14407 + 3160 + 3064 = 20631` (`EXPECTED_ROWS["FD001"]["train"]`), `test` having 100 windows, `test_all` having 13096 windows, and disjoint engine IDs across `train`/`val`/`calib`; (2) train-only scaling (`mean` within `1e-3` of 0 and `std` within `1e-3` of 1 on train last-step rows; val means not forced to 0); (3) `0 <= y <= RUL_CAP` (`125`) and exact equality of `test` `y_uncapped` with `RUL_FD001.txt`; (4) `PreparedData.tabular(split)` caching (identity check), `PreparedData.holdout()` concatenation and `RangeIndex`, `tabular("holdout")`, and `KeyError` validation; and (5) cross-subset `build_standard_dataset(subset="FD002", fit_on="FD001")` plus `ValueError` validation on invalid subset names. Both global gates (`pytest -q`: `42 passed in 4.17s`; `ruff check .`: `All checks passed!`) passed.

## Compliance & quality checks
- SPEC §6, §7, §12 & §13 compliance: PASS — `aeroguard/datasets.py` implements `PreparedData` (`subset`, `fit_on`, `features`, `scaler`, `splits`, `tabular(split) -> pd.DataFrame`, `holdout() -> dict`) and `build_standard_dataset(subset: str = "FD001", fit_on: str = "FD001") -> PreparedData` matching SPEC §13 (`build_regime_dataset` is scoped to T031 after T030 `aeroguard/regime.py`). Constants (`FEATURES_14`, `RUL_CAP`, `SUBSETS`, `WINDOW`) are imported from `aeroguard.config`.
- Scientific integrity: PASS — `StandardScaler` is fitted strictly on `fit_on` train-split rows (`scaler.mean_` and `scaler.scale_` match `fit_scaler` on `train` split only and differ from full-train fit); `test` and `test_all` align row-for-row with `RUL_<subset>.txt` and `add_test_targets`, with zero test-set leakage into scaling or splitting.
- Code quality: PASS — module docstring, dataclass/attribute docstring, Google-style docstrings with Args/Returns/Raises on public methods/functions, type hints throughout, `logging.getLogger(__name__)` without `print`, and no dead or commented-out code.
- `docs/DECISIONS.md`: No new entries for T011 (none required).
- `docs/HUMAN_REVIEW.md`: No human-review items needed for T011.

## Findings
None.
