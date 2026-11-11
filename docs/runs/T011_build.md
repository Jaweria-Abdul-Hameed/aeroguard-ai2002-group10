# T011 build report · round 1

## Files changed
- `aeroguard/datasets.py`: created module implementing the `PreparedData` dataclass (`subset`, `fit_on`, `features`, `scaler`, `splits` with `"train"`, `"val"`, `"calib"`, `"test"`, `"test_all"`, cached `tabular(split) -> pd.DataFrame` including `"holdout"` support, and `holdout() -> dict`) and `build_standard_dataset(subset="FD001", fit_on="FD001") -> PreparedData` fitting `StandardScaler` on `fit_on` train-split rows only and constructing aligned `X`, `y`, `y_uncapped`, and `meta` per split.
- `tests/test_datasets.py`: created 5 tests using a `scope="module"` fixture covering FD001 runtime (`< 10 s`), split window counts (`14407 + 3160 + 3064 = 20631`, `test=100`, `test_all=13096`), disjoint train/val/calib engine IDs, train-only scaling (`mean ≈ 0`, `std ≈ 1` within `1e-3` on scaled train rows vs non-zero val means), `y <= RUL_CAP` and exact `test` `y_uncapped == RUL_FD001.txt`, `tabular` caching and `holdout()` concatenation, and cross-subset `build_standard_dataset(subset="FD002", fit_on="FD001")` + error validation.
- `docs/runs/T011_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `build_standard_dataset()` runs in < 10 s; tests pass.
  - Status: met.
  - Evidence: Standalone timing of `build_standard_dataset()` measured `0.2207 s` (`< 10 s`) with split shapes `{'train': (14407, 30, 14), 'val': (3160, 30, 14), 'calib': (3064, 30, 14), 'test': (100, 30, 14), 'test_all': (13096, 30, 14)}`; `.\.venv\Scripts\python.exe -m pytest tests\test_datasets.py -q` passed (`5 passed in 3.30s`), `.\.venv\Scripts\python.exe -m pytest -q` passed (`42 passed in 3.98s`), and `.\.venv\Scripts\python.exe -m ruff check .` passed (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T011; Get-Content docs\AGENT_LOG.md -Tail 60; Get-ChildItem docs\runs\*_build.md | Sort-Object LastWriteTime | Select-Object -Last 3 Name, LastWriteTime` → 0 → displayed T011 specification, recent log entries through T010, and latest build reports
- `.\.venv\Scripts\python.exe -c "import time, sklearn, pandas, numpy; ..."` → 0 → checked `sklearn: 1.9.1 pandas: 3.1.1 numpy: 2.5.4` and benchmarked raw pipeline assembly (`elapsed: 1.7259`)
- `.\.venv\Scripts\python.exe -c "import numpy as np; ..."` → 0 → verified `train last-step max |mean|: 2.0500324e-06`, `train last-step max |std-1|: 2.4437904e-05`, `val last-step max |mean|: 0.12534086`, `val last-step min |mean|: 0.021935659`
- `.\.venv\Scripts\python.exe -m pytest tests\test_datasets.py -q` (Verify) → 0 → `5 passed in 3.30s`
- `.\.venv\Scripts\python.exe -c "from aeroguard.datasets import build_standard_dataset as b; p=b(); print({k: v['X'].shape for k, v in p.splits.items()})"` (Verify) → 0 → `{'train': (14407, 30, 14), 'val': (3160, 30, 14), 'calib': (3064, 30, 14), 'test': (100, 30, 14), 'test_all': (13096, 30, 14)}`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `42 passed in 3.98s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import inspect, time; from aeroguard.datasets import PreparedData, build_standard_dataset; ..."; git status --short; git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard; Get-CimInstance Win32_Process ...` → 0 → `elapsed: 0.2207`, `split_sum: 20631`, signatures verified, only `aeroguard/datasets.py` and `tests/test_datasets.py` untracked before writing build report, zero hard-coded constants outside `aeroguard/config.py`, zero lingering AeroGuard/Streamlit processes

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard.datasets` exports `PreparedData` and `build_standard_dataset(subset="FD001", fit_on="FD001")`; `PreparedData.splits` has keys `"train"`, `"val"`, `"calib"`, `"test"`, and `"test_all"`, each holding `"X"` (`float32`), `"y"` (`float32`, capped at `RUL_CAP`), `"y_uncapped"` (`float32`), and `"meta"` (`engine_id`, `cycle`).
- `PreparedData.tabular(split)` caches `window_features` DataFrames per split (including `"holdout"`), and `PreparedData.holdout()` concatenates `"val"` and `"calib"` in order with a reset `RangeIndex` on `"meta"`.
- `build_regime_dataset` (SPEC §13) is intentionally deferred to T031 after `aeroguard/regime.py` is implemented in T030.
