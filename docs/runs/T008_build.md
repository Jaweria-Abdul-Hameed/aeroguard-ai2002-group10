# T008 build report · round 1

## Files changed
- `aeroguard/data.py`: added `split_engines`, `save_splits`, `load_splits`, `filter_engines`, `get_splits`, and private `_validate_splits_dict` matching `docs/SPEC.md` §6 and §13, importing `DATA_PROCESSED`, `SEED`, and `SPLIT_FRACTIONS` from `aeroguard.config` and `load_json`/`save_json` from `aeroguard.utils`, and updated `__all__`.
- `data/processed/splits_fd001.json`: generated persisted FD001 engine-level splits (`train`: 70, `val`: 15, `calib`: 15).
- `data/processed/splits_fd002.json`: generated persisted FD002 engine-level splits (`train`: 182, `val`: 39, `calib`: 39).
- `tests/test_splits.py`: created 6 unit tests covering disjointness, union equality with all training engine IDs, FD001 (70/15/15) and FD002 (182/39/39) sizes, determinism, `save_splits`/`load_splits` JSON round-trip, `get_splits` create-then-load persistence, `filter_engines` subset filtering/copy semantics, and validation errors.
- `docs/runs/T008_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Both split files exist, committed, and tests pass.
  - Status: met (files exist and are trackable in git; committing is performed by the orchestrator per `AGENTS.md` §3 and §10 after verification).
  - Evidence: `data/processed/splits_fd001.json` (`{'train': 70, 'val': 15, 'calib': 15}`) and `data/processed/splits_fd002.json` (`{'train': 182, 'val': 39, 'calib': 39}`) exist on disk and appear untracked in `git status --short`; `.\.venv\Scripts\python.exe -m pytest tests\test_splits.py -q` passed (`6 passed in 1.94s`), `.\.venv\Scripts\python.exe -m pytest -q` passed (`26 passed in 2.03s`), and `.\.venv\Scripts\python.exe -m ruff check .` printed `All checks passed!`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T008; Get-ChildItem docs\runs\*_build.md | Sort-Object Name | Select-Object -Last 3` → 0 → displayed T008 task definition and listed recent build reports (`T005_build.md`..`T007_build.md`)
- `.\.venv\Scripts\python.exe -c "from aeroguard.data import get_splits; s1=get_splits('FD001'); s2=get_splits('FD002'); print('FD001:', {k: len(v) for k, v in s1.items()}); print('FD002:', {k: len(v) for k, v in s2.items()})"` → 0 → `FD001: {'train': 70, 'val': 15, 'calib': 15}` and `FD002: {'train': 182, 'val': 39, 'calib': 39}`
- `.\.venv\Scripts\python.exe -m pytest tests\test_splits.py -q` (Verify) → 0 → `6 passed in 1.94s`
- `.\.venv\Scripts\python.exe -c "from aeroguard.data import get_splits; s=get_splits('FD001'); print({k: len(v) for k, v in s.items()})"` (Verify) → 0 → `{'train': 70, 'val': 15, 'calib': 15}`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `26 passed in 2.03s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git status --short; git grep -n -E "\b(125|30|0\.05|0\.95|0\.70|0\.15|42)\b" -- aeroguard; Get-CimInstance Win32_Process -Filter "Name like '%python%' or Name like '%streamlit%'" | Select-Object ProcessId, CommandLine` → 0 → `M aeroguard/data.py`, `?? data/processed/splits_fd001.json`, `?? data/processed/splits_fd002.json`, `?? tests/test_splits.py`; zero hard-coded constants outside `aeroguard/config.py`; zero project Python/Streamlit processes running
- `.\.venv\Scripts\python.exe -c "import aeroguard.data as d; print(d.__all__)"` → 0 → verified all 9 public symbols exported in `aeroguard/data.py`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `get_splits("FD001")` and `get_splits("FD002")` load the persisted JSON files in `data/processed/splits_fd001.json` and `data/processed/splits_fd002.json`, returning `{"train": [...], "val": [...], "calib": [...]}` with disjoint sorted Python `int` engine IDs.
- `filter_engines(df, ids)` returns a copy with a clean 0-based `RangeIndex` preserving row order; use it in preprocessing and dataset preparation (`T009`–`T012`) so scalers and models never touch `val`, `calib`, or `test` rows during fitting.
