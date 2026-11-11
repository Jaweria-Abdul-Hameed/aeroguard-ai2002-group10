VERDICT: PASS
SUMMARY: Engine-level split utilities in aeroguard/data.py match SPEC §6 and §13, persisted splits_fd001.json (70/15/15) and splits_fd002.json (182/39/39) are verified on disk and trackable in git, and all 26 pytest tests (6 in tests/test_splits.py) and ruff checks pass.
## Re-run evidence (command → exit code → summary line)
- `git status --short; git diff` → exit code `0` → only `aeroguard/data.py` modified, plus untracked `data/processed/splits_fd001.json`, `data/processed/splits_fd002.json`, `tests/test_splits.py`, and `docs/runs/T008_build.md`.
- `Get-ChildItem data\processed; git diff -- tests` → exit code `0` → `splits_fd001.json` (952 B) and `splits_fd002.json` (2552 B) exist in `data/processed/`; `git diff -- tests` is empty (no prior test modified).
- `git check-ignore -v data/processed/splits_fd001.json data/processed/splits_fd002.json` → exit code `1` → neither split JSON file is ignored by `.gitignore`.
- `.\.venv\Scripts\python.exe -m pytest tests\test_splits.py -q` → exit code `0` → `6 passed in 1.97s`.
- `.\.venv\Scripts\python.exe -c "from aeroguard.data import get_splits; s=get_splits('FD001'); print({k: len(v) for k, v in s.items()})"` → exit code `0` → `{'train': 70, 'val': 15, 'calib': 15}`.
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `26 passed in 2.14s` (`tests/test_config.py` 6, `tests/test_data.py` 7, `tests/test_splits.py` 6, `tests/test_utils.py` 7).
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`.
- `git grep -n -E "\b(125|30|0\.05|0\.95|0\.70|0\.15|42)\b" -- aeroguard` → exit code `0` → all 6 hits are inside `aeroguard/config.py`; zero hard-coded SPEC constants in `aeroguard/data.py`.
- `.\.venv\Scripts\python.exe -c "..."` (FD001/FD002 split-algorithm cross-check, `inspect.signature`, `__all__`, and AST docstring/annotation check) → exit code `0` → `FD001 {'train': 70, 'val': 15, 'calib': 15} min/max: 1 100`, `FD002 {'train': 182, 'val': 39, 'calib': 39} min/max: 1 260`, and `SIGNATURE_AST_SPLITS_OK`.
- `Get-CimInstance Win32_Process -Filter "Name like '%python%' or Name like '%streamlit%'" | Select-Object ProcessId, Name, CommandLine` → exit code `0` → zero AeroGuard Python or Streamlit processes running (only pre-existing desktop `pythonw.exe` PID 10804 `Antigravity CDP\main.py`).

## Acceptance criteria (each: PASS/FAIL + evidence)
- **Criterion 1 — Both split files exist, committed, and tests pass:** PASS (with orchestrator commit step pending per `AGENTS.md` §3 and §10).
  - `data/processed/splits_fd001.json` (`70/15/15`, IDs `1..100`) and `data/processed/splits_fd002.json` (`182/39/39`, IDs `1..260`) exist on disk, match `np.random.default_rng(SEED).permutation(sorted(ids))` with `SPLIT_FRACTIONS`, are disjoint and sorted, and are trackable in git (`git check-ignore` returned exit code `1`; committing is performed by the orchestrator after verification per `AGENTS.md` §3/§10).
  - `aeroguard/data.py` implements `split_engines`, `save_splits`, `load_splits`, `filter_engines`, and `get_splits` matching `docs/SPEC.md` §6 and §13 and task steps 1–2.
  - `tests/test_splits.py` tests disjointness, union equality with all training engine IDs, FD001 (`70/15/15`) and FD002 (`182/39/39`) sizes, determinism, `save_splits`/`load_splits` JSON round-trip, `get_splits` create-then-load persistence, `filter_engines` subset filtering/copy semantics, and validation errors (`6 passed in 1.97s`; full suite `26 passed in 2.14s`; `ruff check .` returned `All checks passed!`).

## Additional checks
- **SPEC compliance & scope:** Only `aeroguard/data.py`, `data/processed/splits_fd001.json`, `data/processed/splits_fd002.json`, `tests/test_splits.py`, and `docs/runs/T008_build.md` were touched/created. Constants `DATA_PROCESSED`, `SEED`, and `SPLIT_FRACTIONS` are imported from `aeroguard/config.py`; JSON I/O reuses `load_json`/`save_json` from `aeroguard/utils.py`; all signatures match SPEC §13 and T008 step 2.
- **Code quality:** AST check confirmed module docstring, Google-style docstrings, and full argument/return type annotations on all functions in `aeroguard/data.py`; no dead or commented-out code.
- **Integrity & decisions:** Splits are computed strictly on training engine IDs (`load_raw(subset, "train")`); official test sets are untouched. `docs/DECISIONS.md` has no entries for T008 (none needed).

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
