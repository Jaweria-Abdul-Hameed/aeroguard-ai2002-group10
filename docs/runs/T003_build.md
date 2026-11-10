# T003 build report · round 1

## Files changed
- `pyproject.toml`: created project metadata (`name = "aeroguard"`, `version = "1.0.0"`, `requires-python = ">=3.11"`), `[tool.ruff]` (`line-length = 100`, `target-version = "py311"`, `extend-exclude = [".venv", "report/build", "dist"]`), `[tool.ruff.lint]` (`select = ["E", "F", "W", "I", "B", "UP", "N", "D"]`, `ignore = ["D105", "D107"]`, Google pydocstyle convention, `"tests/*" = ["D"]`), and `[tool.pytest.ini_options]` (`testpaths = ["tests"]`, `pythonpath = ["."]`, `addopts = "-ra"`, `markers = ["slow: long-running test"]`).
- `aeroguard/config.py`: created central configuration constants, paths (`ROOT`, `DATA_RAW`, `DATA_PROCESSED`, `DATA_SAMPLE`, `MODELS_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, `METRICS_DIR`, `TABLES_DIR`, `SCREENSHOTS_DIR`), `RAW_COLUMNS` (26 columns), `SENSOR_INFO` (21 sensors), `SUBSETS`, `EXPECTED_ROWS`, and `FIG_DPI = 150` matching `docs/SPEC.md` §3–§4.
- `aeroguard/utils.py`: created reproducibility, device, directory, timestamp, rounding, and JSON helpers (`set_seed`, `get_device`, `ensure_dir`, `save_json`, `load_json`, `update_json`, `round_floats`, `timestamp`).
- `tests/test_config.py`: created unit tests verifying all SPEC §3 constants, quantile ordering and `MEDIAN_INDEX`, `FEATURES_14` vs `FD001_DROP_SENSORS`, thresholds, `ACTIONS`/`ACTION_COLORS`, `RAW_COLUMNS` uniqueness, `SENSOR_INFO`, `EXPECTED_ROWS`, and all paths under `ROOT`.
- `tests/test_utils.py`: created unit tests verifying `save_json`/`load_json` round-trip with NumPy scalars/arrays/keys and `Path` values, `update_json` create/merge/error handling, `set_seed` reproducibility (`random`, `numpy`, `torch`, cuDNN flags), `get_device` (`AEROGUARD_DEVICE=cpu` and `prefer_gpu`), `round_floats`, `timestamp`, and `ensure_dir`.
- `aeroguard/__init__.py`: wrapped line 4 (`101 > 100` chars) to satisfy the newly configured `ruff` `E501` line-length rule.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `config.py` matches SPEC §3 exactly (agent must diff values against SPEC by reading both).
  - Status: met
  - Evidence: Read `docs/SPEC.md` §3–§4 and `aeroguard/config.py` in full and ran a Python equality check across all 27 SPEC §3/T003 constants (`MISMATCHES: []`, exit 0); `aeroguard.config` import check printed `30 125 (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95) 14 C:\Users\mohsi\Desktop\Ai Project`.
- Criterion 2: pytest and ruff gates pass.
  - Status: met
  - Evidence: `.\.venv\Scripts\python.exe -m pytest -q` exited 0 (`13 passed in 1.71s`) and `.\.venv\Scripts\python.exe -m ruff check .` exited 0 (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T003; Get-ChildItem docs\runs\` → 0 → printed T003 task spec and listed existing `T001`/`T002` run reports
- `.\.venv\Scripts\python.exe -c "import torch, numpy, pytest, importlib.metadata; print('torch:', torch.__version__, 'numpy:', numpy.__version__, 'pytest:', pytest.__version__, 'ruff:', importlib.metadata.version('ruff')); help(torch.cuda.manual_seed_all)"` → 0 → `torch: 2.11.0+cu128 numpy: 2.5.4 pytest: 9.2.0 ruff: 0.17.4`
- `.\.venv\Scripts\python.exe -c "import numpy as np, datetime as dt; print(isinstance(np.int64(1), np.integer), isinstance(np.float32(1.0), np.floating), isinstance(np.bool_(True), np.bool_), isinstance(np.array([1]), np.ndarray)); print(dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))"` → 0 → `True True True True` and ISO timestamp check
- `.\.venv\Scripts\python.exe -c "import inspect, torch; print(inspect.getsource(torch.cuda.manual_seed_all)); print(round(float('nan'), 4))"` → 0 → inspected `torch.cuda.manual_seed_all` and `round(nan)` behavior
- `.\.venv\Scripts\python.exe -m ruff check .` (before `aeroguard/__init__.py` line-wrap fix) → 1 → `Found 1 error.` (`aeroguard\__init__.py:4:101: E501 Line too long (101 > 100)`)
- `.\.venv\Scripts\python.exe -c "import aeroguard.config as c; print(c.WINDOW, c.RUL_CAP, c.QUANTILES, len(c.FEATURES_14), c.ROOT)"` (Verify) → 0 → `30 125 (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95) 14 C:\Users\mohsi\Desktop\Ai Project`
- `.\.venv\Scripts\python.exe -m pytest -q` (Verify / Gate) → 0 → `13 passed in 1.71s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Verify / Gate) → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe -c "import aeroguard.config as c; ... print('MISMATCHES:', mismatches)"` → 0 → `MISMATCHES: []`
- `git status --short; Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='streamlit.exe'" | Where-Object { $_.CommandLine -like '*Ai Project*' -or $_.ExecutablePath -like '*Ai Project*' } | Select-Object ProcessId,Name,CommandLine` → 0 → modified `aeroguard/__init__.py`, untracked `aeroguard/config.py`, `aeroguard/utils.py`, `pyproject.toml`, `tests/test_config.py`, `tests/test_utils.py`, and no running AeroGuard python/streamlit processes

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- `aeroguard/__init__.py` (created in T001): line 4 in the module docstring was 101 characters, which triggered `E501 Line too long (101 > 100)` once `pyproject.toml` configured `ruff` with `line-length = 100` and `select = ["E", ...]`. Wrapped the docstring line minimally so `ruff check .` passes cleanly (`All checks passed!`).

## Notes for next agent
- `pyproject.toml`, `aeroguard/config.py`, and `aeroguard/utils.py` are now in place; `pytest` and `ruff` gates are active for all subsequent tasks.
- Note that `T004` is already marked `[x]`, so the next eligible AGENT task from `python scripts/tasks.py next` should be `T005` (Initial README).
