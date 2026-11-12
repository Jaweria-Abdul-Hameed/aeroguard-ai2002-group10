# T046 build report · round 1

## Files changed
- `docs/CODE_MAP.md` (new): Concise one-line-per-module architecture reference covering all 46 Python modules (`app.py`, 38 modules under `aeroguard/`, and 7 modules under `scripts/`).
- `pyproject.toml`: Added `[tool.ruff.format]` with `exclude = ["*.md"]` so `ruff 0.17.4` does not alter Markdown documents (specifically `docs/SPEC.md`).
- `docs/DECISIONS.md`: Recorded the `12 Nov 2026 | T046` decision to exclude `*.md` from `ruff format`.
- `aeroguard/inference.py`: Replaced hard-coded quantile indices/levels and `30` cycle wording with `INTERVAL_LOW_Q`, `INTERVAL_HIGH_Q`, `MEDIAN_INDEX`, `QUANTILES`, and `WINDOW` from `aeroguard.config`; added `__init__` docstring.
- `aeroguard/summarize.py`: Replaced hard-coded `1.0` and `150.0` policy cost fallbacks with `POLICY_COST_WASTED_CYCLE` and `POLICY_COST_FAILURE` from `aeroguard.config`.
- `aeroguard/ui/performance.py`: Replaced hard-coded `0.80` coverage and `150.0` cost fallbacks with `TARGET_COVERAGE` and `POLICY_COST_FAILURE` from `aeroguard.config`.
- `aeroguard/ui/fleet.py`, `aeroguard/ui/inspector.py`: Removed unused `if TYPE_CHECKING: pass` dead blocks and unused `TYPE_CHECKING` imports; added docstring to `_format_sensor_choice`.
- `aeroguard/cross_condition.py`, `aeroguard/models/baselines.py`, `aeroguard/models/cnn.py`, `aeroguard/run_policy.py`, `scripts/tasks.py`: Added Google-style docstrings to remaining private/nested/`__init__` helpers (`46/46` source files now have `0` missing docstrings and `0` missing type hints).
- `scripts/make_samples.py`: Replaced `(16 <= true_deg_rul <= 40)` check with `(PULL_THRESHOLD < true_deg_rul <= PLAN_THRESHOLD)` from `aeroguard.config`.
- Formatting pass (`ruff format .`): Reformatted 36 Python files across `aeroguard/`, `scripts/`, and `tests/` without changing behaviour (`aeroguard/calibrate.py`, `aeroguard/cross_condition.py`, `aeroguard/data.py`, `aeroguard/datasets.py`, `aeroguard/decision.py`, `aeroguard/evaluate_cnn.py`, `aeroguard/evaluate_decisions.py`, `aeroguard/inference.py`, `aeroguard/models/baselines.py`, `aeroguard/models/cnn.py`, `aeroguard/models/lgbm.py`, `aeroguard/plotting.py`, `aeroguard/regime.py`, `aeroguard/run_policy.py`, `aeroguard/summarize.py`, `aeroguard/train_cnn.py`, `aeroguard/train_lgbm.py`, `aeroguard/train_regime.py`, `aeroguard/ui/fleet.py`, `aeroguard/ui/inspector.py`, `aeroguard/ui/performance.py`, `aeroguard/utils.py`, `scripts/eda.py`, `scripts/make_samples.py`, `scripts/tasks.py`, `tests/test_app.py`, `tests/test_baselines.py`, `tests/test_cnn.py`, `tests/test_data.py`, `tests/test_datasets.py`, `tests/test_evaluate_decisions.py`, `tests/test_lgbm.py`, `tests/test_policy.py`, `tests/test_regime.py`, `tests/test_summarize.py`, `tests/test_upload_cases.py`).

## Acceptance criteria (each: met / not met + evidence)
1. **Code quality audit across `aeroguard/`, `scripts/`, `app.py` (module/function docstrings, type hints, no dead code, no commented-out blocks, no TODO/FIXME left, no hard-coded config constants, consistent naming, no unused imports):** **met** — AST verification across all `46` Python files reported `files=46 missing_doc=0 missing_hint=0`; `ruff check --select ERA001,F401,F841,PIE,ARG001,ARG002,ARG003 aeroguard scripts app.py` confirmed zero unused imports and zero unused variables; `git grep` confirmed remaining numeric literals outside `config.py` are strictly domain/hyperparameter/plotting/sample-ID literals (the `"TODO"` fallback in `aeroguard/ui/about.py` reads the `docs/TEAM.md` URL fields populated in T048).
2. **Ruff lint and format checks pass; all tests pass:** **met** — `.\.venv\Scripts\python.exe -m ruff check .` exited `0` (`All checks passed!`), `.\.venv\Scripts\python.exe -m ruff format --check .` exited `0` (`78 files already formatted`), and `.\.venv\Scripts\python.exe -m pytest -q` exited `0` (`232 passed in 54.64s`).
3. **`docs/CODE_MAP.md` complete with one line per module:** **met** — Verified exact 1-to-1 match between all `46` `.py` modules on disk (`aeroguard/`, `scripts/`, `app.py`) and the 46 backticked module rows in `docs/CODE_MAP.md` (`total=46 listed=46`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m ruff check .` (pre-edit baseline) → `0` → `All checks passed!`
- `.\.venv\Scripts\python.exe -m ruff format --check .` (pre-edit baseline) → `1` → `37 files would be reformatted, 165 files already formatted` (including `docs/SPEC.md` due to `ruff 0.17.4` default `*.md` inclusion)
- `.\.venv\Scripts\python.exe -m ruff check --select ERA001,F401,F841,PIE,ARG001,ARG002,ARG003 aeroguard scripts app.py` → `1` → `Found 18 errors` (`0` unused imports, `0` unused variables, `1` false-positive comment `# Delta = intact - occluded`, `17` `@st.cache_data` cache keys / uniform tab `render(...)` arguments)
- `.\.venv\Scripts\python.exe -m ruff format .` → `0` → `36 files reformatted, 42 files left unchanged`
- `.\.venv\Scripts\python.exe -c "..."` (AST docstring & type-hint audit on all 46 modules) → `0` → `files=46 missing_doc=0 missing_hint=0`
- `python scripts/tasks.py show T046` → `0` → Confirmed `scripts/tasks.py` runs identically after formatting/docstrings
- `.\.venv\Scripts\python.exe -c "..."` (CODE_MAP 1-to-1 module check) → `0` → `total=46 listed=46` / `Exact 1-to-1 CODE_MAP match!`
- `git grep -n -E "(125| 30|\b30\b|0\.1,|\b15\b|\b40\b|0\.05|0\.95)" -- aeroguard scripts app.py ":!aeroguard/config.py"` → `0` → Reviewed all remaining matches; all remaining numeric hits are docstrings, plotting layout/ticks/alphas, model hyperparameters, or sample engine IDs
- `.\.venv\Scripts\python.exe -m ruff check .; .\.venv\Scripts\python.exe -m ruff format --check .; .\.venv\Scripts\python.exe -m pytest -q` (Verify chained run) → `0` → `All checks passed!`, `78 files already formatted`, `232 passed in 54.64s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Verify / global gate) → `0` → `All checks passed!`
- `.\.venv\Scripts\python.exe -m ruff format --check .` (Verify) → `0` → `78 files already formatted`
- `git status --short; Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue` → `0` → Clean expected working tree (`38` modified, `1` untracked `docs/CODE_MAP.md`; no lingering Streamlit processes)

## Decisions/deviations (also in DECISIONS.md)
- **T046 (`pyproject.toml` `[tool.ruff.format]`):** Added `exclude = ["*.md"]` under `[tool.ruff.format]` in `pyproject.toml` and recorded it in `docs/DECISIONS.md` because `ruff 0.17.4` defaults to formatting Python blocks in `*.md` files (including `docs/SPEC.md`), which `AGENTS.md` §0 rule 7 and §8 forbid modifying.

## Fixes to earlier work
- Removed dead `if TYPE_CHECKING: pass` blocks and unused `TYPE_CHECKING` imports in `aeroguard/ui/fleet.py` and `aeroguard/ui/inspector.py`.
- Replaced remaining hard-coded config constant fallbacks/indices in `aeroguard/inference.py`, `aeroguard/summarize.py`, `aeroguard/ui/performance.py`, and `scripts/make_samples.py` with explicit `aeroguard.config` imports.
- Added missing docstrings on 14 private/nested/`__init__` helpers across `aeroguard/` and `scripts/tasks.py`.

## Notes for next agent
- All 78 Python files (`aeroguard/`, `scripts/`, `tests/`, `app.py`) now conform to `ruff check .` and `ruff format --check .` with `232/232` tests passing (`54.64s`), `0` missing module/function docstrings, and `0` missing type hints across all `46` source modules.
- `docs/CODE_MAP.md` provides a viva-ready one-line-per-module inventory of every file in `app.py`, `aeroguard/`, and `scripts/`.
- Next task **T047** (`Deployment readiness (Streamlit Community Cloud)`) can proceed directly to the fresh temporary-venv CPU `AppTest` verification and `docs/DEPLOYMENT.md`.
