# T001 build report · round 1

## Files changed
- `.gitignore`: created with all required patterns (.venv, cache, coverage, dist, reports, OS artifacts, secrets).
- `aeroguard/__init__.py`: created package file with module docstring and `__version__ = "1.0.0"`.
- `aeroguard/models/__init__.py`: created package file with docstring.
- `aeroguard/ui/__init__.py`: created package file with docstring.
- `tests/.gitkeep`: created.
- `data/raw/.gitkeep`: created.
- `data/processed/.gitkeep`: created.
- `data/sample/.gitkeep`: created.
- `models/fd001/.gitkeep`: created.
- `models/fd002_regime/.gitkeep`: created.
- `reports/metrics/.gitkeep`: created.
- `reports/figures/.gitkeep`: created.
- `reports/tables/.gitkeep`: created.
- `reports/screenshots/.gitkeep`: created.
- `report/.gitkeep`: created.
- `slides/.gitkeep`: created.
- `docs/runs/.gitkeep`: created.

## Acceptance criteria (each: met / not met + evidence)
- Criterion: `.git` exists (`git rev-parse --is-inside-work-tree` prints `true`) on branch `main`.
  - Status: met
  - Evidence: `git rev-parse --is-inside-work-tree` returned `true` (exit 0); `git branch --show-current` returned `main` (exit 0).
- Criterion: All directories above exist; `.gitignore` contains all listed patterns.
  - Status: met
  - Evidence: `Get-ChildItem -Directory -Recurse -Depth 1` lists `aeroguard/models`, `aeroguard/ui`, `scripts`, `tests`, `data/raw`, `data/processed`, `data/sample`, `models/fd001`, `models/fd002_regime`, `reports/metrics`, `reports/figures`, `reports/tables`, `reports/screenshots`, `report`, `slides`, and `docs/runs`. `.gitignore` contains all patterns specified in T001 steps.
- Criterion: `git status --short` lists the new files and nothing ignored (no `.venv`, no caches).
  - Status: met
  - Evidence: `git status --short` shows untracked project files and directories (`?? .gitignore`, `?? aeroguard/`, `?? data/`, `?? docs/`, `?? models/`, etc.) with zero cache files or ignored paths shown. `__pycache__` tested and correctly ignored under `git status --ignored -s`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `git --version` → 0 → `git version 2.55.0.windows.3`
- `git init -b main` → 0 → `Initialized empty Git repository in C:/Users/mohsi/Desktop/Ai Project/.git/`
- `git rev-parse --is-inside-work-tree` → 0 → `true`
- `git branch --show-current` → 0 → `main`
- `git log --oneline -n 3` → 1 → `fatal: your current branch 'main' does not have any commits yet` (expected before initial commit by orchestrator)
- `git status --short` → 0 → lists only untracked project directories/files, nothing ignored
- `Get-ChildItem -Directory -Recurse -Depth 1 | Select-Object FullName` → 0 → lists 21 directories across root and depth 1
- `Test-Path .\.venv\Scripts\python.exe` → 0 → `False` (gate unavailable; `.venv` will be created in T002)
- `.\.venv\Scripts\python.exe -m pytest -q` → N/A (venv and pytest not yet installed; skipped per AGENTS.md §6)
- `.\.venv\Scripts\python.exe -m ruff check .` → N/A (venv and ruff not yet installed; skipped per AGENTS.md §6)
- `python --version` → 0 → `Python 3.14.6`
- `python -c "import aeroguard; print(aeroguard.__version__)"` → 0 → `1.0.0`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T002 creates the virtual environment and installs project dependencies.
- Note that the host system Python is 3.14.6; refer to T002 notes regarding Python 3.12 fallback if certain binary packages (e.g., numba/shap/torch) require wheels not yet available on 3.14.
- Git repository is initialized on branch `main` with no commits yet. Per task instructions, orchestrator will commit upon verification pass.
