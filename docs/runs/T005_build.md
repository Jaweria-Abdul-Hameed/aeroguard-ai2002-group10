# T005 build report · round 1

## Files changed
- `README.md`: created initial project README covering title + one-line pitch, `## Problem` (4 sentences from `docs/SPEC.md` §1), `## Approach` (quantile 1D-CNN, CQR, cost-aware decision rule, LightGBM/Ridge baselines, K-Means regime track), `## Data Note` (simulated NASA C-MAPSS), `## Setup` (Windows PowerShell venv creation and `requirements-dev.txt` install), `## Usage` (placeholder PowerShell commands for `scripts\download_data.py`, `scripts\run_all.py`, `app.py`, plus active `pytest`/`ruff` checks), `## Project Structure` (target tree from `AGENTS.md` §12), `## Results` (`See reports/tables/ — filled in T057.`), `## Team` (link to `docs/TEAM.md`), and `## Disclaimer`, with no evaluation metric numbers.
- `docs/runs/T005_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `README.md` renders as valid Markdown, contains every required section (Title + one-line pitch, Problem, Approach, Data note, Setup, Usage, Project structure, Results, Team, Disclaimer) with no metric numbers yet, and every command shown is correct for PowerShell.
  - Status: met
  - Evidence: `Select-String -Path README.md -Pattern "## "` listed all 9 `## ` sections (`Problem`, `Approach`, `Data Note`, `Setup`, `Usage`, `Project Structure`, `Results`, `Team`, `Disclaimer`) below the `# AeroGuard: Cost-Aware Engine Maintenance Planner` title and one-line pitch. Verified balanced Markdown code fences (`8` triple-backtick markers across 4 fenced blocks) and all 4 relative links (`docs/SPEC.md`, `docs/ENVIRONMENT.md`, `AGENTS.md`, `docs/TEAM.md` -> `True`). All commands use Windows PowerShell syntax without `&&` (`.\.venv\Scripts\python.exe ...`, `requirements-dev.txt`), and all active non-placeholder commands (`scripts\check_env.py`, `pytest -q`, `ruff check .`) ran and exited 0. No evaluation metric numbers appear in `README.md`, and `## Results` states `See reports/tables/ — filled in T057.`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T005; Get-ChildItem docs/runs/*_build.md | Sort-Object Name | Select-Object -Last 3 -ExpandProperty Name` → 0 → printed T005 spec and confirmed `T003_build.md` as most recent build report
- `Select-String -Path README.md -Pattern "## "` (Verify) → 0 → listed all 9 `## ` sections (`Problem`, `Approach`, `Data Note`, `Setup`, `Usage`, `Project Structure`, `Results`, `Team`, `Disclaimer`)
- `.\.venv\Scripts\python.exe -c "from pathlib import Path; import re; txt=Path('README.md').read_text(encoding='utf-8'); links=re.findall(r'\[[^\]]+\]\(([^)]+)\)', txt); print('LINKS:', [(l, Path(l).exists()) for l in links]); print('FENCES:', txt.count(chr(96)*3))"` → 0 → `LINKS: [('docs/SPEC.md', True), ('docs/ENVIRONMENT.md', True), ('AGENTS.md', True), ('docs/TEAM.md', True)]` and `FENCES: 8`
- `.\.venv\Scripts\python.exe scripts\check_env.py` → 0 → `ENV OK (device: cuda)` (verified active Setup command shown in `README.md`)
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `13 passed in 1.75s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git status --short` → 0 → shows only untracked `README.md` (and `docs/runs/T005_build.md` created after)

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `README.md` is ready for Phase 0 and will be updated with final commands, results tables, app URL, and screenshots in `T057`.
- Next eligible task should be `T006` (`Download NASA C-MAPSS dataset and verify integrity`).
