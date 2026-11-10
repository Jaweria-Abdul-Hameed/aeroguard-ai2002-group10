VERDICT: PASS
SUMMARY: Initial README.md passes verification with all 9 required sections, exact repository tree match with AGENTS.md §12, 4 valid relative links, valid PowerShell commands, 0 metric numbers, and green gates (pytest 13 passed, ruff All checks passed!).

## Re-run evidence (command → exit code → summary line)
- `Select-String -Path README.md -Pattern "## "` → 0 → listed all 9 `## ` sections (`Problem`, `Approach`, `Data Note`, `Setup`, `Usage`, `Project Structure`, `Results`, `Team`, `Disclaimer`)
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `13 passed in 1.67s`
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`
- `.\.venv\Scripts\python.exe scripts\check_env.py` → 0 → `ENV OK (device: cuda)` (verified active Setup command documented in `README.md`)
- `.\.venv\Scripts\python.exe -c "from pathlib import Path; import re; tick=chr(96); agents=Path('AGENTS.md').read_text(encoding='utf-8'); readme=Path('README.md').read_text(encoding='utf-8'); a_tree=agents.split('## 12. Repository map (target layout)')[1].split(tick*3)[1].strip(); r_tree=readme.split('## Project Structure')[1].split(tick*3+'text')[1].split(tick*3)[0].strip(); print('TREE_EXACT_MATCH:', a_tree == r_tree); links=re.findall(r'\[[^\]]+\]\(([^)]+)\)', readme); print('LINKS:', [(l, Path(l).exists()) for l in links]); fences=re.findall(r'^'+tick*3, readme, re.M); print('FENCE_COUNT:', len(fences))"` → 0 → `TREE_EXACT_MATCH: True`, `LINKS: [('docs/SPEC.md', True), ('docs/ENVIRONMENT.md', True), ('AGENTS.md', True), ('docs/TEAM.md', True)]`, `FENCE_COUNT: 8`
- `.\.venv\Scripts\python.exe -c "from pathlib import Path; p=Path('README.md'); b=p.read_bytes(); txt=b.decode('utf-8'); lines=txt.splitlines(); bad=[i+1 for i,l in enumerate(lines) if not l.startswith(chr(96)*3) and l.count(chr(96))%2!=0]; print('BYTES:', len(b), 'LINES:', len(lines), 'BOM:', b.startswith(b'\xef\xbb\xbf'), 'ODD_BACKTICKS:', bad)"` → 0 → `BYTES: 7213 LINES: 100 BOM: False ODD_BACKTICKS: []`
- `git status --short; git diff` → 0 → only untracked `README.md` and `docs/runs/T005_build.md`; empty `git diff`
- `git status --short; git diff -- tests` → 0 → empty `git diff -- tests` (no existing tests modified, deleted, or skipped)
- `Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='streamlit.exe'" | Where-Object { $_.CommandLine -like '*Ai Project*' -or $_.ExecutablePath -like '*Ai Project*' } | Select-Object ProcessId,Name,CommandLine` → 0 → no running project Python or Streamlit processes

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1: README renders as valid Markdown, contains every section above (Title + one-line pitch, Problem, Approach, Data note, Setup, Usage, Project structure, Results, Team, Disclaimer) with no metric numbers yet, and every command shown is correct for PowerShell.
  - Status: PASS
  - Evidence: Inspected `README.md` (100 lines, 7213 bytes, UTF-8 without BOM) against `tasklist.md` T005, `docs/SPEC.md` (§1, §3, §4, §7–§11), `docs/TEAM.md`, `docs/ENVIRONMENT.md`, and `AGENTS.md` §12:
    - Markdown validity: 4 balanced fenced code blocks (`FENCE_COUNT: 8`), `ODD_BACKTICKS: []`, valid heading hierarchy (`#` title + 9 `##` sections), and all 4 Markdown links (`docs/SPEC.md`, `docs/ENVIRONMENT.md`, `AGENTS.md`, `docs/TEAM.md`) resolve to existing files.
    - Required sections and technical accuracy: `# AeroGuard: Cost-Aware Engine Maintenance Planner` + 1-line pitch; `## Problem` (4 sentences accurately matching SPEC §1 including `PULL NOW`/`PLAN SOON`/`SAFE TO FLY`, 30 cycles, 14 sensors + 3 settings); `## Approach` (5 bullets covering Quantile 1D-CNN, CQR, cost-aware rule `τ*(R) = 1 / (1 + R)` and thresholds 15/40, LightGBM/Ridge baselines + XAI, K-Means `k = 6` regime track); `## Data Note` (explicitly states simulated NASA C-MAPSS data, `FD001`–`FD004`, 26 columns); `## Setup` (Windows PowerShell venv creation, `requirements-dev.txt`, `scripts\check_env.py`); `## Usage` (placeholder commands for `scripts\download_data.py`, `scripts\run_all.py`, `streamlit run app.py`, plus `pytest -q` and `ruff check .`); `## Project Structure` (`TREE_EXACT_MATCH: True` vs `AGENTS.md` §12); `## Results` (`See reports/tables/ — filled in T057.`); `## Team` (Group 10, Section SE-A, link to `docs/TEAM.md`); `## Disclaimer`.
    - PowerShell commands and numbers: All commands use Windows PowerShell syntax without `&&` or Unix utilities, active commands (`scripts\check_env.py`, `pytest -q`, `ruff check .`) exit 0, no evaluation metric numbers appear, `docs/DECISIONS.md` is unmodified, and `git status --short` confirms scope is limited to `README.md` and `docs/runs/T005_build.md`.

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
