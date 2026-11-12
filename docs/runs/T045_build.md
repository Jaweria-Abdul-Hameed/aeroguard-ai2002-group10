# T045 build report · round 1

## Files changed
- `tests/test_scenarios.py` (new): Implements 6 SPEC §15 representative-input scenario tests covering healthy early-life engine (`SAFE TO FLY` on Holdout Engine 7 cycle 1 and `sample_healthy_engine.csv`), holdout engine final-cycle `PULL NOW` at `R = 5.0` (Holdout Engine 7 cycle 259 and all 30 holdout engines), monotonic conservativeness across `POLICY_R_GRID` for all 100 official FD001 test engines, malformed CSV error handling (`sample_malformed.csv` and delimiter/non-numeric errors), sorted fleet ranking consistency across all 100 test engines, and finite calibrated predictions on FD004 engines using `fd002_regime`.
- `docs/TEST_EVIDENCE.md` (extended): Preserved T044's `## Reproducibility` section intact and added `## Test Suite Summary`, `## Test Inventory` (all 32 test files, 232 tests), `## Code Coverage per Module` (overall `89%` / `88.99%`; core excluding `aeroguard/ui/` `89.02%`), `## Representative-Input Scenario Tests (SPEC §15)`, `## Application & Upload Verification Summary`, and `## Known Gaps & Boundaries`.

## Acceptance criteria (each: met / not met + evidence)
1. **Representative-input scenario suite (`tests/test_scenarios.py`) covering all SPEC §15 scenarios:** **met** — `.\.venv\Scripts\python.exe -m pytest tests/test_scenarios.py -v` passed `6 passed in 4.19s`, verifying healthy early-life `SAFE TO FLY`, holdout last-cycle `PULL NOW` (`30/30` holdout engines), monotonic conservativeness across `POLICY_R_GRID` on all 100 test engines, malformed CSV error handling, ascending fleet sorting, and finite `fd002_regime` predictions on FD004 (`248/248` test engines finite).
2. **Coverage of `aeroguard/` (excluding `aeroguard/ui/`) ≥ 70 % or gaps explained:** **met** — `.\.venv\Scripts\python.exe -m pytest --cov=aeroguard --cov-report=term-missing -q` yielded `5758` statements / `634` missed (`89%`, exact `88.99%`) overall, and **`4971` statements / `546` missed (`89.02%`)** excluding `aeroguard/ui/` — exceeding the `70%` threshold by `+19.02` percentage points, with module-level gaps honestly documented in `docs/TEST_EVIDENCE.md`.
3. **Complete `docs/TEST_EVIDENCE.md` (test inventory table, full pytest summary line, coverage per module, scenario table, app tests summary, reproducibility section, known gaps):** **met** — All required sections, exact counts across all 32 test files (`232` total tests), per-module coverage table, observed scenario outcomes, `test_app.py` (`15 passed`) + `test_upload_cases.py` (`16 passed`) summary, T044 reproducibility tables, and known gaps are documented in `docs/TEST_EVIDENCE.md`.
4. **Verify command and global gates pass:** **met** — `pytest --cov=aeroguard --cov-report=term-missing -q` (`232 passed in 67.32s`), `pytest -q` (`232 passed in 56.46s`), and `ruff check .` (`All checks passed!`) all exited `0`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests/test_scenarios.py -v` → `0` → `6 passed in 4.19s`.
- `.\.venv\Scripts\python.exe -m pytest tests/test_app.py -q` → `0` → `15 passed in 19.10s`.
- `.\.venv\Scripts\python.exe -m pytest tests/test_upload_cases.py -q` → `0` → `16 passed in 3.98s`.
- `.\.venv\Scripts\python.exe -m pytest --cov=aeroguard --cov-report=term-missing -q` (Verify) → `0` → `232 passed in 67.32s (0:01:07)`; `TOTAL 5758 stmts, 634 miss, 89%` (`89.02%` core excluding `aeroguard/ui/`).
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → `0` → `232 passed in 56.46s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → `0` → `All checks passed!`.
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40)\b" -- tests/test_scenarios.py` → `1` → No matches (all constants imported from `aeroguard.config`).
- `git status --short; Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue` → `0` → `M docs/TEST_EVIDENCE.md`, `?? tests/test_scenarios.py`; no lingering Streamlit processes.

## Decisions/deviations (also in DECISIONS.md)
- None required.

## Fixes to earlier work
- None required.

## Notes for next agent
- All automated test evidence, coverage tables (`89.02%` core `aeroguard/` excluding `aeroguard/ui/`), representative scenario tests, and T044 reproducibility records are compiled in `docs/TEST_EVIDENCE.md`.
- Note `.coverage` was generated locally by `pytest-cov` and is ignored by `.gitignore`.
- Next task **T046** (`CODE_MAP.md`, `DEPLOYMENT.md`, `COMPLIANCE_CHECK.md`) can cite `docs/TEST_EVIDENCE.md` and `tests/test_scenarios.py` directly for the testing and compliance matrix rows.
