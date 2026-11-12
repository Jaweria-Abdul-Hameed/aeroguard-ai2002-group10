# T058 build report · round 1

## Files changed
- `scripts/make_submission.py`: Created final submission packaging and verification script with Group ID extraction from `docs/TEAM.md`, strict whitelist and exclusion filtering, ZIP archive creation, SHA-256 calculation, `dist/CONTENTS.txt` inventory generation, isolated temporary extraction, full pytest test suite execution, and Streamlit AppTest smoke check.
- `tests/test_submission.py`: Created test suite covering Group ID parsing, whitelist/exclusion logic, archive existence and < 200 MB size limit, archive structure, and `dist/CONTENTS.txt` validity (6 tests, 100% pass).
- Generated build outputs: `dist/AeroGuard_Group10.zip` (46,412,237 bytes / 44.26 MB) and `dist/CONTENTS.txt` (19,266 bytes).

## Acceptance criteria (each: met / not met + evidence)
- **ZIP exists:** MET. `dist/AeroGuard_Group10.zip` created for Group 10 (parsed dynamically from `docs/TEAM.md`). Archive contains 230 whitelisted files with uncompressed size 83,264,057 bytes (79.41 MB) and compressed size 46,412,237 bytes (44.26 MB).
- **Extracted copy passes tests:** MET. `verify_submission_archive()` extracted the archive to an isolated temporary directory outside the repository (`aeroguard_sub_verify_qo7eyn4g`), ran `pytest -q` with the extracted folder as working directory, passing 270 tests (2 tests correctly skipped due to absence of unzipped `dist/`), and executed the Streamlit AppTest smoke check validating all 4 tabs and 0 exceptions.
- **Contents list saved to `dist/CONTENTS.txt`:** MET. `dist/CONTENTS.txt` saved with header metadata (archive name, timestamp, file count, uncompressed size, compressed size, compression ratio 55.7%, SHA-256 checksum) and a complete sorted table of all 230 archive relative paths and byte sizes.
- **Zip size < 200 MB:** MET. The archive size is 44.26 MB (46,412,237 bytes), well under the 200 MB limit (209,715,200 bytes).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T058` → `0` → Displayed task T058 specifications and acceptance criteria.
- `.\.venv\Scripts\python.exe scripts\make_submission.py` (Verify command 1) → `0` → `INFO: Verification successful: 270 passed, 2 skipped in 56.90s | AppTest passed: 4 tabs, 0 exceptions`
- `Get-ChildItem dist | Select-Object Name, Length` (Verify command 2) → `0` → `AeroGuard_Group10.zip 46412237`, `CONTENTS.txt 19266`.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_submission.py` → `0` → `6 passed in 3.74s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `272 passed in 60.55s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` (Global gate) → `0` → `88 files already formatted`.
- `Get-Process -Name python, streamlit` (Hygiene check) → `1` → No lingering processes.

## Decisions/deviations (also in DECISIONS.md)
None. All implementations adhere strictly to `AI_Project_Statement.md`, `docs/SPEC.md`, `tasklist.md`, and `AGENTS.md`.

## Fixes to earlier work
None required.

## Notes for next agent
- Submission archive `dist/AeroGuard_Group10.zip` and inventory `dist/CONTENTS.txt` are built and verified.
- The script `scripts/make_submission.py` can be re-run at any time and performs full self-contained extraction and test verification automatically.
- Next step for the orchestrator is verifier subagent invocation.
