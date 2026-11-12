VERDICT: PASS
SUMMARY: Built and verified final submission archive dist/AeroGuard_Group10.zip (44.26 MB, 230 files, < 200 MB limit) with dist/CONTENTS.txt inventory, passing 270 pytest tests and AppTest smoke check in isolated extraction, with full repo gates passing 272 tests and ruff clean.

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe scripts\make_submission.py` → `0` → `INFO: Verification successful: 270 passed, 2 skipped in 56.45s | AppTest passed: 4 tabs, 0 exceptions`
- `Get-ChildItem dist | Select-Object Name, Length` → `0` → `AeroGuard_Group10.zip 46412237`, `CONTENTS.txt 19266`
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_submission.py` → `0` → `6 passed in 3.83s`
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `272 passed in 59.79s`
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `88 files already formatted`
- `Get-Process -Name python, streamlit -ErrorAction SilentlyContinue` → `1` → No lingering processes

## Acceptance criteria (each: PASS/FAIL + evidence)
- **ZIP exists:** PASS. `dist/AeroGuard_Group10.zip` created using Group ID dynamically parsed from `docs/TEAM.md` (Group 10). Contains 230 whitelisted files with uncompressed size 83,268,734 bytes (79.41 MB) and compressed size 46,412,237 bytes (44.26 MB).
- **Extracted copy passes tests:** PASS. `verify_submission_archive()` in `scripts/make_submission.py` extracted the ZIP into an isolated temporary folder outside the repository (`aeroguard_sub_verify_uw9_6j6w`), ran `pytest -q` with the extracted directory as working directory, resulting in `270 passed, 2 skipped in 56.45s`, and ran the Streamlit `AppTest` smoke check, passing with 4 tabs and 0 exceptions.
- **Contents list saved to `dist/CONTENTS.txt`:** PASS. `dist/CONTENTS.txt` generated (19,266 bytes, 244 lines) containing complete header metadata (archive name, timestamp, file count, uncompressed and compressed sizes, compression ratio, SHA-256 hash `e8c6e4826a63a413e0faf92698ab109326758ab29e1c4bb4459c09988d9dc5cd`), followed by an aligned table of all 230 relative archive paths and file sizes.
- **Zip size < 200 MB:** PASS. Compressed size is 44.26 MB (46,412,237 bytes), well below the 200 MB threshold (209,715,200 bytes).

## Findings
None.
