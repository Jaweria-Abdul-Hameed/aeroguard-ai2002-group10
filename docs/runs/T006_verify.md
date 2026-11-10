VERDICT: PASS
SUMMARY: All 12 NASA C-MAPSS raw files (160,359 train rows / 709 train engines and 104,897 test rows / 707 test engines across FD001–FD004) are verified in data/raw/ via scripts/download_data.py --verify-only (DATA OK), data/raw/_downloads/ is git-ignored, and both pytest (13 passed) and ruff (All checks passed!) pass.
## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe scripts\download_data.py --verify-only` → exit code `0` → printed the 12-row verification table (all `Status: OK`, matching `SPEC.md` §4 / `EXPECTED_ROWS`: FD001 `20631`/`13096`/`100`, FD002 `53759`/`33991`/`259`, FD003 `24720`/`16596`/`100`, FD004 `61249`/`41214`/`248`) followed by `DATA OK`.
- `.\.venv\Scripts\python.exe scripts\download_data.py` → exit code `0` → idempotent check skipped download, printed the 12-row verification table, and printed `DATA OK`.
- `.\.venv\Scripts\python.exe scripts\download_data.py --help` → exit code `0` → printed CLI help showing `--force` and `--verify-only` flags.
- `git status --short data` → exit code `0` → listed the 12 `data/raw/*.txt` dataset files plus `data/raw/DATA_SOURCE.md` and `data/raw/readme.txt` as untracked (`??`); did not list `data/raw/_downloads/`.
- `git status --ignored -s data` → exit code `0` → listed `!! data/raw/_downloads/` as git-ignored while the 12 `.txt` files remain unignored (`??`).
- `git status --short` and `git diff` and `git diff -- tests` → exit code `0` → `git diff` and `git diff -- tests` are empty; only `scripts/download_data.py`, `data/raw/*`, and `docs/runs/T006_build.md` are new/untracked.
- `.\.venv\Scripts\python.exe -c "..."` (independent pandas + SHA-256 + edge-case check) → exit code `0` → confirmed all 12 files parse cleanly with `sep=r"\s+"` with 0 NaNs, exact `(rows, cols)` shapes, exact engine counts (`100/100`, `260/259`, `100/100`, `249/248`), contiguous `1..N` cycles per engine, non-negative integer RULs, SHA-256 parity with `data/raw/_downloads/staging_s3/`, and in-memory path-traversal/nested-zip/exit-1 failure handling (`ALL EDGE CASE CHECKS PASSED`).
- `.\.venv\Scripts\python.exe -m pytest -q` → exit code `0` → `13 passed in 1.51s`.
- `.\.venv\Scripts\python.exe -m ruff check .` → exit code `0` → `All checks passed!`.
- `Get-Process -Name python*,streamlit* -ErrorAction SilentlyContinue` → exit code `0` → zero AeroGuard Python or Streamlit processes running (only pre-existing IDE CDP `pythonw.exe` PID 10804).

## Acceptance criteria (each: PASS/FAIL + evidence)
- **Criterion 1 — 12 files present in `data/raw/`; script `--verify-only` prints `DATA OK`:** PASS. `Get-ChildItem data/raw` shows all 12 expected files (`train_FD001..4.txt`, `test_FD001..4.txt`, `RUL_FD001..4.txt`) plus `DATA_SOURCE.md` and `readme.txt`; `.\.venv\Scripts\python.exe scripts\download_data.py --verify-only` exited `0` and printed `DATA OK`.
- **Criterion 2 — Row counts printed match SPEC §4 exactly (no edits to expected numbers):** PASS. `git diff` is empty (`docs/SPEC.md` and `aeroguard/config.py` untouched), and both `--verify-only` and independent pandas inspection confirmed exact matches to SPEC §4: FD001 (`20631` train / `13096` test / `100` RUL, `100`/`100` engines), FD002 (`53759` / `33991` / `259`, `260`/`259` engines), FD003 (`24720` / `16596` / `100`, `100`/`100` engines), FD004 (`61249` / `41214` / `248`, `249`/`248` engines), `26` columns for train/test and `1` column for RUL.
- **Criterion 3 — `data/raw/_downloads/` is ignored by git; the 12 `.txt` files are not ignored (they are committed):** PASS. `git status --ignored -s data` confirmed `!! data/raw/_downloads/` while `git status --short data` lists all 12 `.txt` files as `??` (ready to be staged/committed by the orchestrator; largest `.txt` file is `train_FD004.txt` at 10,350,705 bytes < 50 MB).

## Additional verification checks
- **SPEC & AGENTS.md compliance:** `scripts/download_data.py` imports `DATA_RAW`, `EXPECTED_ROWS`, `RAW_COLUMNS`, `SUBSETS` from `aeroguard.config` with no hard-coded model/threshold constants or absolute paths; implements `--force` and `--verify-only`, 60 s `urllib.request` timeout, source (a) S3 zip recursive nested-zip basename-only extraction (path-traversal safe, skipping `__MACOSX` and `._*`), source (b) GitHub raw `master`/`main` mirror fallback, manual recovery instructions on failure (exit 1), module docstring, type hints, and Google-style docstrings.
- **Provenance & integrity:** `data/raw/DATA_SOURCE.md` includes dataset name, "Simulated data, public NASA dataset" note, SPEC §17 refs 1–2 citations, actual S3 URL used, download date (`2026-11-11` / `2026-11-10T23:47:46+00:00` UTC), verified file table, and note on upstream `readme.txt` (2,442 bytes) swapping FD004 counts in text. No test-set misuse; no modifications to `tests/`; no entries added to `docs/DECISIONS.md` (none needed).

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
