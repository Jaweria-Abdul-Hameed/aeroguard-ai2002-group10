# T006 build report · round 1

## Files changed
- `scripts/download_data.py`: created C-MAPSS download and verification CLI (`--force`, `--verify-only`) using constants/paths from `aeroguard.config` (`DATA_RAW`, `EXPECTED_ROWS`, `RAW_COLUMNS`, `SUBSETS`), 60 s `urllib.request` timeout, source (a) S3 zip recursive nested-zip basename-only extraction (path-traversal safe, skipping `__MACOSX`/`._*`), source (b) GitHub raw `master`/`main` fallback, staging under `data/raw/_downloads/` before promotion, schema/row/engine validation with `sep=r"\s+"`, verification table output, `DATA OK` status on success, and manual instructions (exit 1) on total failure.
- `data/raw/DATA_SOURCE.md`: created dataset provenance record with dataset name, simulated/public NASA note, citations (SPEC §17 refs 1–2), S3 source URL actually used, download date (`2026-11-11` / `2026-11-10T23:47:46+00:00` UTC), and verified file/row/engine/column list.
- `data/raw/train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`, `train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt`, `train_FD003.txt`, `test_FD003.txt`, `RUL_FD003.txt`, `train_FD004.txt`, `test_FD004.txt`, `RUL_FD004.txt` (plus `data/raw/readme.txt`): downloaded from source (a) S3 archive and verified against `docs/SPEC.md` §4.
- `data/raw/_downloads/` (git-ignored): staged archive `cmapss_s3.zip` and extracted staging folder `staging_s3/`.
- `docs/runs/T006_build.md`: created round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: 12 files present in `data/raw/`; script `--verify-only` prints `DATA OK`.
  - Status: met
  - Evidence: All 12 files (`train_FD001..4.txt`, `test_FD001..4.txt`, `RUL_FD001..4.txt`) plus `readme.txt` and `DATA_SOURCE.md` exist in `data/raw/`. Running `.\.venv\Scripts\python.exe scripts\download_data.py --verify-only` exited 0 and printed the 12-row verification table followed by `DATA OK`.
- Criterion 2: Row counts printed match SPEC §4 exactly (no edits to expected numbers).
  - Status: met
  - Evidence: Printed table matched SPEC §4 and `EXPECTED_ROWS` exactly: `FD001` (`20631` train / `13096` test / `100` RUL, `100`/`100` engines), `FD002` (`53759` / `33991` / `259`, `260`/`259` engines), `FD003` (`24720` / `16596` / `100`, `100`/`100` engines), `FD004` (`61249` / `41214` / `248`, `249`/`248` engines), with `26` columns for train/test and `1` column for RUL files. `git diff` is empty (`docs/SPEC.md` and `aeroguard/config.py` untouched).
- Criterion 3: `data/raw/_downloads/` is ignored by git; the 12 `.txt` files are **not** ignored (they are committed).
  - Status: met
  - Evidence: `git status --ignored -s data` showed `!! data/raw/_downloads/`, and `git status --short data` listed all 12 `.txt` files as untracked (`??`), ready for the orchestrator to stage and commit.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T006; Get-ChildItem docs/runs/*_build.md | Sort-Object LastWriteTime -Descending | Select-Object -First 3 Name, LastWriteTime` → 0 → displayed T006 spec and confirmed `T005_build.md` as most recent build report
- `.\.venv\Scripts\python.exe -m ruff check scripts\download_data.py; .\.venv\Scripts\python.exe scripts\download_data.py --help` → 0 → `All checks passed!` and displayed CLI usage for `--force` and `--verify-only`
- `.\.venv\Scripts\python.exe scripts\download_data.py` (initial download) → 0 → downloaded from source (a) `https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`, extracted 12 dataset files + `readme.txt`, verified all 12 files (`OK`), printed `DATA OK`
- `.\.venv\Scripts\python.exe scripts\download_data.py` (idempotency re-run) → 0 → skipped download, verified existing 12 files, printed `DATA OK`
- `.\.venv\Scripts\python.exe scripts\download_data.py --verify-only` (Verify) → 0 → verified all 12 files (rows/engines/cols match SPEC §4) and printed `DATA OK`
- `git status --short data` (Verify) → 0 → listed `data/raw/DATA_SOURCE.md`, `data/raw/readme.txt`, and all 12 `data/raw/*.txt` files as `??`; did not list `data/raw/_downloads/`
- `git status --ignored -s data` → 0 → confirmed `!! data/raw/_downloads/` is git-ignored
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `13 passed in 1.55s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git status --short; git diff; Get-CimInstance Win32_Process ...` → 0 → empty `git diff`, only expected new files in `data/raw/` and `scripts/download_data.py`, and zero running project Python/Streamlit processes

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- All 12 C-MAPSS raw files (`FD001`–`FD004`), `readme.txt`, and `data/raw/DATA_SOURCE.md` are verified and ready in `data/raw/`.
- Note that upstream `data/raw/readme.txt` contains the known C-MAPSS header typo swapping `FD004` train/test trajectory counts (`248`/`249`), while the actual `FD004` data files have `249` train engines and `248` test engines matching `docs/SPEC.md` §4 and `aeroguard/config.py`.
- Source (a) S3 archive (`https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`) succeeded directly; `data/raw/_downloads/` holds the cached zip/staging copy and is git-ignored.
