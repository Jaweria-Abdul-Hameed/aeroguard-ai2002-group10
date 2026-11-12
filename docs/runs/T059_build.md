# T059 build report · round 2

## Files changed
- `scripts/make_submission.py`: Excluded `docs/FINAL_HANDOFF.md` from the archive submission whitelist and updated documentation. This breaks the circular hash dependency whereby writing the archive checksum into the handoff document mutated the archive itself.
- `tests/test_submission.py`: Added explicit regression assertions ensuring `docs/FINAL_HANDOFF.md` is excluded from the submission whitelist and prohibited from appearing in `AeroGuard_Group10.zip`.
- `docs/FINAL_HANDOFF.md`: Updated Section 1 archive size to `46,422,025` bytes (~`44.27 MB`) and SHA-256 checksum to `EA804D88389A7C66BDB7A96AD6BC92D441C00DC4A865E215965A435281148BC6`, exactly matching `dist/AeroGuard_Group10.zip` on disk and `dist/CONTENTS.txt`.
- Generated build outputs: Rebuilt `dist/AeroGuard_Group10.zip` (46,422,025 bytes / 44.27 MB) and `dist/CONTENTS.txt` (232 files, SHA-256 `ea804d88389a7c66bdb7a96ad6bc92d441c00dc4a865e215965a435281148bc6`).

## Acceptance criteria (each: met / not met + evidence)
- **Demo dry-run from the extracted ZIP passed with timing recorded; mock viva answers checked:** MET.
  - Automated Playwright browser dry-run from isolated temporary extraction on port 8502 passed all 4 scripted acts in 34.57s total:
    - Act 1 (Intro & Global Sidebar Controls): 5.71s — Title banner, default $R=5.0$, and live caption verified.
    - Act 2.1 (Engine 7 @ Cycle 1): 4.28s — Green `SAFE TO FLY` badge (Decision RUL: 124.5 cyc, Median: 135.1 cyc, 80% interval: [121.1, 154.3] cyc).
    - Act 2.2 (Engine 7 @ Cycle 178): 2.03s — Amber `PLAN SOON` badge (Decision RUL: 39.2 cyc, Median: 57.3 cyc, 80% interval: [33.7, 89.1] cyc).
    - Act 2.3 (Engine 7 @ Cycle 259): 2.28s — Red `PULL NOW` badge (Decision RUL: 0.0 cyc, Median: 3.5 cyc, 80% interval: [0.0, 23.4] cyc) and ground truth tracking verified.
    - Act 2.4 (Real-time Risk Slider Sensitivity): 10.84s — Engine 7 @ 178 flips between `SAFE TO FLY` ($R=1.0$, 57.3 cyc) and `PLAN SOON` ($R=5.0$, 39.2 cyc); Test Engine 40 @ 133 flips between `PLAN SOON` ($R=5.0$, 21.6 cyc) and `PULL NOW` ($R=20.0$, 13.1 cyc).
    - Act 3.1 (Explainability): 0.03s — Tree SHAP (Sensor 4, Sensor 11) and 1D-CNN Channel Occlusion consensus verified.
    - Act 3.2 (Fleet Overview): 5.96s — Test fleet ($N=100$) counts match at $R=5.0$ (19 PULL NOW, 12 PLAN SOON, 69 SAFE TO FLY), $R=1.0$ (10 PULL NOW, 14 PLAN SOON, 76 SAFE TO FLY), and $R=20.0$ (24 PULL NOW, 15 PLAN SOON, 61 SAFE TO FLY); maintenance CSV download button verified.
    - Act 3.3 (Model Performance): 1.00s — All 6 benchmark evaluation sections verified (M0 Mean 41.91, M1 Ridge 16.20, M2 LightGBM 13.30, M3 CNN 17.32, 0.0% critical-miss rate, regime-aware 16.96).
    - Act 4 (System Architecture & Airworthiness): 0.96s — 10-stage architecture diagram, student roster, and airworthiness disclaimer verified.
  - Headless Streamlit `AppTest` dry-run against the extracted copy passed all interactions and assertions in 11.01s with 0 exceptions.
  - Mock viva executed: 10 randomly sampled questions (seed=42) from `docs/VIVA_PREP.md` (Q02, Q06, Q07, Q08, Q09, Q15, Q16, Q18, Q35, Q41) checked and confirmed 100% consistent with repository code, config, and empirical metrics.
- **FINAL_HANDOFF.md complete; the ZIP is rebuilt if anything changed:** MET.
  - `docs/FINAL_HANDOFF.md` updated with exact verified archive path (`dist/AeroGuard_Group10.zip`), inventory manifest (`dist/CONTENTS.txt`), file count (232 files), file size (`46,422,025` bytes / `44.27 MB` < 200 MB limit), SHA-256 hash (`EA804D88389A7C66BDB7A96AD6BC92D441C00DC4A865E215965A435281148BC6`), deliverable status matrix, demo-day launch commands, and student action items.
  - Round 1 finding 1 completely resolved: circular dependency eliminated by excluding `docs/FINAL_HANDOFF.md` from `dist/AeroGuard_Group10.zip`. The recorded byte size and SHA-256 hash in `docs/FINAL_HANDOFF.md` now match `dist/AeroGuard_Group10.zip` on disk and `dist/CONTENTS.txt` byte-for-byte and hash-for-hash.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts/make_submission.py` → `0` → `INFO: Verification successful: 272 passed, 3 skipped in 64.17s | AppTest passed: 4 tabs, 0 exceptions` (Archive: 46,422,025 bytes, 44.27 MB, 232 files).
- `Get-FileHash dist/AeroGuard_Group10.zip -Algorithm SHA256` → `0` → `EA804D88389A7C66BDB7A96AD6BC92D441C00DC4A865E215965A435281148BC6`.
- `(Get-Item dist/AeroGuard_Group10.zip).Length` → `0` → `46422025` bytes.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_submission.py tests/test_demo_dryrun.py` → `0` → `9 passed in 16.40s`.
- `.\.venv\Scripts\python.exe scripts/dry_run_demo.py` → `0` → `PLAYWRIGHT BROWSER DRY-RUN: 34.57s | APPTEST DRY-RUN: 11.01s (0 exceptions) | MOCK VIVA: 10/10 verified`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `275 passed in 71.51s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` (Global gate) → `0` → `90 files already formatted`.
- `python scripts/tasks.py status` → `0` → Confirmed tasks T001–T058 are `[x]`, T059 is `[ ]`.
- `Get-Process | Where-Object { $_.ProcessName -match "python|streamlit" }` → `0` → `0 lingering processes`.

## Decisions/deviations (also in DECISIONS.md)
None. All implementations adhere strictly to `AI_Project_Statement.md`, `docs/SPEC.md`, `tasklist.md`, and `AGENTS.md`.

## Fixes to earlier work
- Resolved Round 1 Finding 1: Excluded `docs/FINAL_HANDOFF.md` from `scripts/make_submission.py` to eliminate circular dependency between the submission archive and its handoff summary document. Updated `docs/FINAL_HANDOFF.md` to reflect the exact verified archive byte size (46,422,025 bytes) and SHA-256 hash (`EA804D88389A7C66BDB7A96AD6BC92D441C00DC4A865E215965A435281148BC6`). Added regression assertions in `tests/test_submission.py`.

## Notes for next agent
- Final submission archive `dist/AeroGuard_Group10.zip` (46,422,025 bytes, 44.27 MB, 232 files) and `dist/CONTENTS.txt` are built, isolated-verified, and permanently synchronized with `docs/FINAL_HANDOFF.md`.
- All global gates (pytest 275 passed, ruff check clean, ruff format clean) pass.
- Zero lingering background processes remain.
- The next agent is the fresh verifier subagent for T059 Round 2.
