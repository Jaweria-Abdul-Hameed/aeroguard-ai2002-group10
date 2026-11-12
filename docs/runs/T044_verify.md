VERDICT: PASS
SUMMARY: scripts/run_all.py executes all 17 pipeline steps end-to-end in 222.76 s with 250/250 exact metric matches (0.000000% max relative diff across 16 JSONs), identical CNN checkpoint hashes, verified docs/TEST_EVIDENCE.md, and all gates green (226 passed, ruff clean).

## Re-run evidence
- `.\.venv\Scripts\python.exe scripts\run_all.py --list` → `0` → Printed all 17 ordered steps (`1. download_data` through `17. make_samples`) with module invocations and descriptions.
- `.\.venv\Scripts\python.exe scripts\run_all.py` → `0` → Executed all 17 steps in order on CUDA GPU (`Pipeline Timing Summary (total: 222.76 s)`).
- `.\.venv\Scripts\python.exe scripts\run_all.py --from-step make_samples` → `0` → Resumed cleanly from `make_samples` (`1/1` step completed in `11.56 s`).
- Reproducibility check (pre-run backup of `reports/metrics/*.json` vs. post-run outputs + `.pt` SHA-256 hashes) → `0` → `JSON files compared: 16`, `Target metric values: 250, exact=250, max_abs=0.000000, max_rel=0.000000%, violations=0`, `Non-volatile payload diffs: []`; SHA-256 hashes unchanged (`models/fd001/cnn.pt`: `150742fabdb66e86a21028acd89f11f5e35d98ccd6d81408e9bee6997b416021`, `models/fd001/cnn_mse.pt`: `7bdb3b2d8159e8cfc7e2b360ed3fe7c21f37042c5b6925e2c6afcb433f1321ca`, `models/fd002_regime/cnn.pt`: `f9f585c74659040d769111a6b6058f04cad4e1449dab7783648c0c558204f30b`).
- Programmatic check of `docs/TEST_EVIDENCE.md` tables against `reports/metrics/*.json` → `0` → Every reported number in sections 1–5 (`summary.json`, `cnn_seeds_fd001.json`, `calibration_fd001.json`, `policy_fd001.json`, `cross_condition.json`) matches disk JSONs exactly.
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `226 passed in 53.89s` (including all 7 tests in `tests/test_run_all.py`).
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `git grep -n -E "\b(125|30|0\.05|0\.95|42)\b" -- scripts/run_all.py tests/test_run_all.py` → `1` → No matches (constants imported from `aeroguard.config`: `ROOT`, `SEED`).
- `Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue; Get-CimInstance Win32_Process -Filter "Name like '%python%'"` → `0` → Zero Streamlit or AeroGuard Python processes left running.

## Acceptance criteria
- **`run_all.py --list` prints all steps:** **PASS** — `--list` prints all 17 steps in exact dependency order (`download_data` → `eda` → `train_baselines` → `train_lgbm` → `train_cnn_quantile` → `evaluate_cnn` → `train_cnn_mse` → `calibrate` → `evaluate_decisions` → `run_policy` → `cross_condition` → `regime` (`--report`) → `train_regime` → `explain_report` → `summarize` → `make_diagrams` → `make_samples`), and `--from-step` / stop-on-error via `subprocess.run([sys.executable, "-m", ...], check=True)` are verified both by CLI run and by 7 tests in `tests/test_run_all.py`.
- **Full run succeeds:** **PASS** — Full 17-step execution of `.\.venv\Scripts\python.exe scripts\run_all.py` completed cleanly with exit code `0` in `222.76 s`.
- **Reproducibility table written (within <= 1% tolerance):** **PASS** — Independent re-run confirmed 250/250 exact matches (`0.000000%` max relative diff, `0` violations) across all 16 JSON files in `reports/metrics/` and identical SHA-256 hashes on all 3 CNN `.pt` checkpoints; `docs/TEST_EVIDENCE.md` exists with `## Reproducibility`, timing table, and verified old-vs-new metric tables.

## Additional verifier checks
- **Scope & git diff (`git status --short`, `git diff --stat`, `git diff -- tests`):** Only `scripts/run_all.py`, `tests/test_run_all.py`, `docs/TEST_EVIDENCE.md`, `docs/runs/T044_build.md`, and the 20 timestamp/timing-refreshed artifacts in `models/` and `reports/metrics/` were touched. `git diff -- tests` is empty; no existing tests were modified, skipped, or weakened.
- **SPEC compliance & code quality:** `scripts/run_all.py` imports `ROOT` and `SEED` from `aeroguard.config`, includes module and Google-style docstrings, type hints, clean error handling, and no dead code.
- **`docs/DECISIONS.md`:** No new decisions added in T044; existing T023 entry remains valid and unchanged.
