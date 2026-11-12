# T044 build report · round 1

## Files changed
- `scripts/run_all.py` (new): End-to-end pipeline runner defining the 17 ordered `PIPELINE_STEPS` (`download_data` through `make_samples`), per-step timing summary, stop-on-error via `subprocess.run([sys.executable, "-m", ...], check=True)`, `--list`, and `--from-step <name>`.
- `tests/test_run_all.py` (new): 7 unit tests verifying exact step order, `--list` output, `--from-step` slicing, invalid step error handling, stop-on-error behavior, and `main()` exit codes.
- `docs/TEST_EVIDENCE.md` (new): Reproducibility evidence under `## Reproducibility` recording the old-vs-new metric comparison, checkpoint hash check, and full 17-step execution timings.
- Regenerated artifact files from executing `scripts/run_all.py` (timestamp / epoch-duration metadata updates only; 0 metric changes):
  - `models/fd001/calibration.json`, `models/fd001/lgbm_calibration.json`, `models/fd001/metadata.json`
  - `models/fd002_regime/calibration.json`, `models/fd002_regime/kmeans.joblib`, `models/fd002_regime/metadata.json`
  - `reports/metrics/*.json` (14 tracked metric JSONs: `baselines_fd001.json`, `calibration_fd001.json`, `cnn_fd001.json`, `cnn_history_fd001.json`, `cnn_mse_fd001.json`, `cnn_mse_history_fd001.json`, `cnn_mse_seeds_fd001.json`, `cnn_seeds_fd001.json`, `cross_condition.json`, `decision_fd001.json`, `eda_summary.json`, `lgbm_fd001.json`, `policy_fd001.json`, `summary.json`)

## Acceptance criteria (each: met / not met + evidence)
1. **`scripts/run_all.py` runs all 17 stages in exact dependency order with timing, stop-on-error (`check=True`), `--from-step`, and `--list`**: **met** — `scripts/run_all.py --list` prints all 17 stages in exact order (`download_data` -> `eda` -> `train_baselines` -> `train_lgbm` -> `train_cnn_quantile` -> `evaluate_cnn` -> `train_cnn_mse` (`--kind mse --seeds 42`, using `aeroguard.config.SEED`) -> `calibrate` -> `evaluate_decisions` -> `run_policy` -> `cross_condition` -> `regime --report` -> `train_regime` -> `explain_report` -> `summarize` -> `make_diagrams` -> `make_samples`); `tests/test_run_all.py` tests `--from-step`, `--list`, and stop-on-error (`7 passed`).
2. **Pre-run `reports/metrics/*.json` backed up outside repo, full `scripts/run_all.py` run end-to-end, key metrics (`rmse`, `coverage`, `failures`) compared within `<= 1%` relative diff**: **met** — All 16 JSON files were backed up outside the repo before running `.\.venv\Scripts\python.exe scripts\run_all.py` (exit code `0`, `114.68 s`); `compare_repro.py` found `250/250` exact matches (`max abs diff = 0.000000`, `max rel diff = 0.000000%`, `0` violations), and all 3 CNN `.pt` checkpoints preserved identical SHA-256 hashes.
3. **Reproducibility results recorded in `docs/TEST_EVIDENCE.md` (and non-determinism fixes in `docs/DECISIONS.md` if needed)**: **met** — Created `docs/TEST_EVIDENCE.md` with `## Reproducibility`, timing table, and old-vs-new metric comparisons; no non-determinism violations occurred, so `docs/DECISIONS.md` needed no additions.
4. **All Verify commands and global gates pass**: **met** — `scripts/run_all.py --list`, `scripts/run_all.py`, `pytest -q` (`226 passed`), and `ruff check .` (`All checks passed!`) all exited `0`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe scripts\run_all.py` → `0` → `Pipeline Timing Summary (total: 114.68 s)` across all 17 stages on Windows 11 with CUDA GPU.
- `.\.venv\Scripts\python.exe "C:\Users\mohsi\.gemini\antigravity\brain\2a98d1ed-364d-4029-9c92-3b9a82e65762\scratch\compare_repro.py"` → `0` → `Compared 16 JSON files, 250 target metric values (rmse, rmse_uncapped, coverage, coverage_calibrated, failures). Exact matches: 250/250. Max abs diff: 0.000000. Max rel diff: 0.000000% (tolerance: 1.00%). Violations: 0.`
- `.\.venv\Scripts\python.exe scripts\run_all.py --list` → `0` → Printed all 17 `AeroGuard End-to-End Pipeline Steps` (`1. download_data` through `17. make_samples`).
- `git grep -n -E "\b(125|30|0\.05|0\.95|42)\b" -- scripts/run_all.py` → `1` → No output (0 hard-coded SPEC constants in `scripts/run_all.py`).
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `226 passed in 56.39s` (219 existing tests + 7 new tests in `tests/test_run_all.py`).
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `git status --short; Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue` → `0` → Listed 3 new files (`docs/TEST_EVIDENCE.md`, `scripts/run_all.py`, `tests/test_run_all.py`) and 20 timestamp/duration-refreshed artifacts under `models/` and `reports/metrics/`; no leftover Streamlit processes.
- `git diff --stat` → `0` → `20 files changed, 88 insertions(+), 88 deletions(-)` (metadata timestamps, per-epoch `seconds` timings, and `kmeans.joblib` unchanged byte count `301055`).

## Decisions/deviations (also in DECISIONS.md)
- None required. Passing `--kind mse --seeds str(SEED)` for the `train_cnn_mse` step matches SPEC §8 (single seed `SEED`) and reproduces the committed `cnn_mse.pt` and `cnn_mse_seeds_fd001.json` bit-for-bit.

## Fixes to earlier work
- None required.

## Notes for next agent
- Full pipeline execution takes ~115 s on this RTX 5060 GPU; only timestamp/timing metadata and `kmeans.joblib` binary serialization header changed across committed outputs, with 100% deterministic metric reproduction across all 16 JSON files in `reports/metrics/`.
- The one-off reproducibility comparison helper remains outside the repository in the conversation scratch directory (`compare_repro.py`); temporary backup files under `$env:TEMP\aeroguard_t044_baseline_metrics` were removed.
