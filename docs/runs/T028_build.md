# T028 build report · round 1

## Files changed
- `aeroguard/summarize.py` (created): Implements `build_summary(metrics_dir)`, `generate_tables(summary, tables_dir)`, `generate_results_notes(summary, tables_dir)`, `resolve_summary_path(summary, path_str)`, `run_summarize(metrics_dir, tables_dir, summary_out)`, and CLI `main` according to `docs/SPEC.md` §12 and tasklist T028. Assembles core model split metrics across all baseline and neural architectures, adds conformal calibration adjustments (`coverage_calibrated`, `mean_width_calibrated`), includes top-level aggregate blocks for `cnn_seeds`, `decision` (at R = 1, 5, 20 and LightGBM point baseline), and `policy` (failures, wasted cycles, and costs per R), exports 5 GitHub-flavored Markdown tables, and writes `RESULTS_NOTES.md` with factual bracketed JSON citations (`[summary.<key_path>]`).
- `tests/test_summarize.py` (created): 6 comprehensive unit and behavioral tests covering path traversal and error handling, SPEC §12 schema compliance, table structure and formatting across custom directories, bullet count and 100% citation traceability of `RESULTS_NOTES.md` to `summary.json`, end-to-end pipeline and CLI execution with argument parsing, and preservation of future sections (e.g., Cross-condition or Explainability).
- `reports/metrics/summary.json` (created): 11,540 bytes; nested machine-readable dictionary storing point, uncapped, interval, and calibrated metrics for `mean_baseline`, `ridge`, `lgbm`, `lgbm_quantile`, `cnn_quantile`, `cnn_mse`, plus `cnn_seeds`, `decision`, and `policy` top-level blocks.
- `reports/tables/model_comparison_fd001.md` (created): Markdown table summarizing test-last point metrics (RMSE, MAE, NASA sum, Late Rate %, RMSE Uncapped) across all 6 models.
- `reports/tables/interval_comparison_fd001.md` (created): Markdown table contrasting raw vs. CQR-calibrated 80% prediction interval coverage and mean width on test_last, val, and test_all splits.
- `reports/tables/cnn_seeds_fd001.md` (created): Markdown table reporting test-last metrics for seeds 42, 7 (Selected), and 2026, alongside aggregate mean and standard deviation.
- `reports/tables/decision_fd001.md` (created): Markdown table presenting cost-aware decision rule performance (Accuracy, Macro-F1, PULL NOW Recall, Critical-Miss Rate, Late Rate, Decision RUL) across cost ratios R ∈ {1, 5, 20} on test-last and holdout engines.
- `reports/tables/policy_fd001.md` (created): Markdown table detailing full trajectory run-to-failure operational maintenance simulations across all R in `POLICY_R_GRID` and comparator policies (LightGBM point and Oracle).
- `reports/tables/RESULTS_NOTES.md` (created): 14 factual bullets interpreting benchmark rankings, ablation impact, seed consistency, conformal coverage correction, decision slider conservatism, zero critical misses, and zero in-service failures in policy simulation.
- `docs/runs/T028_build.md` (created): Round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: All files exist (`reports/metrics/summary.json`, 5 Markdown tables in `reports/tables/`, and `reports/tables/RESULTS_NOTES.md`).
  - Status: met.
  - Evidence: Verified via `Test-Path` and directory inspection:
    - `reports/metrics/summary.json` (11,540 B)
    - `reports/tables/model_comparison_fd001.md` (542 B)
    - `reports/tables/interval_comparison_fd001.md` (752 B)
    - `reports/tables/cnn_seeds_fd001.md` (668 B)
    - `reports/tables/decision_fd001.md` (1,061 B)
    - `reports/tables/policy_fd001.md` (1,241 B)
    - `reports/tables/RESULTS_NOTES.md` (6,412 B)
- Criterion 2: Every number in `RESULTS_NOTES.md` traceable to `summary.json` (spot-check 5 in the log).
  - Status: met.
  - Evidence: 55 total bracketed citations in `RESULTS_NOTES.md` were checked and resolved with 100% success against `summary.json`. 5 spot-checked in this log:
    1. `[summary.lgbm.test_last.rmse]` = `13.3045` (LightGBM point RMSE on `test_last`)
    2. `[summary.cnn_quantile.test_last.rmse]` = `17.3194` (Quantile 1D-CNN median RMSE on `test_last`)
    3. `[summary.cnn_quantile.test_last.coverage_calibrated]` = `0.8600` (86.00% CQR-calibrated 80% coverage on `test_last`)
    4. `[summary.decision.test_last.5.late_rate]` = `0.1700` (Late rate suppressed to 17.00% at R=5 on `test_last`)
    5. `[summary.policy.by_r.1.mean_wasted_cycles]` = `16.1667` (Mean wasted life of 16.17 cycles per engine at R=1, approaching Oracle bound 15.00)

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m aeroguard.summarize` (Verify) → 0 → `AeroGuard Summary Generation Complete`
- `Get-Content reports\tables\model_comparison_fd001.md` (Verify) → 0 → printed valid 6-model comparison Markdown table
- `.\.venv\Scripts\python.exe -m pytest tests\test_summarize.py -q` → 0 → `6 passed in 1.68s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `126 passed in 26.36s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `Select-String -Path aeroguard\summarize.py -Pattern '\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50)\b'` → 0 → no hits in active code (zero hard-coded magic constants)
- `git status --short` → 0 → clean scoped file list

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T028a is Audit Checkpoint 2 (Phases 3–4, covering tasks T018–T028).
- All summary artifacts are in place:
  - `reports/metrics/summary.json` provides direct dotted access `summary.<model_id>.<split>.<metric>` for report/slide placeholders.
  - `aeroguard.summarize.resolve_summary_path(summary, "summary.<path>")` is available for verifying any metric citation.
  - `reports/tables/RESULTS_NOTES.md` contains 14 factual bullets, each linked to `summary.json`. Future tasks T030, T031, and T033 can append or update `## Cross-condition` and `## Explainability` sections without breaking existing content.
