VERDICT: PASS
SUMMARY: Policy simulation on FD001 holdout (30 engines) verified 0 in-service failures across all R in POLICY_R_GRID (mean wasted life 16.17 cycles at R=1 vs. Oracle 15.00 and LightGBM 15.80 cycles) with optimal R*=1 across failure penalties {50, 150, 500}, valid metrics JSON, two 150-dpi figures, and 120/120 passing tests.

## Re-run evidence (command → exit code → summary line)
- `.\.venv\Scripts\python.exe -m pytest tests\test_policy.py -q` → 0 → `10 passed in 4.69s`
- `.\.venv\Scripts\python.exe -m aeroguard.run_policy` → 0 → `Maintenance Policy Simulation Complete (FD001, engines=30, runtime=0.73 s)`
- `.\.venv\Scripts\python.exe -m pytest -q` → 0 → `120 passed in 25.86s`
- `.\.venv\Scripts\python.exe -m ruff check .` → 0 → `All checks passed!`
- `Select-String -Path aeroguard\policy.py,aeroguard\run_policy.py -Pattern '\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80)\b'` → 0 → `(no hits)`
- `git status --short` → 0 → clean scoped file list (7 files: `aeroguard/policy.py`, `aeroguard/run_policy.py`, `docs/runs/T027_build.md`, `reports/figures/policy_cost_fd001.png`, `reports/figures/policy_tradeoff_fd001.png`, `reports/metrics/policy_fd001.json`, `tests/test_policy.py`)
- `git diff -- tests` → 0 → `(no modifications to existing tests; only new tests/test_policy.py added)`

## Acceptance criteria (each: PASS/FAIL + evidence)
- Criterion 1 (Failures non-increasing in R asserted in code): PASS. `assert all(curr <= prev for prev, curr in zip(failures_list, failures_list[1:], strict=False))` in `aeroguard/run_policy.py:444` verified. On FD001 holdout (`n=30`), `failures = [0, 0, 0, 0, 0, 0, 0, 0]` across `POLICY_R_GRID = (1, 2, 3, 5, 8, 10, 15, 20)`. Additionally, `failures(R>=5) <= failures(R=1)` is asserted and passes.
- Criterion 2 (JSON + 2 figures generated and valid): PASS.
  - `reports/metrics/policy_fd001.json` exists (28,103 bytes) containing honest evaluation records for 30 holdout engines across all 8 CNN cost ratios, comparators (`oracle`: 0 failures, 15.00 mean wasted cycles; `lgbm_point`: 0 failures, 15.80 mean wasted cycles), optimal R* mapping (`{"50.0": 1, "150.0": 1, "500.0": 1}`), and per-engine pull cycles.
  - `reports/figures/policy_tradeoff_fd001.png` exists (111,811 bytes, 150 dpi, 1x2 panel for failures and mean wasted cycles vs. R with LightGBM and Oracle benchmark lines).
  - `reports/figures/policy_cost_fd001.png` exists (94,933 bytes, 150 dpi, cost curves across failure penalties {50, 150, 500} with star marker highlighting optimal `R* = 1`).
- Criterion 3 (Unit and behavioral tests pass): PASS. `tests/test_policy.py` contains 10 behavioral test functions testing exact pull cycles on toy trajectories, failure and zero-wasted handling when threshold is never reached, cost arithmetic with custom costs, oracle 0 failures and bounded wasted cycles (<= 15), action string columns, cycle sorting, input validation, end-to-end simulation in temp directories, figure closing/leak prevention, and CLI entry point. All 10 passed in 4.69 s.
- Global gates: PASS. Pytest suite 120 passed in 25.86 s; Ruff check clean.
- Code quality & SPEC compliance: PASS. Function signature `simulate_policy(trajectories, rul_col, cost_wasted, cost_failure, pull_threshold)` conforms strictly to SPEC §13; constants imported from `aeroguard.config`; module/function docstrings and type hints present throughout.
- Process hygiene: PASS. No background processes running.

## Findings (FAIL only; numbered: file:line → problem → required fix)
None.
