# T027 build report · round 1

## Files changed
- `aeroguard/policy.py` (created): Implements `simulate_policy(trajectories, rul_col, cost_wasted, cost_failure, pull_threshold)` and `evaluate_policy_cost(total_wasted_cycles, failures, cost_wasted, cost_failure)` according to `docs/SPEC.md` §11 and §13. Simulates run-to-failure operational maintenance across engine trajectories: walks cycle `t = 1..T`, triggers pull at the first cycle where action is `PULL NOW` (`rul <= pull_threshold` or action string `"PULL NOW"`), records `wasted = T - t` (`0` if never pulled / failed), and computes total and per-engine costs.
- `aeroguard/run_policy.py` (created): Full CLI pipeline and visualization suite (`run_policy_simulation`, `plot_policy_tradeoff`, `plot_policy_cost`, `parse_args`, `main`) for FD001 holdout engines (`val` ∪ `calib`, `n=30`, `6224` total cycles). Simulates Quantile CNN across `POLICY_R_GRID = (1, 2, 3, 5, 8, 10, 15, 20)` with calibrated lower curves, LightGBM point benchmark, and Oracle comparator; asserts in-service failures are non-increasing in `R`; evaluates cost sensitivity for failure penalty costs in `{50.0, 150.0, 500.0}`; selects optimal `R*` minimising total cost; and saves `reports/metrics/policy_fd001.json` plus two 150-dpi PNG figures.
- `tests/test_policy.py` (created): 10 unit and behavioral tests covering exact pull cycle and wasted life on toy engines, failure and zero-wasted behavior when threshold is never reached, cost arithmetic under custom cost parameters, oracle policy achieving 0 failures and bounded wasted cycles (`wasted <= 15`), action string support, cycle re-ordering / `last_cycle` inference, input validation / edge cases, end-to-end `run_policy_simulation` on FD001 holdout with temporary directories, figure creation with zero leaking Matplotlib handles, and CLI `main` exit code 0.
- `reports/metrics/policy_fd001.json` (created): 28,103 bytes; contains metadata (`n_holdout_engines=30`, `cost_wasted=1.0`, `default_cost_failure=150.0`, `sensitivity_failure_costs=[50.0, 150.0, 500.0]`), optimal `R*` mappings, full records for all 8 CNN cost ratios (`cnn_policies` and `by_r`), comparator records (`lgbm_point` and `oracle`), and per-engine pull cycles.
- `reports/figures/policy_tradeoff_fd001.png` (created): 111,811 bytes; 150-dpi 1×2 panel displaying in-service failures and mean wasted cycles vs. `R` with horizontal benchmark markers for LightGBM and Oracle.
- `reports/figures/policy_cost_fd001.png` (created): 94,933 bytes; 150-dpi plot showing total policy cost vs. `R` across failure costs {50, 150, 500} with star markers highlighting optimal `R* = 1`.
- `docs/runs/T027_build.md` (created): Round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Failures non-increasing in R (assert in code).
  - Status: met.
  - Evidence: `assert all(curr <= prev for prev, curr in zip(failures_list, failures_list[1:], strict=False))` executed and passed during CLI run and unit tests. On FD001 holdout (`n=30`), `failures` is `0` across every `R` in `POLICY_R_GRID = (1, 2, 3, 5, 8, 10, 15, 20)`. In addition, SPEC §1 criterion `failures at R >= 5 <= failures at R = 1` is explicitly asserted and verified.
- Criterion 2: Save `reports/metrics/policy_fd001.json` and 2 figures (`policy_tradeoff_fd001.png`, `policy_cost_fd001.png`).
  - Status: met.
  - Evidence: `reports/metrics/policy_fd001.json` exists (28,103 B) with valid schema and honest metrics. Both figures exist (`policy_tradeoff_fd001.png` 111,811 B; `policy_cost_fd001.png` 94,933 B) at 150 dpi, inspected visually via `read_file` with clean layout, legends, and markers.
- Criterion 3: Unit tests pass (`tests/test_policy.py`).
  - Status: met.
  - Evidence: `.\.venv\Scripts\python.exe -m pytest tests/test_policy.py -q` passed 10/10 tests in `4.69 s`.
- Key honest simulation metrics on FD001 holdout (`n=30` engines):
  - Oracle: `failures = 0`, `mean_wasted_cycles = 15.00`, `total_wasted_cycles = 450.0`, `total_cost = 450.0`
  - LightGBM point: `failures = 0`, `mean_wasted_cycles = 15.80`, `total_wasted_cycles = 474.0`, `total_cost = 474.0`
  - CNN (R=1, tau=0.50): `failures = 0`, `mean_wasted_cycles = 16.17`, `total_wasted_cycles = 485.0`, `total_cost = 485.0`
  - CNN (R=2, tau=0.33): `failures = 0`, `mean_wasted_cycles = 20.67`, `total_wasted_cycles = 620.0`, `total_cost = 620.0`
  - CNN (R=3, tau=0.25): `failures = 0`, `mean_wasted_cycles = 22.87`, `total_wasted_cycles = 686.0`, `total_cost = 686.0`
  - CNN (R=5, tau=0.17): `failures = 0`, `mean_wasted_cycles = 26.57`, `total_wasted_cycles = 797.0`, `total_cost = 797.0`
  - CNN (R=8, tau=0.11): `failures = 0`, `mean_wasted_cycles = 28.33`, `total_wasted_cycles = 850.0`, `total_cost = 850.0`
  - CNN (R=10, tau=0.09): `failures = 0`, `mean_wasted_cycles = 30.00`, `total_wasted_cycles = 900.0`, `total_cost = 900.0`
  - CNN (R=15, tau=0.06): `failures = 0`, `mean_wasted_cycles = 34.43`, `total_wasted_cycles = 1033.0`, `total_cost = 1033.0`
  - CNN (R=20, tau=0.05): `failures = 0`, `mean_wasted_cycles = 37.60`, `total_wasted_cycles = 1128.0`, `total_cost = 1128.0`
  - Optimal R* by failure cost: `R* = 1` across all failure penalty costs {50.0, 150.0, 500.0} because failures are 0 across all R and wasted cycles increase monotonically with R.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_policy.py -q` (Verify) → 0 → `10 passed in 4.69s`
- `.\.venv\Scripts\python.exe -m aeroguard.run_policy` (Verify) → 0 → `Maintenance Policy Simulation Complete (FD001, engines=30, runtime=0.72 s)`
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/policy_fd001.json')); print(d['optimal_r_by_failure_cost'])"` → 0 → `{'50.0': 1, '150.0': 1, '500.0': 1}`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `120 passed in 25.70s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `Select-String -Path aeroguard\policy.py,aeroguard\run_policy.py -Pattern '\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80)\b'` → 0 → no hits (zero hard-coded constants)
- `git status --short` → 0 → clean scoped file list

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- Task T028 (`aeroguard/summarize.py`) can consume `reports/metrics/policy_fd001.json` directly. Key structures available:
  - `payload["cnn_policies"]`: list of records for R in `POLICY_R_GRID`
  - `payload["by_r"][str(R)]`: dict for fast lookup by R
  - `payload["comparators"]["lgbm_point"]` and `payload["comparators"]["oracle"]`
  - `payload["optimal_r_by_failure_cost"]`: optimal R mapping
- In the viva/report, highlight that CNN (R=1) achieves `0` failures and only `16.17` mean wasted cycles per engine, approaching the theoretical Oracle bound (`15.00` cycles) within 1.17 cycles, while increasing conservatism to R=20 increases mean wasted cycles to `37.60` cycles while keeping failures at 0.
