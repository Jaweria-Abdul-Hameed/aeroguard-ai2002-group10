# T026 build report · round 1

## Files changed
- `aeroguard/evaluate_decisions.py` (created): CLI pipeline and helpers (`build_cost_ratio_grid`, `compute_decision_metrics`, `plot_decision_confusion`, `plot_decision_vs_r`, `run_evaluate_decisions`, `parse_args`, `main`) that load `models/fd001/cnn.pt`, `models/fd001/calibration.json` (`s_lower`), and `models/fd001/lgbm_point.txt`; evaluate `test_last` (`n=100`) and `holdout` (`val` ∪ `calib`, all cycles, `n=6224`) at `R` in `{1.0, 5.0, 20.0}` (CNN) and LightGBM point (`yhat`, `R=None`) using 3x3 confusion matrices (row=true, col=pred, order `ACTIONS`), accuracy, sklearn `macro_f1`, `PULL NOW` recall, `critical_miss_rate`, `late_rate`, and `mean_decision_rul`; sweep `R` from `1.0` to `20.0` in steps of `0.5` (`39` points per split) while asserting `late_rate` is non-increasing in `R`; and save `reports/metrics/decision_fd001.json` plus two 150-dpi PNG figures.
- `tests/test_evaluate_decisions.py` (created): 4 behavioral tests covering hand-computed 3x3 confusion matrix / accuracy / sklearn macro-F1 / `PULL NOW` recall / critical-miss rate / strict late rate / zero-pull edge case, cost-ratio grid construction and input validation, end-to-end `run_evaluate_decisions` execution with synthetic artifacts (verifying JSON schema, `records` count `8`, `sweep` monotonicity for `late_rate`/`critical_miss_rate`/`pull_now_share`/`mean_decision_rul`, LightGBM point baseline, and 150-dpi PNGs with zero leaked Matplotlib figures), and CLI/guard checks proving the `AssertionError` triggers when an inverted lower curve breaks `late_rate` monotonicity.
- `reports/metrics/decision_fd001.json` (created): 28,194 bytes; 8 evaluation `records` (`test_last` and `holdout` × `{CNN R=1, CNN R=5, CNN R=20, LGBM point}`) and 39-point `sweep` arrays per split.
- `reports/figures/decision_confusion_fd001.png` (created): 161,774 bytes; 150-dpi 1×3 row-normalized holdout confusion matrix heatmaps for `R = 1, 5, 20` annotated with counts and row shares, visually verified via `read_file`.
- `reports/figures/decision_vs_R_fd001.png` (created): 108,588 bytes; 150-dpi dual-panel curves of `late_rate`, `critical_miss_rate`, and `pull_now_share` vs. `R` (`1..20`, step `0.5`) on `test_last` and `holdout`, visually verified via `read_file`.
- `docs/runs/T026_build.md` (created): Round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `aeroguard/evaluate_decisions.py` CLI evaluates CNN + calibration on `test_last` and `holdout` at `R ∈ {1, 5, 20}` (plus LightGBM point) and sweeps `R` from `1` to `20` step `0.5`, saving `reports/metrics/decision_fd001.json` and 2 figures (`decision_confusion_fd001.png`, `decision_vs_R_fd001.png`), with `late_rate` non-increasing in `R` asserted in code.
  - Status: met.
  - Evidence: `.\.venv\Scripts\python.exe -m aeroguard.evaluate_decisions` exited `0` in `1.14 s`, executing `assert all(curr <= prev for prev, curr in zip(late_rates, late_rates[1:], strict=False))` on both `test_last` and `holdout` sweeps and producing `reports/metrics/decision_fd001.json` (`['subset', 'actions', 'eval_cost_ratios', 'sweep_step', 'records', 'sweep', 'created']`), `reports/figures/decision_confusion_fd001.png` (161,774 B), and `reports/figures/decision_vs_R_fd001.png` (108,588 B). Both 150-dpi figures were inspected directly via `read_file` with no overlapping labels or truncated legends.
  - Key honest metrics (`reports/metrics/decision_fd001.json`):
    - `test_last` (`n=100`): CNN `R=1` acc `0.8800`, macro-F1 `0.7615`, `PULL NOW` recall `0.7000`, crit-miss `0.0000`, late rate `0.4400`, mean dec RUL `72.6391`; `R=5` acc `0.8600`, macro-F1 `0.7292`, `PULL NOW` recall `1.0000`, crit-miss `0.0000`, late rate `0.1700`, mean dec RUL `56.8315`; `R=20` acc `0.7500`, macro-F1 `0.5827`, `PULL NOW` recall `1.0000`, crit-miss `0.0000`, late rate `0.0200`, mean dec RUL `44.2134`; LightGBM point acc `0.9300`, macro-F1 `0.8346`, `PULL NOW` recall `0.7000`, crit-miss `0.0000`, late rate `0.6200`, mean RUL `77.1556`.
    - `holdout` (`n=6224`): CNN `R=1` acc `0.9259`, macro-F1 `0.8164`, `PULL NOW` recall `0.8646`, crit-miss `0.0000`, late rate `0.3695`, mean dec RUL `81.9342`; `R=5` acc `0.8898`, macro-F1 `0.7383`, `PULL NOW` recall `0.9979`, crit-miss `0.0000`, late rate `0.1322`, mean dec RUL `67.3482`; `R=20` acc `0.7789`, macro-F1 `0.5995`, `PULL NOW` recall `1.0000`, crit-miss `0.0000`, late rate `0.0321`, mean dec RUL `55.4039`; LightGBM point acc `0.9524`, macro-F1 `0.8919`, `PULL NOW` recall `0.8875`, crit-miss `0.0000`, late rate `0.4369`, mean RUL `86.7134`.
  - Unit tests (`tests/test_evaluate_decisions.py`) pass `4 passed in 3.93s`, and full gates pass (`110 passed in 25.25s`, `ruff check .` `All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m aeroguard.evaluate_decisions --help` → 0 → displayed CLI `--help` with `--subset` option
- `.\.venv\Scripts\python.exe -m aeroguard.evaluate_decisions` (Verify) → 0 → `Completed decision evaluation on FD001 in 1.14 s (8 records, 39 sweep points/split)`
- `.\.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/metrics/decision_fd001.json')); print(list(d.keys()))"` (Verify) → 0 → `['subset', 'actions', 'eval_cost_ratios', 'sweep_step', 'records', 'sweep', 'created']`
- `.\.venv\Scripts\python.exe -m pytest tests\test_evaluate_decisions.py -q` → 0 → `4 passed in 3.93s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `110 passed in 25.25s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `Select-String -Path aeroguard\evaluate_decisions.py -Pattern '\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80)\b'` → 0 → 5 benign plotting layout/tick/rotation hits (`15` deg tick rotation, `[1, 5, 10, 15, 20]` axis ticks, `0.10`/`0.90` `subplots_adjust`, `1.15` y-padding); zero hard-coded SPEC constants
- `git status --short` → 0 → lists only `aeroguard/evaluate_decisions.py`, `tests/test_evaluate_decisions.py`, `reports/metrics/decision_fd001.json`, `reports/figures/decision_confusion_fd001.png`, `reports/figures/decision_vs_R_fd001.png`, and `docs/runs/T026_build.md`

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `reports/metrics/decision_fd001.json` stores `records` (`test_last` and `holdout` × `cnn_quantile` at `R` in `{1.0, 5.0, 20.0}` plus `lgbm` with `R=None`) and `sweep` (`test_last` and `holdout` × `R=1.0..20.0` step `0.5`), ready for T028 (`aeroguard/summarize.py`), T039 (`aeroguard/ui/performance.py`), and T044 (`scripts/run_all.py`).
- On FD001, `critical_miss_rate` is `0.0000` across every evaluated `R` (`1..20`) on both `test_last` and `holdout`, while raising `R` from `1` to `5` to `20` lowers `late_rate` from `44.0% → 17.0% → 2.0%` on `test_last` (`37.0% → 13.2% → 3.2%` on `holdout`) and lifts `PULL NOW` recall from `70.0% → 100.0%` (`86.5% → 99.8% → 100.0%` on `holdout`).
- For T027 (`aeroguard/policy.py`, `aeroguard/run_policy.py`), holdout per-cycle CNN quantile predictions + `models/fd001/calibration.json` (`s_lower`) + `aeroguard.decision.decision_rul` will reproduce the same per-cycle decision RUL trajectories on `prepared.holdout()`.
