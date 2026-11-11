VERDICT: PASS
SUMMARY: Cost-aware decision rule (`aeroguard/decision.py`) and 14 behavioral tests (`tests/test_decision.py`) pass all SPEC §10/§13 checks (`14 passed in 0.22s`, full suite `106 passed in 27.84s`, `ruff` clean).

## Re-run evidence
- `.\.venv\Scripts\python.exe -m pytest tests\test_decision.py -q` → exit code `0` → `14 passed in 0.22s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (gate) → exit code `0` → `106 passed in 27.84s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (gate) → exit code `0` → `All checks passed!`.
- `git status --short` / `git diff` / `git diff --staged` → exit code `0` → untracked T025 files only (`aeroguard/decision.py`, `tests/test_decision.py`, `docs/runs/T025_build.md`); empty tracked diff.
- `git diff -- tests` → exit code `0` → empty diff (no existing tests deleted, skipped, or weakened).
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80|0\.25|0\.5)\b" -- aeroguard/decision.py` → exit code `1` → 0 matches (all SPEC §3 constants imported from `aeroguard/config.py`).
- Python signature, edge-case, and monotonicity spot-check (`inspect.signature`, `float32` curve inputs, `dtype=<U11`, epsilon brackets around `R=1,3,9,19,20`) → exit code `0` → exact SPEC §13 signatures (`action_from_rul`, `decision_quantile`, `decision_rul`, `explain_tau`, `true_action`), `explain_tau(5)` single-sentence output verified, and `0` monotonicity violations.
- `Get-CimInstance Win32_Process -Filter "name LIKE '%streamlit%' OR (name LIKE '%python%' AND CommandLine LIKE '%Ai Project%')"` → exit code `0` → 0 stray Python/Streamlit processes running in the workspace.

## Acceptance criteria
- `decision_quantile(R)`, `decision_rul(lower_curve, R)`, `action_from_rul(rul)`, `true_action(y_capped)`, and `explain_tau(R) -> str` implemented per SPEC §10 and §13: **PASS** — Verified all five functions in `aeroguard/decision.py` with SPEC §13 parameter names/signatures, constants imported from `aeroguard.config` (`ACTIONS`, `MEDIAN_INDEX`, `PLAN_THRESHOLD`, `PULL_THRESHOLD`, `QUANTILES`, `R_MIN`), Google-style docstrings, type hints, `logging`, and input validation (rejecting booleans, non-finite inputs, `R < 1`, non-1D/empty/mismatched/duplicate/missing quantile curve keys).
- Tests pass; module docstring states the newsvendor justification in 3–5 lines: **PASS** — `aeroguard/decision.py` lines 8–11 contain the 4-line newsvendor justification (`E[R*(yhat-y)+ + (y-yhat)+]` -> `tau*(R) = 1 / (1 + R)` matching pinball loss). `tests/test_decision.py` passes `14 passed in 0.22s` with real behavioral assertions covering `τ*(1)=0.5`, `τ*(3)=0.25`, `τ*(9)=0.1`, `τ*(19/20/50)=0.05`, `R < 1` raising `ValueError`, scalar and N-D vectorised boundaries (`0`, `15 -> PULL NOW`, `15.01`, `40 -> PLAN SOON`, `40.01 -> SAFE TO FLY`), exact knot lookup (`R=1` median, `R=9` `q~_0.10`), hand-computed interpolation (`R=5`), bit-for-bit agreement with row-wise `np.interp`, non-increasing decision RUL and non-relaxing actions across an 87-point `R` grid on 250 monotone curves, integration with `apply_lower_quantile_shifts`, and `explain_tau` formatting.
- Scope, integrity, and decisions: **PASS** — Only T025 files added; no test data or model artifacts modified; no figures/metrics/reports generated or altered by this task; no new entries added to `docs/DECISIONS.md` (earlier T023 decision remains accepted).

## Findings
None.
