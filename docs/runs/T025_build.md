# T025 build report · round 1

## Files changed
- `aeroguard/decision.py` (created): Implements the SPEC §10 and §13 cost-aware decision rule (`decision_quantile`, `decision_rul`, `action_from_rul`, `true_action`, `explain_tau`), imports all thresholds/quantiles/actions/bounds from `aeroguard.config`, documents the newsvendor justification in a 4-line paragraph in the module docstring, and includes Google-style docstrings, type hints, logging, and full input validation.
- `tests/test_decision.py` (created): 14 behavioral tests covering `decision_quantile` values (`R=1 -> 0.50`, `R=3 -> 0.25`, `R=9 -> 0.10`, `R=19/20/50 -> 0.05` clamped, `R=5 -> 1/6`), boundary actions (`0 -> PULL NOW`, `15 -> PULL NOW`, `15.01 -> PLAN SOON`, `40 -> PLAN SOON`, `40.01 -> SAFE TO FLY`) for both scalar and vectorised `action_from_rul`/`true_action` inputs, exact knot and hand-computed `decision_rul` interpolation (including unsorted and string-keyed dicts), bit-for-bit agreement with row-wise `np.interp` and monotonicity in `R` across random monotone curves (with zero-clipped flats and boundary ties), monotonic action conservativeness as `R` increases, integration with `aeroguard.calibration.apply_lower_quantile_shifts`, `explain_tau` output formatting, and `ValueError`/`TypeError`/`KeyError` validation paths (including `R < 1`).
- `docs/runs/T025_build.md` (created): Round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `decision_quantile(R)` (validate `R >= 1`; clamp to `[0.05, 0.5]`), `decision_rul(lower_curve, R)` (vectorised `np.interp` per row with ascending `tau`), `action_from_rul(rul)` and `true_action(y_capped)` (vectorised, scalar-friendly), and `explain_tau(R) -> str` implemented per SPEC §10 and §13.
  - Status: met.
  - Evidence: All 5 functions are implemented in `aeroguard/decision.py` with SPEC §13 signatures and constants imported from `aeroguard.config`; `tests/test_decision.py` passes all 14 tests in `0.20 s` verifying exact quantile values, clamping, row-wise `np.interp` equivalence, scalar (`str`) and array (`np.ndarray`) boundary mappings, monotonicity in `R`, and error handling.
- Criterion 2: Tests pass; module docstring states the newsvendor justification in 3–5 lines.
  - Status: met.
  - Evidence: Module docstring in `aeroguard/decision.py` (lines 8–11) states the 4-line newsvendor justification (`E[R*(yhat-y)+ + (y-yhat)+]` -> `tau*(R) = 1 / (1 + R)` matching pinball loss); `tests/test_decision.py` passes `14 passed in 0.20s`, full `pytest -q` passes `106 passed in 26.97s`, and `ruff check .` passes `All checks passed!`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_decision.py -q` (Verify) → 0 → `14 passed in 0.20s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `106 passed in 26.97s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80)\b" -- aeroguard/decision.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard/config.py`)
- `git status --short` → 0 → `aeroguard/decision.py`, `tests/test_decision.py`, `docs/runs/T025_build.md` (no unrelated changes)

## Decisions/deviations (also in DECISIONS.md)
- None.

## Fixes to earlier work
- None.

## Notes for next agent
- `aeroguard.decision.decision_rul` accepts either float-keyed dicts from `aeroguard.calibration.apply_lower_quantile_shifts` (`{0.05, 0.10, 0.25, 0.50}`) or JSON-like string-keyed dicts (`{"0.05": ..., "0.10": ..., "0.25": ..., "0.50": ...}`), using ascending `QUANTILES[:MEDIAN_INDEX + 1]` order.
- `action_from_rul` and `true_action` return a Python `str` for 0-D scalar inputs (usable directly as dict keys in `ACTION_COLORS`) and a Unicode `np.ndarray` matching input shape for 1-D/N-D array-like inputs, ready for T026 (`aeroguard/evaluate_decisions.py`), T027 (`aeroguard/policy.py`, `aeroguard/run_policy.py`), T034 (`aeroguard/inference.py`), and T036 (`aeroguard/ui/sidebar.py`).
