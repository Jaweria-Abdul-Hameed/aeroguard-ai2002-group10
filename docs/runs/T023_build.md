# T023 build report · round 1

## Files changed
- `aeroguard/calibration.py` (created): implemented `fit_cqr_interval`, `apply_cqr_interval`, `fit_lower_quantile_shifts`, and `apply_lower_quantile_shifts` per `docs/SPEC.md` §9 and §13 using `np.quantile(..., method="higher")` with finite-sample conformal levels `min(1.0, ceil((n + 1) * (1 - tail)) / n)` and inline comments referencing `SPEC §9` and Romano et al. (2019). Imports `CQR_ALPHA`, `MEDIAN_INDEX`, and `QUANTILES` exclusively from `aeroguard.config`, supports float and JSON string keys in `shifts`, enforces downward monotonicity (`q~_0.05 <= q~_0.10 <= q~_0.25 <= q~_0.50`) and `lo <= q_med <= hi`, and defaults to `clip_zero=True` for non-negative RUL targets.
- `tests/test_calibration.py` (created): added 6 behavioral tests covering `y ~ N(0, 1)` (`n = 5000` calib, `20000` eval) on narrow `[-0.5, 0.5]` and wide `[-3.0, 3.0]` intervals (`clip_zero=False`), default `clip_zero=True` RUL-scale `N(0, 1)` + near-zero clipping and median-envelope clamping, one-sided lower-quantile shift coverage (`P(y < q~_tau) ≈ tau ± 0.02`), monotonicity across `(0.05, 0.10, 0.25, 0.50)` and JSON string-key compatibility, hand-computed `method="higher"` order-statistic verification (`n = 9`), and input validation errors.
- `docs/DECISIONS.md` (modified): recorded T023 decision adding optional `clip_zero: bool = True` to `apply_cqr_interval` and `apply_lower_quantile_shifts` to reconcile `SPEC §9` zero-clipping (for non-negative RUL) with `T023` step 2's zero-mean `y ~ N(0, 1)` `[-0.5, 0.5]` / `[-3, 3]` tests.
- `docs/runs/T023_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `fit_cqr_interval`, `apply_cqr_interval`, `fit_lower_quantile_shifts`, and `apply_lower_quantile_shifts` implemented per SPEC §9 & §13 using `np.quantile(..., method="higher")` with finite-sample level; `apply_lower_quantile_shifts` returns keys `0.05, 0.10, 0.25, 0.50` (`0.50` = raw median when `>= 0`), monotone and clipped at `0`.
  - Status: met.
  - Evidence: `inspect.signature` confirms all 4 SPEC §13 functions and defaults (`alpha=CQR_ALPHA`, `quantiles=QUANTILES`) plus optional `clip_zero: bool = True` on the two `apply_*` functions; `fit_cqr_interval` and `fit_lower_quantile_shifts` compute `min(1.0, math.ceil((n + 1) * (1.0 - tail_prob)) / n)` with `np.quantile(..., method="higher")` (verified directly on a hand-computed `n=9` case distinguishing `method="higher"` from `method="linear"`); `apply_lower_quantile_shifts` returns ordered keys `[0.05, 0.1, 0.25, 0.5]` monotone and clipped at `0.0` by default.
- Criterion 2: Tests in `tests/test_calibration.py` pass (`y ~ N(0, 1)` with `n = 5000` calib / `20000` eval: narrow `[-0.5, 0.5]` → `0.80 ± 0.02`; wide `[-3, 3]` → `s < 0` and coverage `≈ 0.80`; lower shifts → `P(y < q~_tau) ≈ tau ± 0.02`; outputs monotone; `lo <= median <= hi` always); formulas commented with references to SPEC §9 and Romano et al. (2019).
  - Status: met.
  - Evidence: `.\.venv\Scripts\python.exe -m pytest tests\test_calibration.py -q` passed (`6 passed in 0.18s`). Measured synthetic stats (`clip_zero=False` on zero-mean `N(0, 1)`): narrow `[-0.5, 0.5]` gave `s = 0.7831` and eval coverage `0.7961`; wide `[-3.0, 3.0]` gave `s = -1.7169` (`< 0`) and eval coverage `0.7961`; lower shifts `{0.05: 1.3739, 0.10: 1.1060, 0.25: 0.5773}` gave empirical rates `{0.05: 0.0457, 0.10: 0.0945, 0.25: 0.2530}`. Default `clip_zero=True` also verified on `20.0 + N(0, 1)` and negative/crossing stress cases. Formulas in `aeroguard/calibration.py` are commented with explicit citations to `SPEC §9` and `Romano et al. (2019)`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -c "import numpy as np; print(np.__version__); help(np.quantile)"` → 0 → `numpy==2.5.4` `np.quantile(..., method="higher")` inspected
- `.\.venv\Scripts\python.exe -m pytest tests\test_calibration.py -q` (Verify) → 0 → `6 passed in 0.18s`
- `.\.venv\Scripts\python.exe -c "import inspect, ..."` (signature & synthetic `N(0, 1)` check) → 0 → `narrow: s=0.7831 cov=0.7961 | wide: s=-1.7169 cov=0.7961; shifts: {0.05: 1.3739, 0.1: 1.106, 0.25: 0.5773} emp: {0.05: 0.0457, 0.1: 0.0945, 0.25: 0.253}`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `90 passed in 26.02s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42)\b" -- aeroguard/calibration.py` → 1 → `0 matches` (all SPEC constants imported from `aeroguard.config`)
- `git status --short` → 0 → `M docs/DECISIONS.md`, `?? aeroguard/calibration.py`, `?? tests/test_calibration.py` (prior to writing this report; `git diff -- tests` empty)

## Decisions/deviations (also in DECISIONS.md)
- **T023 (`clip_zero: bool = True` optional flag on `apply_cqr_interval` and `apply_lower_quantile_shifts`):** Recorded in `docs/DECISIONS.md` (`11 Nov 2026 | T023`). SPEC §9 clips calibrated lower bounds and quantiles at `0.0` (since RUL ≥ 0), which would force `lo >= 0` and cap `N(0, 1)` coverage at `~0.40` (and `P(y < q~_tau)` at `0.50`) on the zero-mean `y ~ N(0, 1)` test cases in T023 step 2 (`[-0.5, 0.5]` and `[-3, 3]`). Adding `clip_zero: bool = True` keeps all default SPEC §13 call sites identical to SPEC §9 (including clipping `0.50` in `apply_lower_quantile_shifts` and `hi` in `apply_cqr_interval` at `0.0` so monotonicity and `0 <= lo <= hi` still hold if raw `q50 < 0`), while allowing `clip_zero=False` for unconstrained real-valued normal tests.

## Fixes to earlier work
- None.

## Notes for next agent
- T024 (`aeroguard/calibrate.py`) can call `fit_cqr_interval`, `apply_cqr_interval`, `fit_lower_quantile_shifts`, and `apply_lower_quantile_shifts` with the exact SPEC §13 positional/keyword arguments (`clip_zero=True` by default for non-negative RUL).
- `apply_lower_quantile_shifts` also accepts JSON string keys (e.g., `{"0.05": ..., "0.10": ..., "0.25": ...}`) when `s_lower` is loaded back from `models/<tag>/calibration.json`.
