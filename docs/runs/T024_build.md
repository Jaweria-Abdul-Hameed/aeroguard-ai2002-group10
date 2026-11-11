# T024 build report · round 1

## Files changed
- `aeroguard/calibrate.py` (created): CLI and calibration pipeline (`run_calibrate`, `plot_calibration_coverage`, `plot_quantile_reliability`, `parse_args`, `main`) that loads `models/fd001/cnn.pt` (`QuantileCNN`) and `models/fd001/lgbm_q{10,50,90}.txt`, fits two-sided CQR interval shifts and one-sided lower-quantile shifts strictly on the `calib` split (`n_calib = 3064` windows across 15 engines; never using `test` or `test_all`), saves `models/fd001/calibration.json` and `models/fd001/lgbm_calibration.json`, evaluates `raw` vs. `calibrated` intervals on `val`, `test_last`, and `test_all` alongside CNN lower-quantile `reliability` into `reports/metrics/calibration_fd001.json`, and saves two 150-dpi PNG figures.
- `tests/test_calibrate.py` (created): 2 behavioral tests (`test_run_calibrate_persists_artifacts_metrics_reliability_and_figures`, `test_calibrate_validation_errors_and_cli`) verifying SPEC §9 artifact schemas (`s_interval`, `s_lower` string keys `"0.05"`, `"0.10"`, `"0.25"`, `n_calib`, `coverage_val_raw`, `coverage_val_cal`), exact agreement with `aeroguard.calibration` helpers, invariance under `test`/`test_all` target perturbation (proving zero test-set leakage), all 12 `records` and 8 `reliability` rows, 150-dpi PNG creation, checkpoint/input validation errors, and CLI parsing/printing.
- `models/fd001/calibration.json` (created): 350 bytes; SPEC §9 CNN CQR parameters (`s_interval=1.85968017578125`, `s_lower={"0.05": 2.0149688720703125, "0.10": 3.183074951171875, "0.25": 2.7490997314453125}`, `n_calib=3064`, `coverage_val_raw=0.8203`, `coverage_val_cal=0.8551`).
- `models/fd001/lgbm_calibration.json` (created): 233 bytes; LightGBM quantile two-sided CQR parameters (`s_interval=2.2063198134701167`, `n_calib=3064`, `coverage_val_raw=0.6472`, `coverage_val_cal=0.8446`).
- `reports/metrics/calibration_fd001.json` (created): 6,841 bytes; 12 evaluation records (`model` in `{cnn_quantile, lgbm_quantile}` × `split` in `{val, test_last, test_all}` × `variant` in `{raw, calibrated}`) plus 8 CNN `reliability` entries (`test_last` and `test_all` × `tau` in `{0.05, 0.10, 0.25, 0.50}`).
- `reports/figures/calibration_coverage_fd001.png` (created): 64,977 bytes; 150-dpi side-by-side grouped bar chart (`raw` vs. `calibrated`, both models, `test_last` and `test_all`, dashed reference line at `0.80`), visually verified via `read_file`.
- `reports/figures/quantile_reliability_fd001.png` (created): 92,788 bytes; 150-dpi reliability diagram (`empirical P(y < q)` vs. nominal `tau` with `P = tau` diagonal reference for `test_last` and `test_all`), visually verified via `read_file`.
- `docs/runs/T024_build.md` (created): round 1 build report.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: Both calibration files exist (`models/fd001/calibration.json` with SPEC §9 fields and `models/fd001/lgbm_calibration.json` from two-sided CQR on `calib` predictions).
  - Status: met.
  - Evidence: Verified via `Get-Content models\fd001\calibration.json` and `Get-Item`: `models/fd001/calibration.json` (350 B) stores `s_interval=1.85968017578125`, `s_lower` keys `["0.05", "0.10", "0.25"]`, `n_calib=3064`, `coverage_val_raw=0.8203`, `coverage_val_cal=0.8551`; `models/fd001/lgbm_calibration.json` (233 B) stores `s_interval=2.2063198134701167`, `n_calib=3064`, `coverage_val_raw=0.6472`, `coverage_val_cal=0.8446`.
- Criterion 2: Metrics JSON (`reports/metrics/calibration_fd001.json`) and 2 figures (`calibration_coverage_fd001.png`, `quantile_reliability_fd001.png`) exist with raw vs. calibrated coverage/width on `val`, `test_last`, `test_all` and CNN lower-quantile reliability (`tau` in `{0.05, 0.10, 0.25, 0.50}` on `test_last` and `test_all`).
  - Status: met.
  - Evidence: `reports/metrics/calibration_fd001.json` (6,841 B) contains all 12 `records` and 8 `reliability` entries; both 150-dpi PNGs were generated and opened directly with `read_file` to confirm clear titles, axis labels with units, legends, `0.80` / `P = tau` reference lines, and non-overlapping bar annotations.
- Criterion 3: Test coverage (calibrated) reported honestly (target `0.80`; discuss engine-level correlation if away from target).
  - Status: met.
  - Evidence (honest numbers from `reports/metrics/calibration_fd001.json`):
    - `cnn_quantile`: `val` coverage `0.8203 → 0.8551` (width `43.6131 → 46.8308`), `test_last` coverage `0.8200 → 0.8600` (width `45.9967 → 49.2103`), `test_all` coverage `0.8370 → 0.8697` (width `44.1291 → 47.8307`).
    - `lgbm_quantile`: `val` coverage `0.6472 → 0.8446` (width `26.6465 → 31.0322`), `test_last` coverage `0.7300 → 0.8600` (width `30.2976 → 34.7102`), `test_all` coverage `0.6201 → 0.8368` (width `25.6245 → 30.0371`).
    - CNN `reliability` `P(y < q~_tau)` (raw → calibrated): on `test_last` (`n=100`), `tau=0.05`: `0.0300 → 0.0200`, `tau=0.10`: `0.1200 → 0.0900`, `tau=0.25`: `0.3200 → 0.2900`, `tau=0.50`: `0.4400 → 0.4400`; on `test_all` (`n=13096`), `tau=0.05`: `0.0464 → 0.0399`, `tau=0.10`: `0.0776 → 0.0630`, `tau=0.25`: `0.1823 → 0.1524`, `tau=0.50`: `0.2390 → 0.2390`.
    - **Engine-level correlation note:** Calibrated coverage sits ~4–7 percentage points above `0.80` (`0.8600` on `test_last` for both models, `0.8697` / `0.8368` on `test_all`) because the `3064` calibration windows come from only **15 calibration engines**. Windows within the same engine trajectory are strongly correlated rather than i.i.d. exchangeable, so effective sample size is governed by engine count (`15`), creating engine-level coverage variance across splits (e.g., raw CNN `calib` coverage was `0.7595` vs. `0.8203` on `val` and `0.8200` on `test_last`). Fitting `s_interval = 1.8597` (CNN) and `2.2063` (LightGBM) on `calib` raises `calib` to `0.8006` while pushing `test_last` to `0.8600` (still conservative and correcting LightGBM's severe `0.62–0.73` raw under-coverage). On `test_all`, empirical lower-tail probabilities fall below nominal `tau` (especially `0.2390` at `tau=0.50`) because official test trajectories are truncated early, leaving many windows capped at `RUL_CAP = 125`.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m aeroguard.calibrate --help` → 0 → displayed CLI usage and `--subset` options
- `.\.venv\Scripts\python.exe -m aeroguard.calibrate` (Verify) → 0 → `Completed CQR calibration on FD001 in 0.88 s (CNN test_last cal cov=0.8600, LGBM test_last cal cov=0.8600)`
- `Get-Content models\fd001\calibration.json` (Verify) → 0 → printed SPEC §9 CNN calibration JSON (`s_interval=1.85968017578125`, `s_lower` for `"0.05"`, `"0.10"`, `"0.25"`, `n_calib=3064`, `coverage_val_raw=0.8203`, `coverage_val_cal=0.8551`)
- `git grep -n -E "\b(125|30|0\.05|0\.95|15|40|42|0\.10|0\.90|0\.50|0\.80)\b" -- aeroguard/calibrate.py` → 1 → 0 matches (all SPEC constants imported from `aeroguard.config`)
- `.\.venv\Scripts\python.exe -m pytest tests\test_calibrate.py -q` → 0 → `2 passed in 4.24s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 0 → `92 passed in 25.76s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`

## Decisions/deviations (also in DECISIONS.md)
- None (used `QUANTILES[: MEDIAN_INDEX + 1]` for the lower reliability curve `(0.05, 0.10, 0.25, 0.50)`, stored unrounded Python `float` values for `s_interval` and `s_lower` in `models/fd001/*calibration.json` so reloaded inference matches calibration exactly while rounding all metric values to 4 dp per SPEC §12, and included `empirical_raw` alongside `empirical` in `reliability` for before/after plotting).

## Fixes to earlier work
- None.

## Notes for next agent
- `models/fd001/calibration.json` stores `s_lower` with two-decimal string keys (`"0.05"`, `"0.10"`, `"0.25"`), which `aeroguard.calibration.apply_lower_quantile_shifts` accepts directly when computing calibrated lower decision curves for T026 (`aeroguard/evaluate_decisions.py`), T027 (`run_policy.py`), and T034 (`aeroguard/inference.py`).
- `reports/metrics/calibration_fd001.json` stores `records` with `model` in `{"cnn_quantile", "lgbm_quantile"}`, `split` in `{"val", "test_last", "test_all"}`, and `variant` in `{"raw", "calibrated"}` (e.g., for T028 `summarize.py` to pull `coverage_calibrated` and `mean_width_calibrated`), plus the CNN `reliability` list.
- `aeroguard/calibrate.py` runs end-to-end on CPU in ~`0.9 s` and is ready to be registered in `scripts/run_all.py` (T044).
