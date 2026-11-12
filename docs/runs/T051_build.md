# T051 build report · round 2

## Files changed
- `report/report_template.md` (lines 221–452 only; lines 1–217 remain byte-identical to `HEAD`, separated by blank line 218 and `---` on line 219) — fixed all 8 round-1 verification findings in Sections 7–10 while preserving all Part 1 content, metric placeholders, LaTeX math, heading structure (`# 7.`–`## 10.4`), and `[1]`–`[13]` citations.
- `docs/runs/T051_build.md` (this round-2 build report).

### Summary of fixes for round-1 findings (`docs/runs/T051_verify.md`)
1. **Finding 1 (non-existent symbol names):** Replaced every invented symbol with the exact exported API:
   - `make_engine_splits` -> `split_engines` and `get_splits` (`aeroguard/data.py`)
   - `build_windows` -> `build_standard_dataset`, `build_regime_dataset`, and `build_regime_test_dataset` (`aeroguard/datasets.py`) invoking `make_windows` (`aeroguard/preprocessing.py`)
   - `extract_window_features` -> `window_features` (`aeroguard/features.py`)
   - `calibrate_interval` -> `fit_cqr_interval` / `apply_cqr_interval` (`aeroguard/calibration.py`)
   - `calibrate_lower_quantiles` -> `fit_lower_quantile_shifts` / `apply_lower_quantile_shifts` (`aeroguard/calibration.py`, noting `clip_zero=True` clips all four returned lower-decision curves including $\hat{q}_{0.50}$ at `0`)
   - `compute_decision_rul` / `classify_action` -> `decision_quantile`, `decision_rul`, and `action_from_rul` (`aeroguard/decision.py`)
   - `fit_regime_clusterer` -> `fit_regime_model` and `fit_regime_scalers` (`aeroguard/regime.py`)
2. **Finding 2 (`FEATURES_14` citation):** Replaced `[3]` with `[4], [5]` and cross-referenced Section 6.5 (`eda_summary.json`) for train-only sensor screening, keeping `[3]` for piecewise-linear RUL capping.
3. **Finding 3 (baseline clipping, grid search, quantile sorting):** Removed false `>= 0` / `max(0, ...)` clipping claims from `M1` (`fit_ridge`) and `M2` (`fit_lgbm_point`), clarified non-negativity clipping happens only downstream in CQR calibration, credited `grid_search_lgbm` (`aeroguard/models/lgbm.py`) for `M2` hyperparameter search, and credited `predict_lgbm_quantiles` (`np.sort(..., axis=1)`) for row-wise sorting of `M2q`.
4. **Finding 4 (`_Backbone` vs. `QuantileCNN.head`):** Clarified `_Backbone` (`40,992` params) terminates at `Linear(128->64) + ReLU + Dropout(0.2)` returning a 64-d embedding, and `QuantileCNN.head` (`455` params) applies `Linear(64->7)` before cumulative `softplus` offsets (`41,447` total trainable params; `PointCNN` `41,057`).
5. **Finding 5 (`cnn_occlusion` sign and `s11` physical label):** Corrected `cnn_occlusion` sign semantics so negative $\Delta_j = \hat{q}_{0.50}(X) - \hat{q}_{0.50}(X_{\setminus j}) < 0$ identifies sensors dragging predicted life downward, and clarified `s11` (`Ps30`) as static pressure at HPC outlet alongside `s4` (LPT outlet temperature) and `s15` (bypass ratio).
6. **Finding 6 (model artifact filenames):** Replaced fabricated artifact names (`best_cnn.pt`, `lgbm.joblib`, `lgbm_quantiles.joblib`, `mean.joblib`, `regime_model.joblib`) with exact files persisted in `models/fd001/` (`cnn.pt`, `cnn_mse.pt`, `lgbm_point.txt`, `lgbm_q10.txt`, `lgbm_q50.txt`, `lgbm_q90.txt`, `ridge.joblib`, `scaler.joblib`, `calibration.json`, `lgbm_calibration.json`, `metadata.json`, noting `MeanBaseline` is not serialized) and `models/fd002_regime/` (`cnn.pt`, `lgbm_point.txt`, `settings_scaler.joblib`, `kmeans.joblib`, `regime_scalers.joblib`, `calibration.json`, `metadata.json`).
7. **Finding 7 (Section 9 module list, validation, and caching):** Added `policy.py` to Core Library; accurately documented `AeroGuardPredictor` finite-value guards (`np.isfinite` in model/calibration/decision guards), `validate_upload` checks (5 MB memory cap, delimiter & 26-column `RAW_COLUMNS` schema check, numeric coercion with `NaN` rejection, positive strictly increasing cycles, 500-engine cap, `< 30`-cycle padding warnings — without false `Inf`/row-limit claims), and `@st.cache_resource` / `@st.cache_data` scopes (`load_demo_fleet`, per-engine/fleet predictions, local explanations, and `reports/metrics/*.json`, not sample CSVs).
8. **Finding 8 (Table 6 persistence and dev/QA rows):** Removed `"and LightGBM"` from the `joblib` row (`Persisting StandardScaler, K-Means clusterer, and Ridge artifacts`), noted native LightGBM `.txt` persistence (`booster.save_model(...)`) in the `lightgbm` row, and included `playwright==1.65.1` alongside `pytest==9.2.0`, `ruff==0.17.4`, `pytest-cov==7.1.0`, `pypandoc_binary==1.17`, and `python-pptx==1.0.2` in the `Dev / QA Tools` row.

## Acceptance criteria (each: met / not met + evidence)
- [x] **Met** — All algorithms explained with input -> output -> how it supports the decision; formulas match SPEC (`report/report_template.md` Sections 7–10 cover pipeline diagram `pipeline_diagram.png`, engine-disjoint splits via `split_engines`/`get_splits`, `FEATURES_14` screening, `RUL_CAP = 125`, `StandardScaler` vs. `FD002` K-Means regime normalization via `fit_regime_model`/`fit_regime_scalers`, `WINDOW = 30` windowing/features via `build_*_dataset`/`make_windows`/`window_features`, `M0`/`M1`/`M2`/`M2q`/`M3`/`M3m`, `QuantileCNN` (`41,447` params) with `cnn_architecture.png` and pinball/softplus math, two-sided & one-sided split CQR via `fit_cqr_interval`/`apply_cqr_interval` and `fit_lower_quantile_shifts`/`apply_lower_quantile_shifts`, newsvendor derivation $\tau^*(R) = 1/(1+R)$ + `decision_rul`/`action_from_rul`, `TreeSHAP` + permutation + `cnn_occlusion` sign semantics, package architecture + `decision_flow.png`, exact saved artifact names, exact pinned versions from `requirements.txt`/`requirements-dev.txt`/`packages.txt`, hyperparameters, determinism, and PowerShell execution commands).
- [x] **Met** — Part 1 preservation & template build readiness (`PART1_HEAD_MATCH: PASS (lines 1-217 identical to HEAD)`; all `59` Part-2 metric placeholders resolve cleanly across `reports/metrics/*.json`; all `201` template placeholders resolve or map to `team:*` keys; `0` unresolved metrics; balanced LaTeX `$`/`$$`; citations strictly `[1]`–`[13]`; all 9 figures verified present and Part-2 diagrams inspected via `read_file`; Pandoc `3.9` renders `.html` `77,628` bytes and `.docx` `3,765,334` bytes cleanly).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T051` → exit `0` → displayed T051 spec (`Steps` and single acceptance criterion; no task-specific `Verify:` block defined).
- `.\.venv\Scripts\python.exe "C:\Users\mohsi\.gemini\antigravity\brain\20890693-f5e8-4b87-b805-cfa743a08243\scratch\verify_t051.py"` → exit `0` → `Total lines in template: 452`; `PART1_HEAD_MATCH: PASS (lines 1-217 identical to HEAD)`; `Headings (47)`; `Forbidden tokens remaining: []`; `Total placeholders: 201, metric unresolved: []`; `Word counts (raw, part1=1..217, part2=218..452): part1=3223, part2=3168, total=6391`; `Citations found: sorted unique=[1..13], out_of_range=[]`; `Embedded images (9): ..., missing=[]`; `Math balance: True, issues=[]`; `CNN params: QuantileCNN=41447 (backbone=40992, head=455), PointCNN=41057`; `Pandoc version: 3.9` (`Pandoc HTML size=77628 bytes, DOCX size=3765334 bytes`).
- `Select-String -Path report\report_template.md -Pattern "^#"` → exit `0` → 47 section/subsection headings matching Part 1 (`1.`–`6.7`) and Part 2 (`7.`–`10.4`), confirming `## 6.5` matches the Section 6.5 cross-reference.
- `.\.venv\Scripts\python.exe -m pytest -q` → exit `0` → `232 passed in 56.35s`.
- `.\.venv\Scripts\python.exe -m ruff check .` → exit `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → exit `0` → `79 files already formatted`.
- `git status --short; git diff -- tests; Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit|chromium|chrome' }` → exit `0` → `M report/report_template.md`, `?? docs/runs/T051_build.md`, `?? docs/runs/T051_verify.md`; empty test diff; 0 background processes running.

## Decisions/deviations (also in DECISIONS.md)
None.

## Fixes to earlier work
None (`report/report_template.md` lines 1–217 from T050 remain byte-identical to `HEAD`).

## Notes for next agent
- Part 2 (`# 7. Methodology` through `## 10.4 Execution Commands (Windows PowerShell)`) occupies lines `221–452` of `report/report_template.md` (`3,168` words; combined Parts 1+2 = `6,391` words across `452` lines).
- T052 (`Report template, part 3 — experimental results, discussion, conclusion, references`) should append `# 11.` onward immediately after line `452` using the same `{{metric_file.key|fmt}}` convention, `[1]`–`[13]` references (`docs/SPEC.md` §17), and unnumbered Pandoc heading compatibility.
