# T055 build report · round 1

## Files changed
- `docs/VIVA_PREP.md`: Comprehensive viva preparation guide containing 44 questions with concise model answers organized across all 22 required topics (problem framing, C-MAPSS telemetry, leakage prevention, 125-cycle capping, sliding windowing, 1D-CNN architecture, multi-quantile pinball loss, monotonic Softplus head, CQR calibration, Bayes-optimal $\tau^*$ derivation, thresholds 15/40, asymmetric NASA scoring, baseline ladder, LightGBM vs 1D-CNN, cross-condition transfer, K-Means clustering, Tree SHAP vs permutation importance, app design, testing suite, limitations, ethics/safety, and real-world airline data adaptation). Includes exact empirical numbers matching `reports/metrics/summary.json` and a systematic module-by-module 3-line code walkthrough across all 29 `aeroguard` modules.
- `docs/DEMO_SCRIPT.md`: Timed 7 min 15 sec live demonstration script (within 6–8 min target) structuring the presentation across 4 acts with assigned speaker roles (Abdul Rafay Jamil, Mohsin Khan, Jaweria Abdul Hameed), step-by-step UI actions, spoken narration scripts, expected screen states, pre-demo setup checklist (venv, pre-launch, browser zoom, offline isolation, sample files), failure fallbacks (cloud down → local; port conflict → port 8502; crash → slides/screenshots), and an emergency presenter cheatsheet.
- `tests/test_viva_and_demo.py`: Automated pytest test suite containing 7 comprehensive validation tests asserting question count ($\ge 40$), 22 topic coverage, code walkthrough module enumeration, summary metric alignment, demo script timing, speaker role mapping, demo engine consistency with `docs/APP_GUIDE.md` Section 6, pre-demo checklist, and failure fallbacks.

## Acceptance criteria (each: met / not met + evidence)
- [x] **Both documents complete and consistent with APP_GUIDE demo engine list:** **met**
  - `docs/VIVA_PREP.md` exists and contains 44 distinct numbered questions with model answers (Q01 to Q44), covering all 22 required topics without omission.
  - Real project numbers from `reports/metrics/summary.json` are embedded accurately (e.g., 1D-CNN test RMSE 17.32, LightGBM 13.30, Ridge 16.20, Mean 41.91, CQR coverage 86.0%, interval width 49.2 cycles, calibration parameter $s = 1.6$ cycles, 0.0% critical-miss rate, zero-shot transfer RMSE 47.41 vs. regime-aware 16.96, silhouette score 0.9971, Spearman $\rho = 0.0901$).
  - Section II ("Walk through the code") provides a concise 3-line walkthrough (What it does, Key function/symbol, Viva talking point) for all 29 Python modules across `aeroguard/` and `aeroguard/ui/`.
  - `docs/DEMO_SCRIPT.md` exists and provides a timed 7 min 15 sec presentation script (Acts 1–4) assigning specific speaking roles to Abdul Rafay Jamil (24i-3177), Mohsin Khan (24i-3135), and Jaweria Abdul Hameed (24i-3025).
  - Demo engine selections and metrics are strictly aligned with `docs/APP_GUIDE.md` Section 6:
    - Holdout Engine 7 @ Cycle 1: Median 135.1 cyc, interval [121.1, 154.3] cyc, Decision RUL 124.5 cyc $\implies$ `SAFE TO FLY`.
    - Holdout Engine 7 @ Cycle 178: Median 57.3 cyc, interval [33.7, 89.1] cyc, Decision RUL 39.2 cyc $\implies$ `PLAN SOON`.
    - Holdout Engine 7 @ Cycle 259: Median 3.5 cyc, interval [0.0, 23.4] cyc, Decision RUL 0.0 cyc $\implies$ `PULL NOW` (with ground truth overlay).
    - Sensitivity demo on Engine 7 @ Cycle 178: $R=1.0$ ($57.3\text{ cyc}$, `SAFE TO FLY`) vs. $R=5.0$ ($39.2\text{ cyc}$, `PLAN SOON`).
    - Sensitivity demo on Test Fleet Engine 40 @ Cycle 133: $R=5.0$ ($21.6\text{ cyc}$, `PLAN SOON`) vs. $R=20.0$ ($13.1\text{ cyc}$, `PULL NOW` crossing threshold 15).
    - Sensitivity demo on Test Fleet Engine 3 @ Cycle 126: $R=5.0$ ($43.1\text{ cyc}$, `SAFE TO FLY`) vs. $R=20.0$ ($27.7\text{ cyc}$, `PLAN SOON` crossing threshold 40).
    - Fleet overview counts ($N=100$): $R=1.0$ (10 / 14 / 76), $R=5.0$ (19 / 12 / 69), $R=20.0$ (24 / 15 / 61).
  - Pre-demo setup checklist (8 items) and 4-tier failure fallbacks (local execution, port restart, cache reload, slide deck fallback) fully detailed.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T055` → `0` → Displayed task T055 steps, dependencies, and acceptance criteria.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_viva_and_demo.py` → `0` → `7 passed in 0.02s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `260 passed in 65.71s (0:01:05)`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `84 files already formatted`.
- `Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit|chromium|chrome|pytest' }` → `0` → Zero lingering streamlit or test processes.

## Decisions/deviations (also in DECISIONS.md)
None. Built strictly to `docs/SPEC.md`, `tasklist.md`, and `docs/APP_GUIDE.md`.

## Fixes to earlier work
None.

## Notes for next agent
- Both viva and demo documents are ready for rehearsals and examiner review.
- Next task T056 conducts the comprehensive examiner-style review of the report and slides, checks `docs/HUMAN_REVIEW.md`, fills `docs/TEAM.md` contribution statements, and exports PDFs via Word/PowerPoint COM automation (`scripts/export_pdfs.py`).
