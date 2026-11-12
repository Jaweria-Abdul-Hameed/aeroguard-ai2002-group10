# T057 build report · round 1

## Files changed
- `docs/COMPLIANCE_CHECK.md`: Created complete 39-item line-by-line compliance matrix auditing `AI_Project_Statement.md` and `docs/SPEC.md` §16, with 0 open items and 0 non-compliant items.
- `README.md`: Finalized with real execution commands (app, test, pipeline, report, slide export), complete results tables copied from `reports/tables/`, 11 application screenshot references, complete team roster and roles, and local Streamlit app deployment URL.
- `report/AeroGuard_Report.docx`: Rebuilt from `report/report_template.md` with live metric placeholders and TOC (8,493,267 bytes, 10,655 words, 0 unresolved placeholders).
- `report/AeroGuard_Report.pdf`: Re-exported via Word COM automation (6,162,328 bytes, 62 pages, valid `%PDF-1.7`).
- `slides/AeroGuard_Slides.pptx`: Rebuilt via `slides/build_slides.py` with dynamic metrics from `summary.json` (22 widescreen slides, 100% speaker notes, 0 text overflows).
- `slides/AeroGuard_Slides.pdf`: Re-exported via PowerPoint COM automation (3,615,722 bytes, 22 slides, valid `%PDF-1.7`).

## Acceptance criteria (each: met / not met + evidence)
- **COMPLIANCE_CHECK has no open items:** Met. `docs/COMPLIANCE_CHECK.md` covers all 39 mandatory requirements across `AI_Project_Statement.md` (group rules, core AI requirements, scope, deliverables, CLO mappings) and `docs/SPEC.md` §16. Every requirement is verified against concrete evidence files with 0 open items, 0 gaps, and 0 non-compliant entries.
- **README final:** Met. `README.md` contains real operational PowerShell commands (setup, app run, test suite, end-to-end pipeline reproduction, and document export), complete benchmark results tables copied directly from `reports/tables/`, application screenshot guide linking all 11 screenshots from `reports/screenshots/`, deliverable links, and full team metadata.
- **All gates pass:** Met. `pytest -q` (266 passed in 54.87s), `pytest -q tests/test_app.py` (15 passed in 19.09s), `ruff check .` (All checks passed!), and `ruff format --check .` (86 files already formatted).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T057` → `0` → Displayed task T057 specifications and acceptance criteria.
- `.\.venv\Scripts\python.exe report/build_report.py` (Step 1) → `0` → DOCX created successfully: 8,493,267 bytes, 10,655 words, 39 figures verified, 0 unresolved placeholders.
- `.\.venv\Scripts\python.exe slides/build_slides.py` (Step 1) → `0` → Saved presentation with 22 slides, 100% notes, 0 overflows.
- `.\.venv\Scripts\python.exe scripts/export_pdfs.py` (Step 1) → `0` → Converted Report (62 pages, 6,162,328 bytes) and Slides (22 slides, 3,615,722 bytes) via Office COM automation.
- Cross-check spot-checks (Step 2) → `0` → Verified 15 metrics across `summary.json` ↔ `report` ↔ `slides` ↔ `app Performance tab` ↔ `README.md`:
  1. Mean Baseline test_last RMSE: `41.9148` in json, `41.91` in report/slides/app/README.
  2. Mean Baseline test_last MAE: `34.83` in json, `34.83` in report/slides/app/README.
  3. Ridge test_last RMSE: `16.1956` in json, `16.20` in report/slides/app/README.
  4. Ridge test_last NASA Score (Sum): `448.0277` in json, `448.03` in report/app/README, `448.0` in slides.
  5. LightGBM (Point) test_last RMSE: `13.3045` in json, `13.30` in report/slides/app/README.
  6. LightGBM (Point) test_last MAE: `9.963` in json, `9.96` in report/slides/app/README.
  7. LightGBM (Point) test_last NASA Score (Sum): `277.794` in json, `277.79` in report/app/README, `277.8` in slides.
  8. LightGBM (Point) test_last Late Rate: `0.62` in json, `62.0%` in report/slides/app/README.
  9. Quantile 1D-CNN (q50) test_last RMSE: `17.3194` in json, `17.32` in report/slides/app/README.
  10. Quantile 1D-CNN (q50) test_last MAE: `14.0618` in json, `14.06` in report/slides/app/README.
  11. Quantile 1D-CNN (q50) test_last NASA Score (Sum): `493.0772` in json, `493.08` in report/app/README, `493.1` in slides.
  12. Quantile 1D-CNN (q50) test_last Late Rate: `0.44` in json, `44.0%` in report/slides/app/README.
  13. CQR 80% Calibrated Coverage on test_last: `0.86` in cqr json, `86.0%` in report/slides/app/README.
  14. CQR 80% Calibrated Mean Width on test_last: `49.2103` in cqr json, `49.21` in report/slides/app/README.
  15. Holdout Policy Simulation Failures: `0` in policy json, `0 (0.0%)` in report/slides/app/README.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_app.py` (Step 5) → `0` → `15 passed in 19.09s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `266 passed in 54.87s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` (Global gate) → `0` → `86 files already formatted`.
- Process hygiene check → `0` → No lingering background processes (Streamlit, Word, PowerPoint, pytest).

## Decisions/deviations (also in DECISIONS.md)
None. All implementations and audits adhere strictly to `AI_Project_Statement.md`, `docs/SPEC.md`, `tasklist.md`, and `AGENTS.md`.

## Fixes to earlier work
None required.

## Notes for next agent
- Task T057 completes the entire consistency audit and compliance verification.
- `docs/COMPLIANCE_CHECK.md` is complete with 0 open items.
- `README.md` is final with real commands and complete benchmark tables.
- Report and slides DOCX, PPTX, and PDF deliverables are fully compiled and up-to-date.
- Next task T058 can package the submission archive (`scripts/make_submission.py`) directly.
