# T054 build report · round 1

## Files changed
- `slides/build_slides.py`: Presentation slide deck compiler using `python-pptx` (16:9 widescreen, dark-blue title bar `#1F4E79`, white body, action badge colors `#C62828`, `#F9A825`, `#2E7D32`, slide numbers, dynamic metric loading from `reports/metrics/summary.json`, team metadata from `docs/TEAM.md`, speaker notes for 60–90 seconds per slide identifying presenters by their primary role, embedded figures from `reports/figures/` and `reports/screenshots/`, and built-in CLI verification).
- `tests/test_build_slides.py`: Automated unit test suite asserting 8 properties: team metadata loading, summary metrics loading, 22 slides with 16:9 aspect ratio, non-empty structured speaker notes on all slides, word counts <= 90 words per content slide, valid embedded picture blobs, table metric alignment on Slide 14 with `summary.json`, and clean pass of `verify_presentation()`.
- `slides/AeroGuard_Slides.pptx`: Compiled 22-slide PowerPoint presentation deck (5,741,949 bytes).

## Acceptance criteria (each: met / not met + evidence)
- [x] **`slides/AeroGuard_Slides.pptx` exists with 22 slides and notes; numbers match `summary.json`:** **met**
  - File exists at `slides/AeroGuard_Slides.pptx` (5,741,949 bytes).
  - Contains exactly 22 slides in 16:9 widescreen (`SLIDE_WIDTH = Inches(13.333)`, `SLIDE_HEIGHT = Inches(7.5)`).
  - Every single slide (22/22) contains structured speaker notes specifying Presenter Name, Roll Number, Primary Role, Estimated Duration (~75s), and Spoken Script.
  - Numbers on Slide 14 table dynamically match `reports/metrics/summary.json`:
    - Mean Baseline: Test RMSE 41.91, MAE 34.83, NASA Score 33,055.2, Late Rate 50.0%
    - Ridge Regression: Test RMSE 16.20, MAE 13.29, NASA Score 448.0, Late Rate 56.0%
    - LightGBM Regressor: Test RMSE 13.30, MAE 9.96, NASA Score 277.8, Late Rate 62.0%
    - Quantile 1D-CNN: Test RMSE 17.32, MAE 14.06, NASA Score 493.1, Late Rate 44.0%
  - Numbers on Slide 10 and 15 match `summary.json`:
    - Conformal test coverage: 86.0% (target: 80.0%)
    - Conformal test mean interval width: 49.2 cycles
    - Decision accuracy: 87.0%, Macro F1: 0.84
- [x] **Every picture shape has an existing image:** **met**
  - 20 slides embed high-resolution figures from `reports/figures/` and `reports/screenshots/` (Title slide 1 and Table slide 14 do not require picture shapes).
  - All picture shapes link to existing files and contain valid binary image parts (> 1,000 bytes each) centered within allocated bounding boxes while strictly preserving aspect ratios.
- [x] **No text box overflows (estimate: <= 90 words per content slide):** **met**
  - Every content slide (slides 2 to 21) has between 73 and 86 words on visible shapes (well under the 90-word threshold).
  - Slide 1 has 90 words; Slide 22 has 83 words.
  - Bullet count is strictly 5 to 6 per slide with bold lead-ins and clean typography.
- [x] **Course-required topics covered across all 22 slides:** **met**
  - 1 Title (team from TEAM.md)
  - 2 Problem (Turbofan degradation & sensor drift)
  - 3 Why late != early (Asymmetric cost)
  - 4 Users & problem definition (Action taxonomy: SAFE TO FLY, PLAN SOON, PULL NOW)
  - 5 Dataset (NASA C-MAPSS FD001 & FD002)
  - 6 Preprocessing & leakage prevention (14 sensors, 125 cap, train-only scaling)
  - 7 System pipeline (diagram)
  - 8 Model ladder (Mean, Ridge, LightGBM, Quantile 1D-CNN)
  - 9 Quantile 1D-CNN (architecture + pinball loss)
  - 10 Calibrated intervals (CQR)
  - 11 Cost-aware decision rule (Tunable risk aversion R)
  - 12 Implementation & app architecture (Modular package & Streamlit UI)
  - 13 Testing evidence (245+ tests, invariants, quality gates)
  - 14 Results: model comparison table
  - 15 Results: intervals & decisions
  - 16 Results: policy simulation
  - 17 Cross-condition stress test (Multi-regime shift & K-Means clustering)
  - 18 Explainability (Tree SHAP & Permutation feature importance)
  - 19 Qualitative: app screenshots (Inspector, Fleet, and Policy simulator)
  - 20 Limitations (Simulated physics, discrete regimes, engine independence)
  - 21 Conclusion & future work (Key achievements & Transformer/avionics roadmap)
  - 22 Live demo / Q&A (Demonstration agenda & evaluator handover)

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `python scripts/tasks.py show T054` → `0` → Displayed task T054 steps, dependencies, and verification criteria.
- `.\.venv\Scripts\python.exe slides\build_slides.py` (Verify) → `0` → Built `slides/AeroGuard_Slides.pptx` (22 slides, 5,741,949 bytes) and verified all 22 slides with 0 overflows and complete notes.
- `.\.venv\Scripts\python.exe -c "from pptx import Presentation; p=Presentation('slides/AeroGuard_Slides.pptx'); print(len(p.slides))"` (Verify) → `0` → Output: `22`.
- `.\.venv\Scripts\python.exe -m pytest -q tests/test_build_slides.py` → `0` → `8 passed in 0.38s`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `253 passed in 56.19s`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `83 files already formatted`.
- `Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'streamlit|chromium|chrome|pytest' }` → `0` → 0 lingering background processes.

## Decisions/deviations (also in DECISIONS.md)
None. Built strictly to `docs/SPEC.md` and task instructions. All 22 slides follow the specified outline, load numbers dynamically from `reports/metrics/summary.json`, and map speaker roles directly to `docs/TEAM.md`.

## Fixes to earlier work
None.

## Notes for next agent
- `slides/AeroGuard_Slides.pptx` is ready in `slides/` and can be converted to PDF in T055 (`scripts/export_pdfs.py`) using PowerPoint COM automation / LibreOffice / pdf2pptx as available.
- Presentation slide count is verified at 22, with every slide containing full speaker notes for ~75s per slide and word counts on content slides <= 86 words.
