# T049 build report · round 1

## Files changed
- `requirements-dev.txt` (modified): Pinned `playwright==1.65.1` (alongside existing dev tools) after installing Playwright + Chromium into `.venv` per the T049 fallback instructions.
- `scripts/capture_screenshots.py` (new): Headless Playwright automation script that starts `app.py` on `127.0.0.1:8501` (`stdout`/`stderr` redirected to `DEVNULL`), drives every required tab/selector/slider/CSV upload at a chrome-free `1600×1240` viewport, asserts expected live inference state, saves all 11 PNGs into `reports/screenshots/`, and terminates the background Streamlit process tree in `finally`.
- `reports/screenshots/01_inspector_safe.png` through `reports/screenshots/11_how_it_works.png` (new, 11 PNG files): All `1600×1240` px, browser chrome excluded, sizes `102159`–`464313` bytes.
- `docs/DECISIONS.md` (modified): Recorded the `12 Nov 2026 | T049` decision documenting why the T049 Playwright fallback was used and why `12_cloud_deployment.png` was skipped.

## Acceptance criteria (each: met / not met + evidence)
- [x] **Files 01–11 present (12 optional), each viewed and matching its name; Streamlit process stopped:** **met**
  - `Get-ChildItem reports\screenshots\*.png | Select-Object Name, Length` lists all 11 PNGs (`01_inspector_safe.png` to `11_how_it_works.png`, `102159` to `464313` bytes, none 0 bytes), all verified `1600×1240` px via Pillow (`ALL_1600_WIDE: True`). `12_cloud_deployment.png` is skipped per T049 (`only if the T048 URL exists`) because T048 used the local Streamlit fallback.
  - All 11 images were opened and visually inspected via `read_file`:
    - `01_inspector_safe.png` (`194849` B): Tab 1, `Holdout run-to-failure engines`, Engine `7`, Cycle `1`, `R = 5.00`, `SAFE TO FLY` (`Decision RUL: 124.5 cycles`, `Median RUL: 135.1 cycles`, `[121.1, 154.3] cycles`), RUL progression chart with `Selected Cycle 1`.
    - `02_inspector_plan.png` (`196634` B): Tab 1, `Holdout run-to-failure engines`, Engine `7`, Cycle `178`, `R = 5.00`, `PLAN SOON` (`Decision RUL: 39.2 cycles`, `Median RUL: 57.3 cycles`, `[33.7, 89.1] cycles`), vertical cursor at `Selected Cycle 178`.
    - `03_inspector_pull.png` (`195681` B): Tab 1, `Holdout run-to-failure engines`, Engine `7`, Cycle `259`, `R = 5.00`, `PULL NOW` (`Decision RUL: 0.0 cycles`, `Median RUL: 3.5 cycles`, `[0.0, 23.4] cycles`), vertical cursor at `Selected Cycle 259`.
    - `04_slider_R1.png` (`187668` B): Tab 1, `Official test fleet`, Engine `40`, Cycle `133`, `R = 1.00` (`tau* = 0.50`), `PLAN SOON` (`Decision RUL: 32.8 cycles`).
    - `05_slider_R20.png` (`197904` B): Tab 1, `Official test fleet`, Engine `40`, Cycle `133`, `R = 20.00` (`tau* = 0.05`), `PULL NOW` (`Decision RUL: 13.1 cycles`).
    - `06_fleet_overview.png` (`155905` B): Tab 2 `Fleet Overview`, `Official test fleet`, `R = 5.00`, `19 engines` (`19.0%`) `PULL NOW`, `12 engines` (`12.0%`) `PLAN SOON`, `69 engines` (`69.0%`) `SAFE TO FLY`, stacked Decision RUL histogram (`R=5, tau*=0.167`).
    - `07_model_performance.png` (`256460` B): Tab 3 `Model Performance`, Section 1 `Benchmark Model Comparison` table + `Quantile 1D-CNN Pred vs. True RUL` plot.
    - `08_policy_simulation.png` (`189403` B): Tab 3 Section 4 `Policy Simulation & Cost Optimization`, `C_fail = 150.0`, interactive trade-off & total cost Plotly charts + 5-row policy table.
    - `09_upload_success.png` (`198817` B): Tab 1 `Upload CSV` with `sample_degrading_engine.csv` (`21.7KB`), Engine `40`, Cycle `133`, `PLAN SOON` (`Decision RUL: 21.6 cycles`, `[19.7, 54.0] cycles`) + RUL chart.
    - `10_upload_error.png` (`102159` B): Tab 1 `Upload CSV` with `sample_malformed.csv` (`5.0KB`), readable red error banner `Missing required column(s): sensor_11.`.
    - `11_how_it_works.png` (`464313` B): Tab 4 `How it works`, Section 1 `Problem Statement & Target Persona` + Section 2 `End-to-End System Pipeline` diagram.
  - Process cleanup verified: `Get-Process -Name "*streamlit*","*chrome*"` and `Get-NetTCPConnection -LocalPort 8501` returned no active processes or listeners.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless true` + browser subagent (`flash`) test → completed (`task-49` killed cleanly after test) → Live browser subagent test on `http://localhost:8501` produced `1024×1013` viewport (sidebar collapsed, metric cards truncated) and took ~11.5 min for 1 state, triggering the T049 Playwright fallback.
- `.\.venv\Scripts\python.exe -m pip install playwright` → `0` → `Successfully installed greenlet-3.5.6 playwright-1.65.1`.
- `.\.venv\Scripts\python.exe -m playwright install chromium` → `0` → Installed Playwright Chromium (`chromium-1254`, `chromium_headless_shell-1254`).
- `.\.venv\Scripts\python.exe scripts/capture_screenshots.py` → `0` → Captured all 11 PNGs in `reports/screenshots/` (`102159`–`464313` bytes) and stopped the Streamlit server cleanly.
- `Get-ChildItem reports\screenshots\*.png | Select-Object Name, Length` (Verify) → `0` → 11 PNG files present (`01_inspector_safe.png` through `11_how_it_works.png`), none 0 bytes.
- `.\.venv\Scripts\python.exe -c "from pathlib import Path; from PIL import Image; ..."` → `0` → `COUNT: 11 ALL_1600_WIDE: True DIMS: (1600, 1240)`.
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate) → `0` → `All checks passed!`.
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `79 files already formatted`.
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate) → `0` → `232 passed in 54.08s`.
- `Get-Process -Name "*streamlit*","*chrome*" -ErrorAction SilentlyContinue; Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue; git status --short` → `0` → Zero lingering Streamlit/Chrome processes or port-8501 listeners; only `docs/DECISIONS.md`, `requirements-dev.txt`, `scripts/capture_screenshots.py`, and `reports/screenshots/01..11.png` changed (plus `docs/runs/T049_build.md`).

## Decisions/deviations (also in DECISIONS.md)
- **T049 (Playwright fallback & skip `12_cloud_deployment.png`):** Used T049's explicit Playwright fallback (`playwright==1.65.1` pinned in `requirements-dev.txt`, automated in `scripts/capture_screenshots.py`) because the Antigravity browser subagent captured at `1024×1013` instead of `≈ 1600 px` wide (collapsing the sidebar and truncating metric cards) and required ~11.5 min per single step. Skipped `12_cloud_deployment.png` because T048 recorded the local Streamlit fallback with no hosted cloud URL.

## Fixes to earlier work
- None.

## Notes for next agent
- **T050 / T051 (`build_report.py`, `build_slides.py`):** All 11 crisp `1600×1240` application screenshots live in `reports/screenshots/` (`01_inspector_safe.png` through `11_how_it_works.png`), matching `docs/APP_GUIDE.md` §6 exact values (`Holdout Engine 7` cycles `1`/`178`/`259`, `Test Engine 40` cycle `133` at `R=1`/`R=20`, `Official test fleet` `19`/`12`/`69` counts, `sample_degrading_engine.csv` & `sample_malformed.csv`).
- **T058 (`make_submission.py`):** `scripts/capture_screenshots.py` and `reports/screenshots/*.png` can be included cleanly; note `playwright==1.65.1` is pinned in `requirements-dev.txt` only (not `requirements.txt`), keeping Streamlit Cloud runtime dependencies untouched.
