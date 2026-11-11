# T036 build report · round 1

## Files changed
- `.streamlit/config.toml`: Configured AeroGuard primary color `#1F4E79`, base light theme, and server headless mode (`headless = true`).
- `aeroguard/ui/__init__.py`: Exported UI submodules `about`, `components`, `fleet`, `inspector`, `performance`, and `sidebar`.
- `aeroguard/ui/components.py`: Reusable visual presentation components `action_badge(action, decision_rul)` (large styled HTML badge with accessible text contrast and optional decision RUL) and `fmt_interval(lo, hi, precision=1, unit="cycles")`.
- `aeroguard/ui/sidebar.py`: Global controls in `render_sidebar()`: model selector filtered to valid tags (`available_tags()`), cost ratio slider R (1.0–20.0, step 0.5, default 5.0), dynamic `decision.explain_tau(R)` caption, and airworthiness disclaimer text per SPEC §14.
- `aeroguard/ui/inspector.py`: Tab 1 placeholder with `render(*args, **kwargs)` displaying `st.info("Coming in T037: Engine Inspector tab.")`.
- `aeroguard/ui/fleet.py`: Tab 2 placeholder with `render(*args, **kwargs)` displaying `st.info("Coming in T038: Fleet Overview tab.")`.
- `aeroguard/ui/performance.py`: Tab 3 placeholder with `render(*args, **kwargs)` displaying `st.info("Coming in T039: Model Performance tab.")`.
- `aeroguard/ui/about.py`: Tab 4 placeholder with `render(*args, **kwargs)` displaying `st.info("Coming in T041: How it works tab.")`.
- `app.py`: Thin Streamlit application entrypoint with `st.set_page_config`, title/subtitle, cached loaders (`@st.cache_resource get_predictor`, `@st.cache_data get_demo_fleet`), sidebar invocation returning `(tag, R)`, and 4 tabs dispatching to their respective UI render functions.
- `tests/test_app.py`: 5 unit and integration tests verifying `.streamlit/config.toml` options, component badge HTML and interval formatting, AppTest headless app execution across all 4 tabs, default slider value 5.0, slider value update to 20.0 with zero exceptions, and model tag switching.

## Acceptance criteria (each: met / not met + evidence)
- [x] AppTest passes; manual `streamlit run app.py` starts without errors (stop it afterwards): met.
  - `tests/test_app.py` passes 5/5 tests in 4.56s using `streamlit.testing.v1.AppTest`.
  - AppTest confirms zero exceptions, 4 tabs (`"🔧 Engine Inspector"`, `"🛫 Fleet Overview"`, `"📊 Model Performance"`, `"ℹ️ How it works"`), default slider value 5.0, rerun at R=20.0 without errors, and airworthiness disclaimer present.
  - Manual Streamlit background execution (`Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m streamlit run app.py --server.port 8501 --server.headless true"`) verified via `Invoke-WebRequest -Uri "http://localhost:8501/_stcore/health"` returning HTTP 200 OK (`Status: 200, Content: ok`), then terminated cleanly with `Stop-Process` (`Process stopped: True`).
  - Full pytest test suite passes (190 passed in 36.98s); ruff lint passes cleanly (`All checks passed!`).

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `.\.venv\Scripts\python.exe -m pytest tests\test_app.py -q` (Task Verify) → 0 → `5 passed in 4.56s`
- `.\.venv\Scripts\python.exe -m pytest -q` (Global gate 1) → 0 → `190 passed in 36.98s`
- `.\.venv\Scripts\python.exe -m ruff check .` (Global gate 2) → 0 → `All checks passed!`
- `Start-Process ... -m streamlit run app.py ... ; Invoke-WebRequest ... /_stcore/health ; Stop-Process` → 0 → `Status: 200, Content: ok | Process stopped: True`

## Decisions/deviations (also in DECISIONS.md)
- None. Implementation strictly adheres to SPEC §14 and task steps.

## Fixes to earlier work
- None.

## Notes for next agent
- T037 will implement Tab 1 (`aeroguard/ui/inspector.py`):
  - Predictor caching is wired via `app.py::get_predictor(tag)`.
  - Demo fleet loading is wired via `app.py::get_demo_fleet(tag, source)`.
  - Reusable components `action_badge(action, decision_rul)` and `fmt_interval(lo, hi)` are available in `aeroguard.ui.components`.
  - Sample upload datasets are available in `data/sample/` (`sample_healthy_engine.csv`, `sample_degrading_engine.csv`, `sample_near_failure_engine.csv`, etc.).
