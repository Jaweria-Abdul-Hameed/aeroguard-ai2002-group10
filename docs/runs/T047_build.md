# T047 build report · round 1

## Files changed
- `docs/DEPLOYMENT.md` (new): Complete deployment readiness summary and step-by-step guide covering fresh-environment CPU verification, creating a **private** GitHub repository (`aeroguard-ai2002-group10`) and pushing `main`, deploying on Streamlit Community Cloud (`share.streamlit.io`) with `Advanced settings → Python 3.12`, inspecting build/runtime logs via **Manage app**, troubleshooting, and the local `streamlit run app.py` fallback for the live demo.
- `packages.txt` (new): Declares the Debian system dependency `libgomp1` so Streamlit Community Cloud installs `libgomp.so.1` required by the `lightgbm==4.7.0` `manylinux` wheel.
- `docs/DECISIONS.md`: Recorded the `12 Nov 2026 | T047` decision to add `packages.txt` (`libgomp1`) for Streamlit Community Cloud Linux container compatibility.

## Acceptance criteria (each: met / not met + evidence)
1. **Fresh-venv AppTest passes:** **met** — Created a clean temporary venv in `$env:TEMP\aeroguard_t047_venv` (outside the repository), installed only `requirements.txt` (resolving CPU-only `torch==2.11.0+cpu`, zero dev packages), forced `$env:AEROGUARD_DEVICE = "cpu"`, and ran both `scripts/check_env.py` (`ENV OK (device: cpu)`, `torch.cuda.is_available() == False`) and standalone `streamlit.testing.v1.AppTest` against `app.py` from the repository root (`FRESH_VENV_FULL_CHECK_OK torch=2.11.0+cpu`, exercising all 4 tabs, both `fd001` and `fd002_regime` model selectors, `R` slider updates, Holdout Engine 7 actions across cycles `1`/`178`/`259`, malformed/valid CSV uploads, 100-engine Fleet Overview table, Tab 3 `Failure Cost Penalty` switching, and Tab 4 LaTeX/team table with `0` exceptions). Cleaned up the temporary venv afterwards (`Temp venv removed: True`).
2. **Repository size, file sizes (< 50 MB), committed artifacts & `data/raw`, and zero secrets verified:** **met** — `git count-objects -vH` reported `in-pack: 887`, `packs: 2`, `size-pack: 19.89 MiB`; tracked working-tree files totaled `304` (`54.25 MiB`), largest file `data/raw/train_FD004.txt` (`9.87 MiB`, `0` files `> 50 MB`), `0` untracked files across `data/raw` (`15`), `data/processed` (`3`), `data/sample` (`8`), `models/fd001` (`12`), `models/fd002_regime` (`8`), `reports/metrics` (`18`), `reports/figures` (`31`), `reports/tables` (`7`), and `.streamlit` (`1`), `0` tracked files in `data/raw/_downloads/`, and `0` secrets or secret-named files found.
3. **`docs/DEPLOYMENT.md` complete:** **met** — Documents private GitHub repository setup (`gh` CLI and Web UI), `share.streamlit.io` deployment settings (`main`, `app.py`, `Advanced settings → Python 3.12`), log inspection (**Manage app**), troubleshooting, and local fallback launch/stop commands.
4. **Global gates pass:** **met** — `.\.venv\Scripts\python.exe -m ruff check .` (`All checks passed!`), `.\.venv\Scripts\python.exe -m ruff format --check .` (`78 files already formatted`), and `.\.venv\Scripts\python.exe -m pytest -q` (`232 passed in 55.76s`) all exited `0`.

## Commands run (command → exit code → summary line), incl. Verify block and gates

### Fresh-environment CPU verification commands & outputs (Verify)
- **Create temp venv and install `requirements.txt` only:**
  ```powershell
  $tmpVenv = Join-Path $env:TEMP "aeroguard_t047_venv"
  if (Test-Path $tmpVenv) { Remove-Item -Recurse -Force $tmpVenv }
  python -m venv $tmpVenv
  & "$tmpVenv\Scripts\python.exe" -m pip install --upgrade pip
  & "$tmpVenv\Scripts\python.exe" -m pip install -r requirements.txt
  ```
  → `0` → `Successfully installed ... lightgbm-4.7.0 ... matplotlib-3.11.2 ... numpy-2.5.4 pandas-3.1.1 ... plotly-7.1.0 ... scikit-learn-1.9.1 scipy-1.18.1 ... shap-0.54.1 ... streamlit-1.67.0 ... torch-2.11.0+cpu ...`

- **Run `scripts/check_env.py` and `AppTest` on `app.py` with `$env:AEROGUARD_DEVICE = "cpu"` (then remove temp venv):**
  ```powershell
  $env:AEROGUARD_DEVICE = "cpu"
  $tmpVenv = Join-Path $env:TEMP "aeroguard_t047_venv"
  $tmpPy = Join-Path $tmpVenv "Scripts\python.exe"
  & $tmpPy scripts\check_env.py
  & $tmpPy -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=120).run(); assert not at.exception, at.exception; print('AppTest tabs:', [t.label for t in at.tabs])"
  # Followed by full multi-tab, multi-model, R-slider, holdout, and CSV upload AppTest script
  Remove-Item -Recurse -Force $tmpVenv
  ```
  → `0` → Observed output:
  ```text
  Python: 3.14.6 (C:\Users\mohsi\AppData\Local\Temp\aeroguard_t047_venv\Scripts\python.exe)
  Installed packages:
    - torch: 2.11.0+cpu
    - numpy: 2.5.4
    - pandas: 3.1.1
    - scipy: 1.18.1
    - scikit-learn: 1.9.1
    - lightgbm: 4.7.0
    - shap: 0.54.1
    - matplotlib: 3.11.2
    - plotly: 7.1.0
    - streamlit: 1.67.0
    - joblib: 1.6.0
    - pytest: not installed
    - pytest-cov: not installed
    - ruff: not installed
    - python-pptx: not installed
    - pypandoc_binary: not installed
  PyTorch CPU matmul: OK
  CUDA check skipped (AEROGUARD_DEVICE=cpu); using CPU.
  LightGBM tiny fit (50 rows): OK
  SHAP import & TreeExplainer: OK (version 0.54.1)
  Streamlit import: OK (version 1.67.0)
  ENV OK (device: cpu)
  AppTest tabs: ['🔧 Engine Inspector', '🛫 Fleet Overview', '📊 Model Performance', 'ℹ️ How it works']
  FRESH_VENV_FULL_CHECK_OK torch=2.11.0+cpu
  Temp venv removed: True
  ```

### Repository size, committed artifacts, secrets, and Python 3.12 compatibility checks
- `.\.venv\Scripts\python.exe -c "..."` (`Requires-Python` metadata check across all 11 `requirements.txt` packages) → `0` → Confirmed all 11 packages support Python 3.12 (`numpy 2.5.4`, `scipy 1.18.1`, `shap 0.54.1` require `>=3.12`; `pandas`, `scikit-learn`, `matplotlib`, `streamlit` require `>=3.11`; `torch`, `lightgbm`, `joblib` require `>=3.10`; `plotly` requires `>=3.8`).
- `git count-objects -vH` → `0` → `count: 0`, `in-pack: 887`, `packs: 2`, `size-pack: 19.89 MiB`, `garbage: 0`.
- `.\.venv\Scripts\python.exe -` (tracked file size & artifact completeness check across `data/`, `models/`, `reports/`, `.streamlit/`) → `0` → `Tracked files: 304 | Total working-tree tracked size: 54.25 MiB | Files > 50 MB: 0 -> [] | Top largest: 9.87 MiB data/raw/train_FD004.txt | 0 untracked across all required artifact/data dirs | Tracked secret-named files: []`.
- `git ls-files data/raw/_downloads` → `0` (empty output; download staging excluded from git).
- `git grep -n -E "(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]+)" -- ":!docs/runs"` → `1` → No matches (0 secret tokens found).
- `Get-ChildItem -Force -Recurse -Include ".env*","*secret*","*.pem","*.key" | Where-Object { $_.FullName -notmatch "\\\.venv\\" -and $_.FullName -notmatch "\\\.git\\" }` → `0` → Empty output (0 secret files on disk).

### Global gates & working-tree state
- `.\.venv\Scripts\python.exe -m ruff check .` → `0` → `All checks passed!`
- `.\.venv\Scripts\python.exe -m ruff format --check .` → `0` → `78 files already formatted`
- `.\.venv\Scripts\python.exe -m pytest -q` → `0` → `232 passed in 55.76s`
- `git status --short; Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue` → `0` → `M docs/DECISIONS.md`, `?? docs/DEPLOYMENT.md`, `?? packages.txt`; no lingering Streamlit processes.

## Decisions/deviations (also in DECISIONS.md)
- **T047 (`packages.txt`):** Added `packages.txt` at the repository root containing `libgomp1` and recorded it in `docs/DECISIONS.md`, because Streamlit Community Cloud deploys onto minimal Debian Linux containers where `lightgbm==4.7.0` requires `libgomp.so.1` via apt even though Windows CPU verification passes from `requirements.txt` alone.

## Fixes to earlier work
- None required (`requirements.txt` already resolved CPU PyTorch `2.11.0+cpu` and all Python runtime dependencies without errors).

## Notes for next agent
- **T048** (`Push to a private GitHub repo and deploy on Streamlit Community Cloud`) can follow `docs/DEPLOYMENT.md` directly: ensure `packages.txt` is included in the T047 commit on `main`, create the **private** `aeroguard-ai2002-group10` repository with `gh repo create`, and select `Python 3.12` under Streamlit Community Cloud **Advanced settings** (matching `Requires-Python >= 3.12` for `numpy==2.5.4`, `scipy==1.18.1`, and `shap==0.54.1`).
- Note for **T058** (`scripts/make_submission.py`): consider whether `packages.txt` should be included alongside `requirements*.txt` in the submission ZIP whitelist or left for GitHub/cloud deployment only.
