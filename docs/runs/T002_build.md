# T002 build report · round 1

## Files changed
- `requirements.txt`: created with `--extra-index-url https://download.pytorch.org/whl/cpu`, `torch==2.11.0` (without `+cu128` local suffix per T002 step 7), and exact installed versions for all 10 runtime libraries (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `shap`, `matplotlib`, `plotly`, `streamlit`, `joblib`).
- `requirements-dev.txt`: created with `-r requirements.txt` and exact installed versions for all 5 dev libraries (`pytest`, `pytest-cov`, `ruff`, `python-pptx`, `pypandoc_binary`).
- `scripts/check_env.py`: created environment verification script checking Python version, installed package versions, PyTorch CPU and CUDA matmuls (respecting `AEROGUARD_DEVICE=cpu`), LightGBM fit on 50 random rows, SHAP `TreeExplainer`, and Streamlit import; prints `ENV OK (device: cuda|cpu)` on success or exits 1 on failure.
- `docs/ENVIRONMENT.md`: created environment documentation recording Python `3.14.6`, `torch==2.11.0+cu128` (CUDA `12.8`), `NVIDIA GeForce RTX 5060 Laptop GPU` (`sm_120`), pinned package versions, and `.venv` recreation instructions.
- `.venv/` (git-ignored, not tracked): created Python `3.14.6` virtual environment with CUDA 12.8 PyTorch and all runtime/dev dependencies installed.

## Acceptance criteria (each: met / not met + evidence)
- Criterion 1: `.venv` exists and is git-ignored.
  - Status: met
  - Evidence: `.venv\Scripts\python.exe --version` exited 0 (`Python 3.14.6`); `git status --short` does not list `.venv`, and `git status --ignored -s | Select-String "\.venv"` prints `!! .venv/`.
- Criterion 2: `requirements.txt` and `requirements-dev.txt` exist with exact pins matching `pip freeze`.
  - Status: met
  - Evidence: All runtime pins (`numpy==2.5.4`, `pandas==3.1.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `shap==0.54.1`, `matplotlib==3.11.2`, `plotly==7.1.0`, `streamlit==1.67.0`, `joblib==1.6.0`, plus `torch==2.11.0` corresponding to `torch==2.11.0+cu128`) and dev pins (`pytest==9.2.0`, `pytest-cov==7.1.0`, `ruff==0.17.4`, `python-pptx==1.0.2`, `pypandoc_binary==1.17`) match `pip freeze`; `.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements-dev.txt` exited 0 with `Requirement already satisfied` for all packages.
- Criterion 3: `scripts/check_env.py` prints `ENV OK (device: cuda)` — or `cpu` with the fallback recorded in DECISIONS.md.
  - Status: met
  - Evidence: `.\.venv\Scripts\python.exe scripts\check_env.py` exited 0 and printed `ENV OK (device: cuda)` along with `CUDA GPU: NVIDIA GeForce RTX 5060 Laptop GPU`, `CUDA version: 12.8`, and `CUDA arch list: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`. Also tested with `$env:AEROGUARD_DEVICE="cpu"` (exit 0, `ENV OK (device: cpu)`). No fallback needed.
- Criterion 4: Python version, torch build and GPU status are recorded in the log entry and `docs/ENVIRONMENT.md`.
  - Status: met (pending orchestrator `tasks.py done` log entry)
  - Evidence: `docs/ENVIRONMENT.md` records Python `3.14.6`, `torch==2.11.0+cu128` (CUDA `12.8`), `NVIDIA GeForce RTX 5060 Laptop GPU` (`sm_120`), and recreate instructions; the orchestrator will include these details in the `AGENT_LOG.md` note upon PASS.

## Commands run (command → exit code → summary line), incl. Verify block and gates
- `py -0` → 0 → `-V:3.14[-64] *   Python 3.14.6` (only Python 3.14 installed initially)
- `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader` → 0 → `NVIDIA GeForce RTX 5060 Laptop GPU, 592.01, 8151 MiB`
- `python -m venv .venv; .\.venv\Scripts\python.exe -m pip install --upgrade pip` → 0 → `Successfully installed pip-26.3`
- `.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128` → 0 → `Successfully installed ... torch-2.11.0+cu128 ...`
- `.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn lightgbm shap matplotlib plotly streamlit joblib; .\.venv\Scripts\python.exe -m pip install pytest pytest-cov ruff python-pptx pypandoc_binary` → 0 → installed all 10 runtime packages and 5 dev packages cleanly using prebuilt wheels on Python 3.14.6
- `.\.venv\Scripts\python.exe -m pip install --dry-run --ignore-installed --extra-index-url https://download.pytorch.org/whl/cpu torch==2.11.0` → 0 → confirmed `torch-2.11.0+cpu` resolves on PyTorch CPU extra index
- `.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements-dev.txt` → 0 → `Requirement already satisfied` for every pinned dependency
- `.\.venv\Scripts\python.exe --version` (Verify) → 0 → `Python 3.14.6`
- `.\.venv\Scripts\python.exe scripts\check_env.py` (Verify) → 0 → `ENV OK (device: cuda)` (CPU matmul OK, CUDA matmul OK on `NVIDIA GeForce RTX 5060 Laptop GPU`, CUDA `12.8`, `sm_120`, LightGBM 50-row fit OK, SHAP `0.54.1` `TreeExplainer` OK, Streamlit `1.67.0` OK)
- `$env:AEROGUARD_DEVICE="cpu"; .\.venv\Scripts\python.exe scripts\check_env.py; Remove-Item Env:AEROGUARD_DEVICE` → 0 → `ENV OK (device: cpu)`
- `.\.venv\Scripts\python.exe -m pip freeze | Select-String -Pattern "torch|lightgbm|shap|streamlit|pandas"` (Verify) → 0 → `lightgbm==4.7.0`, `pandas==3.1.1`, `shap==0.54.1`, `streamlit==1.67.0`, `torch==2.11.0+cu128`
- `.\.venv\Scripts\python.exe -m pytest -q` (Gate) → 5 → `no tests ran in 0.02s` (no tests exist yet; test suite starts in T003 per AGENTS.md §6)
- `.\.venv\Scripts\python.exe -m ruff check .` (Gate) → 0 → `All checks passed!`
- Temp Google-docstring ruff check (`select=["E","F","W","I","B","UP","N","D"]`, `convention="google"`, `ignore=["D105","D107"]` on `scripts/check_env.py`) → 0 → `All checks passed!`
- `git status --short` → 0 → lists only `docs/ENVIRONMENT.md`, `docs/runs/T002_build.md`, `requirements-dev.txt`, `requirements.txt`, `scripts/check_env.py`; `.venv/` is ignored (`git status --ignored -s | Select-String "\.venv"` → `!! .venv/`)
- `Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='streamlit.exe'" | Where-Object { $_.CommandLine -like '*Ai Project*' -or $_.ExecutablePath -like '*Ai Project*' }` → 0 → no AeroGuard `.venv` python or streamlit processes running

## Decisions/deviations (also in DECISIONS.md)
- None. All packages (including `torch==2.11.0+cu128` with `sm_120` support and `shap==0.54.1`) have prebuilt wheels for Python `3.14.6` and work cleanly, so neither the Python `3.12` fallback nor the CPU PyTorch fallback was required.

## Fixes to earlier work
- None.

## Notes for next agent
- `.venv` runs **Python 3.14.6** with **CUDA 12.8 PyTorch (`torch==2.11.0+cu128`)** on `NVIDIA GeForce RTX 5060 Laptop GPU` (`sm_120`).
- `ruff` (`0.17.4`) is installed and `ruff check .` runs `BLE001` by default when no `pyproject.toml` is present; T003 creates `pyproject.toml` with explicit lint/pytest configuration.
- Note for orchestrator `AGENT_LOG.md` entry (`tasks.py done T002 --note "..."`): include Python `3.14.6`, `torch==2.11.0+cu128` (CUDA `12.8`), and `NVIDIA GeForce RTX 5060 Laptop GPU (sm_120)` so T002 acceptance criterion 4 is satisfied in `AGENT_LOG.md`.
