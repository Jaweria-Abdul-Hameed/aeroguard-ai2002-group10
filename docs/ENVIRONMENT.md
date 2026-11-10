# AeroGuard Python Environment

Observed and verified during task **T002** on Windows 11.

## Verified Environment Summary

| Component | Value |
|---|---|
| Operating System | Windows 11 (x64) |
| Python | `3.14.6` (64-bit) |
| Virtual Environment | `.venv` (git-ignored) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (8151 MiB, Driver `592.01`, Blackwell `sm_120`) |
| PyTorch | `2.11.0+cu128` (CUDA `12.8`, `torch.cuda.is_available() == True`) |
| Supported CUDA Arches | `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`, `sm_120` |
| Verification Script | `.\.venv\Scripts\python.exe scripts\check_env.py` → `ENV OK (device: cuda)` |

## Pinned Dependencies

- **Runtime (`requirements.txt`):** Uses `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `torch==2.11.0` without the `+cu128` local suffix so Streamlit Community Cloud installs the CPU wheel while local environments accept the installed `2.11.0+cu128` CUDA wheel.
  - `torch==2.11.0` (local CUDA build: `2.11.0+cu128`)
  - `numpy==2.5.4`
  - `pandas==3.1.1`
  - `scipy==1.18.1`
  - `scikit-learn==1.9.1`
  - `lightgbm==4.7.0`
  - `shap==0.54.1`
  - `matplotlib==3.11.2`
  - `plotly==7.1.0`
  - `streamlit==1.67.0`
  - `joblib==1.6.0`
- **Development (`requirements-dev.txt`):** Includes `-r requirements.txt` plus:
  - `pytest==9.2.0`
  - `pytest-cov==7.1.0`
  - `ruff==0.17.4`
  - `python-pptx==1.0.2`
  - `pypandoc_binary==1.17`

## Recreating `.venv` (Windows PowerShell)

Run all commands from the repository root:

```powershell
# 1. Create and initialize the virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 2. Install CUDA 12.8 PyTorch first (supports RTX 5060 / sm_120)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install all remaining pinned runtime and dev packages
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 4. Verify the environment
.\.venv\Scripts\python.exe scripts\check_env.py
```

For CPU-only local reproduction (matching Streamlit Cloud), omit step 2 and run step 3 directly (pip will resolve `torch==2.11.0+cpu` from `--extra-index-url https://download.pytorch.org/whl/cpu`), or force CPU execution with an existing CUDA install via:

```powershell
$env:AEROGUARD_DEVICE = "cpu"
.\.venv\Scripts\python.exe scripts\check_env.py
```
