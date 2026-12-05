# AeroGuard Deployment Guide (Streamlit Community Cloud & Local Fallback)

> **Live deployment (06 Dec 2026):** https://aeroguard-ai2002-group10.streamlit.app/ — deployed from the fork `Jaweria-Abdul-Hameed/aeroguard-ai2002-group10`, branch `main`, file `app.py`, Python 3.12. After pushing to `mohsinkhandevs/aeroguard-ai2002-group10`, run `gh repo sync Jaweria-Abdul-Hameed/aeroguard-ai2002-group10` so the app redeploys.

This guide documents AeroGuard's deployment readiness verification and provides step-by-step instructions for deploying the application on **Streamlit Community Cloud** (`share.streamlit.io`) from a **private** GitHub repository, along with the local fallback procedure for the live demonstration (**07–09 Dec 2026**).

---

## 1. Deployment Readiness Summary

AeroGuard is configured to run without a GPU on Streamlit Community Cloud using committed model checkpoints, metrics, and dataset files:

| Requirement | Status / Configuration |
|---|---|
| **Entry point** | `app.py` (with `.streamlit/config.toml` light theme & `headless = true`) |
| **Python runtime deps** | `requirements.txt` (`--extra-index-url https://download.pytorch.org/whl/cpu` pulls CPU-only `torch==2.11.0+cpu`; all 11 pinned packages support Python 3.12) |
| **Linux system deps** | `packages.txt` (`libgomp1` for `lightgbm==4.7.0` OpenMP runtime `libgomp.so.1` on Debian containers) |
| **Compute device** | CPU-only at inference (`aeroguard.utils.get_device()` respects `AEROGUARD_DEVICE=cpu`; all `.pt` checkpoints are saved as CPU tensors and loaded with `map_location="cpu"`) |
| **Network at runtime** | None (`app.py` and `aeroguard/` make zero outbound network calls) |
| **Committed artifacts** | `data/raw/` (15 files), `data/processed/` (3), `data/sample/` (8), `models/fd001/` (12), `models/fd002_regime/` (8), `reports/metrics/` (18), `reports/figures/` (31), `reports/tables/` (7) |
| **Repository size** | `19.89 MiB` packed git database (`git count-objects -vH`); `54.25 MiB` working-tree tracked files; largest file `9.87 MiB` (`data/raw/train_FD004.txt`); **0 files > 50 MB** |
| **Secrets & ignores** | Zero secrets committed; `.venv/`, `.streamlit/secrets.toml`, and `data/raw/_downloads/` excluded in `.gitignore` |

---

## 2. Fresh-Environment CPU Verification (Local Simulation of Cloud)

Before pushing, verify that `app.py` boots and passes `AppTest` using a clean temporary virtual environment with **only `requirements.txt`** (no dev packages, no CUDA PyTorch) and `AEROGUARD_DEVICE=cpu`:

```powershell
# 1. Create a temporary venv outside the repository
$tmpVenv = Join-Path $env:TEMP "aeroguard_cloud_venv"
python -m venv $tmpVenv
& "$tmpVenv\Scripts\python.exe" -m pip install --upgrade pip
& "$tmpVenv\Scripts\python.exe" -m pip install -r requirements.txt

# 2. Force CPU execution and verify runtime imports + AppTest from repo root
$env:AEROGUARD_DEVICE = "cpu"
& "$tmpVenv\Scripts\python.exe" scripts\check_env.py
& "$tmpVenv\Scripts\python.exe" -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=120).run(); assert not at.exception, at.exception; print('AppTest tabs:', [t.label for t in at.tabs])"

# 3. Clean up temporary venv
Remove-Item -Recurse -Force $tmpVenv
```

Verified on `main`: `requirements.txt` resolves `torch==2.11.0+cpu` (`torch.cuda.is_available() == False`), `scripts/check_env.py` prints `ENV OK (device: cpu)`, and `AppTest` exercises all 4 tabs, both model tags (`fd001`, `fd002_regime`), cost-ratio slider `R`, holdout engine cycles, CSV uploads, and performance charts with zero exceptions.

---

## 3. Step 1 — Create a Private GitHub Repository and Push `main`

> **Academic Integrity Notice:** Always create a **private** GitHub repository so other student groups cannot copy the project code, models, or report. Streamlit Community Cloud supports deploying directly from private GitHub repositories once authorised.

### Option A: Using GitHub CLI (`gh`)

Run from the repository root in PowerShell:

```powershell
# 1. Confirm GitHub CLI authentication
gh auth status

# 2. Create the private repository, add 'origin', and push 'main'
gh repo create aeroguard-ai2002-group10 --private --source . --remote origin --push

# 3. Verify repository visibility is PRIVATE
gh repo view --json visibility,url
```

### Option B: Using GitHub Web UI

1. Sign in to GitHub and click **New repository**.
2. Enter repository name (e.g., `aeroguard-ai2002-group10`), select **Private**, leave initialization checkboxes **unchecked** (no README/license/.gitignore), and click **Create repository**.
3. Link and push your local `main` branch from PowerShell:

```powershell
git remote add origin https://github.com/<your-username>/aeroguard-ai2002-group10.git
git push -u origin main
```

Never commit `.streamlit/secrets.toml`, `.env`, or `.venv/`, and never force-push (`git push --force`) `main`.

---

## 4. Step 2 — Deploy on Streamlit Community Cloud (`share.streamlit.io`)

1. Open [https://share.streamlit.io](https://share.streamlit.io) and click **Sign in** → **Continue with GitHub**.
2. If deploying from a private repository for the first time, grant Streamlit Community Cloud OAuth access to read your private repositories when GitHub prompts.
3. Click **Create app** (or **New app**) and choose **Deploy a public app from GitHub** / **From existing repo**.
4. Fill in the deployment configuration:
   - **Repository:** `<your-github-username>/aeroguard-ai2002-group10`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** e.g. `aeroguard-ai2002-group10`
5. Click **Advanced settings...**:
   - **Python version:** Select **`3.12`** (required because `numpy==2.5.4`, `scipy==1.18.1`, and `shap==0.54.1` specify `Requires-Python >= 3.12`, and all packages in `requirements.txt` support 3.12).
   - **Secrets:** Leave empty (AeroGuard requires no API keys or database credentials).
   - Click **Save**.
6. Click **Deploy!** and wait for the container build (`packages.txt` + `requirements.txt`) and initial cold start (typically 5–15 minutes on first deploy).
7. Once booted, smoke-test the live URL:
   - Switch sidebar `Model Artifact` between `FD001 – single condition (CNN)` and `FD002 – regime-aware (CNN)`.
   - Move `Cost ratio R` between `1.0`, `5.0`, and `20.0`.
   - Open all 4 tabs (**Engine Inspector**, **Fleet Overview**, **Model Performance**, **How it works**).
   - Test CSV upload in Tab 1 using `data/sample/sample_near_failure_engine.csv` and `data/sample/sample_malformed.csv`.
8. Record the private GitHub URL and deployed Streamlit URL in `docs/TEAM.md` and `README.md`.

---

## 5. Step 3 — Checking Logs, Updating, and Troubleshooting

### Viewing Build and Runtime Logs

1. Open your deployed app on `share.streamlit.io` while signed into the deploying GitHub account.
2. Click **Manage app** in the bottom-right corner of the screen to open the container log drawer.
3. Review:
   - **Provisioning / build logs:** verify `apt-get` installed `libgomp1` from `packages.txt` and `pip` resolved `torch==2.11.0+cpu` from `requirements.txt`.
   - **Runtime logs:** inspect Python stdout, Streamlit warnings, and any tracebacks during user interaction.
4. Use the **⋮** menu inside **Manage app** to **Reboot app** (restarts the Python process and clears `@st.cache_resource` / `@st.cache_data`) if needed. Pushing new commits to `main` automatically triggers a redeploy.

### Common Cloud Issues & Fixes

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `OSError: libgomp.so.1: cannot open shared object file` | Missing OpenMP shared library on Debian slim image | Ensure `packages.txt` containing `libgomp1` is committed at the repository root and reboot/redeploy. |
| Build timeout or disk quota error installing `torch` | CUDA PyTorch wheels pulled instead of CPU wheel | Confirm `--extra-index-url https://download.pytorch.org/whl/cpu` is line 1 of `requirements.txt`. |
| `No trained model artifacts found in models/` | Uncommitted model checkpoints or wrong branch | Verify `git ls-files models/` lists all 20 artifacts on `main` and branch is set to `main`. |
| App sleeps after inactivity | Streamlit Cloud suspends idle free-tier apps | Click **Yes, get this app back up!** ~5 minutes before the demo; warming takes ~30–60 s. |
| Package wheel incompatibility on Python 3.10/3.11 | Wrong Python version selected in Advanced settings | Delete and redeploy with **Advanced settings → Python 3.12**. |

---

## 6. Step 4 — Local Fallback for the Live Demo (`07–09 Dec 2026`)

If Streamlit Community Cloud is sleeping, slow, unreachable on campus Wi-Fi, or unavailable during your live demo slot, run AeroGuard locally from the repository root in **Windows PowerShell**. A working local deployment satisfies the course requirement.

### Launch Commands

```powershell
# Interactive foreground launch (opens http://localhost:8501 in browser)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or run headless in the background (matching `docs/APP_GUIDE.md`) on CPU:

```powershell
$env:AEROGUARD_DEVICE = "cpu"
$proc = Start-Process -FilePath ".\.venv\Scripts\python.exe" `
  -ArgumentList "-m streamlit run app.py --server.port 8501 --server.headless true" `
  -PassThru
# Open http://localhost:8501 in Chrome/Edge
```

### Stop Background Server After Demo

```powershell
Stop-Process -Id $proc.Id
# Or stop any lingering Streamlit python processes:
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like "*streamlit*" } |
  ForEach-Object { Stop-Process -Id $_.ProcessId }
```

### Pre-Demo Checklist

1. Start the app 5 minutes before the demo slot and click through all 4 tabs so `@st.cache_resource` and `@st.cache_data` are warmed up.
2. Keep the verified demo engine coordinates from `docs/APP_GUIDE.md` §6 ready (`Holdout` Engine `7` at cycles `1`, `178`, `259`, plus `Official test fleet` Engines `40` and `3`).
3. Keep the presentation slides (`slides/AeroGuard_Slides.pptx`, generated in Phase 8 with embedded app screenshots) open as a zero-network backup.
