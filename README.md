# AeroGuard: Cost-Aware Engine Maintenance Planner

Probabilistic Remaining Useful Life (RUL) prediction and cost-aware maintenance decision support for turbofan engines using a calibrated Quantile 1D-CNN on NASA C-MAPSS telemetry.

## Problem

Airline maintenance planners must decide for every engine in the fleet whether to remove it for shop maintenance now (`PULL NOW`), schedule removal soon (`PLAN SOON`), or keep it flying (`SAFE TO FLY`). This decision is strongly asymmetric: removing an engine too late risks a safety-critical and highly expensive in-service failure, whereas removing it too early wastes remaining useful component life. AeroGuard ingests the last 30 flight cycles of engine telemetry (14 informative sensor channels in the primary FD001 track, plus 3 operating settings in the cross-condition regime track) to estimate Remaining Useful Life (RUL) in flight cycles. From these sequences, it produces a median RUL estimate, a calibrated 80% prediction interval, a cost-aware decision RUL, and an operational maintenance action to reduce late removals at a quantified cost in wasted engine life.

## Approach

- **Quantile 1D-CNN (core model):** Sequence regression over `(30, 14)` sensor windows trained with pinball loss to predict 7 non-crossing quantiles (`0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95`) through a monotonic output head, paired with an MSE 1D-CNN ablation.
- **Conformalized Quantile Regression (CQR):** Split-conformal calibration on a dedicated calibration engine split to calibrate the two-sided 80% display interval and the one-sided lower quantiles (`0.05, 0.10, 0.25`).
- **Cost-aware decision rule:** Maps the planner's asymmetric cost ratio *R* (late-removal cost vs. early-removal cost per cycle, `R ∈ [1, 20]`) to the Bayes-optimal quantile `τ*(R) = 1 / (1 + R)` clamped to `[0.05, 0.50]`, interpolates the calibrated lower quantiles for the decision RUL, and assigns `PULL NOW` (≤ 15 cycles), `PLAN SOON` (15–40 cycles), or `SAFE TO FLY` (> 40 cycles).
- **LightGBM and Ridge baselines:** Compares the CNN against a training-mean floor, Ridge regression, and LightGBM (point and quantile regression) on 56 tabular window features, alongside global/local explainability comparisons (CNN permutation/occlusion importance vs. LightGBM SHAP).
- **K-Means regime track:** Evaluates cross-condition generalization via zero-shot transfer from FD001 and a regime-aware pipeline using K-Means (`k = 6`) operating-regime clustering on the 3 operating settings with per-regime normalization on multi-condition data (`FD002`/`FD004`).

## Data Note

AeroGuard uses the **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) Turbofan Engine Degradation Simulation Data Set (Saxena & Goebel, 2008), covering subsets `FD001`–`FD004`. **This is simulated run-to-failure physics data, not real airline fleet telemetry.** Raw files (`train_FD00k.txt`, `test_FD00k.txt`, `RUL_FD00k.txt` in `data/raw/`) contain 26 whitespace-separated columns (`engine_id`, `cycle`, 3 operating settings, and 21 sensor channels), with test trajectories truncated prior to failure. See [docs/SPEC.md](docs/SPEC.md) for full dataset specifications and known limitations.

## Setup

Run all commands from the repository root in **Windows PowerShell** (see [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for verified hardware and package details):

```powershell
# 1. Create the virtual environment and upgrade pip
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 2. (Optional, for NVIDIA GPU acceleration) Install CUDA PyTorch before requirements-dev.txt
# .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install pinned runtime and development dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 4. Verify the Python environment
.\.venv\Scripts\python.exe scripts\check_env.py
```

## Usage

The commands below show the end-to-end project workflow (placeholder commands for modules implemented in upcoming pipeline and app tasks):

```powershell
# 1. Download and verify NASA C-MAPSS data (placeholder — implemented in T006)
.\.venv\Scripts\python.exe scripts\download_data.py

# 2. Run the end-to-end training and evaluation pipeline (placeholder — implemented in T044)
.\.venv\Scripts\python.exe scripts\run_all.py

# 3. Launch the interactive Streamlit application (placeholder — implemented in T038–T043)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To run the current test suite and linter checks:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

## Project Structure

Target repository layout across all project phases (from [AGENTS.md](AGENTS.md) §12):

```text
AGENTS.md  GEMINI.md  CLAUDE.md  README.md  tasklist.md  app.py
requirements.txt  pyproject.toml  .gitignore  .streamlit/config.toml
aeroguard/            config.py utils.py data.py preprocessing.py features.py regime.py datasets.py
                      metrics.py calibration.py decision.py policy.py explain.py inference.py
                      evaluation.py plotting.py models/{__init__,baselines,lgbm,cnn}.py
                      train_baselines.py train_lgbm.py train_cnn.py evaluate_cnn.py calibrate.py
                      evaluate_decisions.py run_policy.py summarize.py cross_condition.py
                      train_regime.py explain_report.py
                      ui/{sidebar,components,inspector,fleet,performance,about}.py
scripts/              tasks.py (task queue tool) check_env.py download_data.py eda.py make_samples.py
                      make_diagrams.py run_all.py export_pdfs.py make_submission.py
docs/runs/            <ID>_build.md, <ID>_verify.md (per-task reports; not part of the submission ZIP)
tests/                test_*.py, conftest.py
data/raw/             C-MAPSS text files (committed)   data/processed/ splits json   data/sample/ CSVs
models/fd001/  models/fd002_regime/                    trained artifacts (committed, small)
reports/metrics/ reports/figures/ reports/tables/ reports/screenshots/
report/               report_template.md build_report.py → AeroGuard_Report.docx
slides/               build_slides.py → AeroGuard_Slides.pptx
docs/                 SPEC.md AGENT_LOG.md DECISIONS.md TEAM.md DATASET.md TEST_EVIDENCE.md
                      APP_GUIDE.md DEMO_SCRIPT.md VIVA_PREP.md CODE_MAP.md DEPLOYMENT.md
                      COMPLIANCE_CHECK.md ENVIRONMENT.md HUMAN_REVIEW.md AUDIT_LOG.md
```

## Results

See reports/tables/ — filled in T057.

## Team

Group 10 (Section SE-A) — FAST-NUCES Islamabad, `AI2002 Artificial Intelligence` (Fall 2026). See [docs/TEAM.md](docs/TEAM.md) for member roles and project metadata.

- **GitHub repository URL (private):** `https://github.com/mohsinkhandevs/aeroguard-ai2002-group10`
- **Streamlit app URL:** Local Streamlit deployment (`streamlit run app.py`); cloud deployment not available (see [docs/DECISIONS.md](docs/DECISIONS.md) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).

## Disclaimer

AeroGuard is an academic semester project created for FAST-NUCES AI2002 (Fall 2026). All models are trained and evaluated solely on the simulated NASA C-MAPSS benchmark dataset rather than operational airline sensor streams or maintenance logs. This software is an educational research prototype and is not certified or intended for real-world aviation maintenance, airworthiness, or flight-release decisions.
