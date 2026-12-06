# AeroGuard: Cost-Aware Engine Maintenance Planner

**Selected Path:** Path A — Software-Based (`AI2002` Artificial Intelligence, FAST-NUCES Fall 2026)

Probabilistic Remaining Useful Life (RUL) prediction and cost-aware maintenance decision support for turbofan engines using a calibrated Quantile 1D-CNN on NASA C-MAPSS telemetry.

**Live app:** [https://aeroguard-ai2002-group10.streamlit.app/](https://aeroguard-ai2002-group10.streamlit.app/) (Streamlit Community Cloud; the first load after a quiet spell takes about 30 seconds). Test CSVs to upload are in [`data/test_uploads/`](data/test_uploads/).

---

## 1. Problem & Motivation

Airline fleet maintenance planners face an asymmetric operational decision for every turbofan engine:
- **Late removal ($ŷ > y$):** Overestimating remaining engine life risks an in-service failure, causing emergency diversions, secondary engine core destruction, severe passenger disruption, and multimillion-dollar costs.
- **Early removal ($ŷ < y$):** Underestimating remaining engine life pulls a healthy engine prematurely, discarding hundreds of flight cycles of usable component life and incurring unnecessary shop overhaul costs.

Standard machine learning baselines (e.g., MSE regression or point gradient boosting) minimize symmetric squared error, ignoring this operational asymmetry. On the NASA C-MAPSS benchmark, uncalibrated point models exhibit late prediction rates exceeding **62%**, presenting an unacceptable safety hazard.

**AeroGuard** solves this by formulating maintenance scheduling as an asymmetric decision problem:
1. Predicting seven non-crossing Remaining Useful Life quantiles ($\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$) via a **Monotonic Quantile 1D-CNN**.
2. Calibrating prediction intervals and lower risk quantiles through **Conformalized Quantile Regression (CQR)** to provide finite-sample coverage guarantees.
3. Mapping the operator's cost ratio $R = C_{late} / C_{early} \in [1, 20]$ to the Bayes-optimal quantile $\tau^*(R) = 1 / (1 + R)$ to derive an operational **Decision RUL**.
4. Assigning unambiguous, safety-critical maintenance actions:
   - **`PULL NOW`** ($\text{Decision RUL} \le 15$ cycles): Immediate shop removal required.
   - **`PLAN SOON`** ($15 < \text{Decision RUL} \le 40$ cycles): Maintenance scheduled at next operational base.
   - **`SAFE TO FLY`** ($\text{Decision RUL} > 40$ cycles): Engine cleared for continued flight operations.

---

## 2. Technical Approach

- **Monotonic Quantile 1D-CNN (Core Architecture):** Temporal convolutional network with 3 Conv1D layers (filters: `32, 64, 128`; kernel: `3`; `MaxPool1d(2)` after block 2), batch normalization, dropout (`p=0.20`), adaptive average pooling, `Linear(128 -> 64)`, and a monotonic dense head (`41,447` trainable parameters). The head anchors at median $q_{0.50}$ and expands symmetrically outward (downward to $q_{0.25}, q_{0.10}, q_{0.05}$ and upward to $q_{0.75}, q_{0.90}, q_{0.95}$) using strictly positive `softplus` offsets, mathematically guaranteeing non-crossing quantiles without post-hoc sorting.
- **Pinball Multi-Loss:** Jointly optimizes pinball check losses $\rho_\tau(u) = u(\tau - \mathbb{I}(u < 0))$ across all 7 quantiles.
- **Conformalized Quantile Regression (CQR):** Split-conformal calibration on a disjoint calibration engine split computes non-conformity scores $E_i = \max(q_{0.10}(x_i) - y_i, y_i - q_{0.90}(x_i))$ to calibrate empirical 80% intervals and lower decision quantiles.
- **Tabular Baselines & Explainability:** Evaluates the 1D-CNN against a Training-Mean floor, Ridge regression, and LightGBM (Point and Multi-Quantile) trained on 56 rolling window features. Global and local model behaviors are interpreted via TreeSHAP (LightGBM), channel permutation importance (1D-CNN), and local time-step occlusion.
- **K-Means Operating Regime Adaptation:** Extends single-condition models to complex multi-condition environments (`FD002`/`FD004`) using unsupervised K-Means clustering ($k=6$) over the 3 flight operating settings, applying regime-specific z-score normalization.

---

## 3. NASA C-MAPSS Dataset

AeroGuard is developed and evaluated on the **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) Turbofan Engine Degradation Simulation Data Set (Saxena & Goebel, 2008):
- **Raw Telemetry:** 26 whitespace-delimited columns: `engine_id`, `cycle`, 3 operating settings, and 21 sensor channels.
- **Subsets:** `FD001` (single condition, HPC degradation), `FD002` (six conditions, HPC degradation), `FD003` (single condition, HPC + Fan degradation), and `FD004` (six conditions, HPC + Fan degradation).
- **Target Formulation:** Piecewise linear RUL capped at 125 cycles ($RUL_{cap} = 125$) to reflect realistic component wear plateaus.
- **Sensor Filtering:** 7 uninformative flat-line sensors ($s_1, s_5, s_6, s_{10}, s_{16}, s_{18}, s_{19}$) are eliminated; 14 informative degradation channels are retained.
- **Windowing:** Fixed 30-cycle sliding windows sliced **strictly per engine** with replicate-left padding for shorter trajectories, completely preventing cross-engine data leakage.

> **Data Disclaimer:** NASA C-MAPSS is a physics-based simulation dataset. It does not contain proprietary airline telemetry or live flight recorder data.

---

## 4. Setup & Installation

Run all commands in **Windows PowerShell** from the repository root:

```powershell
# 1. Clone the repository
git clone https://github.com/mohsinkhandevs/aeroguard-ai2002-group10.git
cd aeroguard-ai2002-group10

# 2. Create the virtual environment
python -m venv .venv

# 3. Upgrade pip inside the venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 4. (Recommended for NVIDIA GPU acceleration) Install CUDA PyTorch wheel
# AeroGuard auto-detects CUDA (tested on NVIDIA RTX 5060 Laptop GPU, sm_120)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 5. Install runtime and development dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 6. Verify environment health
.\.venv\Scripts\python.exe scripts\check_env.py
```

---

## 5. Usage & Execution Commands

### 5.1 Interactive Streamlit Dashboard
Launch the production Streamlit application:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser. The app features:
1. **Fleet Overview:** Fleet-wide risk stratification, interactive cost-ratio slider ($R \in [1, 20]$), risk ranking table, and one-click maintenance plan CSV export.
2. **Single-Engine Inspector:** Deep-dive telemetry inspection, calibrated prediction intervals, probability of failure within 15 cycles, and local channel occlusion explanations.
3. **Model Performance:** Side-by-side benchmark tables, conformal calibration curves, decision confusion matrices, and run-to-failure policy simulation cost curves.
4. **How It Works:** Interactive visual walkthrough of the mathematics, pipeline architecture, and aviation maintenance rationale.

### 5.2 Automated Testing and Code Quality
Run the complete automated test suite and linter checks:
```powershell
# Run all 296 unit, scenario, and AppTest tests
.\.venv\Scripts\python.exe -m pytest -q

# Run fast PEP 8 and static analysis checks
.\.venv\Scripts\python.exe -m ruff check .

# Check formatting compliance
.\.venv\Scripts\python.exe -m ruff format --check .
```

### 5.3 End-to-End Pipeline Reproduction
To re-run the entire offline training, calibration, and evaluation pipeline from scratch:
```powershell
# Option A: Execute master orchestration script
.\.venv\Scripts\python.exe scripts\run_all.py

# Option B: Run individual pipeline stages
.\.venv\Scripts\python.exe -m aeroguard.train_baselines       # Mean & Ridge
.\.venv\Scripts\python.exe -m aeroguard.train_lgbm            # LightGBM point & quantile
.\.venv\Scripts\python.exe -m aeroguard.train_cnn             # Monotonic Quantile 1D-CNN (3 seeds)
.\.venv\Scripts\python.exe -m aeroguard.evaluate_cnn          # 1D-CNN evaluation
.\.venv\Scripts\python.exe -m aeroguard.calibrate             # Conformalized Quantile Regression
.\.venv\Scripts\python.exe -m aeroguard.evaluate_decisions    # Asymmetric decision classification
.\.venv\Scripts\python.exe -m aeroguard.run_policy            # Run-to-failure fleet simulation
.\.venv\Scripts\python.exe -m aeroguard.cross_condition       # Zero-shot cross-condition transfer
.\.venv\Scripts\python.exe -m aeroguard.train_regime          # K-Means regime clustering
.\.venv\Scripts\python.exe -m aeroguard.explain_report        # SHAP & Permutation explainability
.\.venv\Scripts\python.exe -m aeroguard.summarize             # Aggregate metrics & summary tables
```

### 5.4 Document & Slide Generation
Rebuild the 62-page project report, 22-slide presentation deck, and export to PDF:
```powershell
# Build DOCX report from template with live metric injection
.\.venv\Scripts\python.exe report\build_report.py

# Build 16:9 presentation slides with full speaker notes
.\.venv\Scripts\python.exe slides\build_slides.py

# Export DOCX and PPTX to PDF via Office COM automation
.\.venv\Scripts\python.exe scripts\export_pdfs.py
```

---

## 6. Empirical Results

All numbers below are generated directly by the pipeline and committed in `reports/metrics/` and `reports/tables/`.

### 6.1 Benchmark Model Comparison (FD001 `test_last`, $N=100$)
| Model | RMSE | MAE | NASA Score (Sum) | Late Rate | RMSE (Uncapped) |
|---|---|---|---|---|---|
| Mean Baseline | 41.9148 | 34.83 | 33055.1562 | 50.0 % | 43.043 |
| Ridge Regression | 16.1956 | 13.2928 | 448.0277 | 56.0 % | 17.3962 |
| LightGBM (Point) | 13.3045 | 9.963 | 277.794 | 62.0 % | 14.4129 |
| LightGBM (Quantile q50) | 13.7154 | 10.1064 | 323.1926 | 65.0 % | 14.4932 |
| Quantile 1D-CNN (q50) | 17.3194 | 14.0618 | 493.0772 | 44.0 % | 18.8593 |
| MSE 1D-CNN (Ablation) | 22.1918 | 16.4149 | 3152.8521 | 62.0 % | 23.0179 |

*Key finding: While LightGBM achieves the lowest symmetric point error (RMSE 13.30), it overestimates RUL on 62% of the test fleet. The Quantile 1D-CNN cuts dangerous late predictions to 44%, while multi-quantile training achieves a 6.4× lower NASA penalty than the MSE CNN ablation.*

### 6.2 Prediction Interval Coverage & CQR Calibration (80% Nominal Target)
| Model | Split | Raw Coverage | Calibrated Coverage | Target Coverage | Raw Mean Width | Calibrated Mean Width |
|---|---|---|---|---|---|---|
| Quantile 1D-CNN | test_last | 82.0 % | 86.0 % | 80.0 % | 45.9967 | 49.2103 |
| Quantile 1D-CNN | val | 82.0 % | 85.5 % | 80.0 % | 43.6131 | 46.8308 |
| Quantile 1D-CNN | test_all | 83.7 % | 87.0 % | 80.0 % | 44.1291 | 47.8307 |
| LightGBM (Quantile) | test_last | 73.0 % | 86.0 % | 80.0 % | 30.2976 | 34.7102 |
| LightGBM (Quantile) | val | 64.7 % | 84.5 % | 80.0 % | 26.6465 | 31.0322 |
| LightGBM (Quantile) | test_all | 62.0 % | 83.7 % | 80.0 % | 25.6245 | 30.0371 |

*Key finding: Conformalized Quantile Regression successfully restores valid empirical coverage ($\ge 80\%$) across all data splits with minimal interval widening (+3.21 cycles for the 1D-CNN).*

### 6.3 Maintenance Decision Classification Across Risk Ratios
| Split | Policy / Model | R | $\tau^*$ | Accuracy | Macro-F1 | PULL NOW Recall | Critical-Miss Rate | Late Rate | Mean Decision RUL |
|---|---|---|---|---|---|---|---|---|---|
| test_last | Quantile CNN (R=1) | 1 | 0.5000 | 88.0 % | 0.7615 | 70.0 % | 0.0 % | 44.0 % | 72.6391 |
| test_last | Quantile CNN (R=5) | 5 | 0.1667 | 86.0 % | 0.7292 | 100.0 % | 0.0 % | 17.0 % | 56.8315 |
| test_last | Quantile CNN (R=20) | 20 | 0.0500 | 75.0 % | 0.5827 | 100.0 % | 0.0 % | 2.0 % | 44.2134 |
| test_last | LightGBM Point ($\hat{y}$) | - | - | 93.0 % | 0.8346 | 70.0 % | 0.0 % | 62.0 % | 77.1556 |
| holdout | Quantile CNN (R=1) | 1 | 0.5000 | 92.6 % | 0.8164 | 86.5 % | 0.0 % | 37.0 % | 81.9342 |
| holdout | Quantile CNN (R=5) | 5 | 0.1667 | 89.0 % | 0.7383 | 99.8 % | 0.0 % | 13.2 % | 67.3482 |
| holdout | Quantile CNN (R=20) | 20 | 0.0500 | 77.9 % | 0.5995 | 100.0 % | 0.0 % | 3.2 % | 55.4039 |
| holdout | LightGBM Point ($\hat{y}$) | - | - | 95.2 % | 0.8919 | 88.8 % | 0.0 % | 43.7 % | 86.7134 |

*Key finding: Setting $R=5$ yields 100% `PULL NOW` recall on terminal test engines with 0.0% critical misses, providing absolute safety against overdue shop removals.*

### 6.4 Operational Policy Simulation (30 Holdout Engines Walked to Failure)
| Policy | R | $\tau^*$ | In-Service Failures | Failure Rate | Mean Wasted (cycles) | Total Wasted (cycles) | Total Cost ($C_F=50$) | Total Cost ($C_F=150$) | Total Cost ($C_F=500$) |
|---|---|---|---|---|---|---|---|---|---|
| Quantile CNN (R=1) | 1 | 0.5000 | 0 | 0.0 % | 16.1667 | 485.0 | 485.0 | 485.0 | 485.0 |
| Quantile CNN (R=2) | 2 | 0.3333 | 0 | 0.0 % | 20.6667 | 620.0 | 620.0 | 620.0 | 620.0 |
| Quantile CNN (R=3) | 3 | 0.2500 | 0 | 0.0 % | 22.8667 | 686.0 | 686.0 | 686.0 | 686.0 |
| Quantile CNN (R=5) | 5 | 0.1667 | 0 | 0.0 % | 26.5667 | 797.0 | 797.0 | 797.0 | 797.0 |
| Quantile CNN (R=8) | 8 | 0.1111 | 0 | 0.0 % | 28.3333 | 850.0 | 850.0 | 850.0 | 850.0 |
| Quantile CNN (R=10) | 10 | 0.0909 | 0 | 0.0 % | 30.0 | 900.0 | 900.0 | 900.0 | 900.0 |
| Quantile CNN (R=15) | 15 | 0.0625 | 0 | 0.0 % | 34.4333 | 1033.0 | 1033.0 | 1033.0 | 1033.0 |
| Quantile CNN (R=20) | 20 | 0.0500 | 0 | 0.0 % | 37.6 | 1128.0 | 1128.0 | 1128.0 | 1128.0 |
| LightGBM Point ($\hat{y} \le 15$) | - | - | 0 | 0.0 % | 15.8 | 474.0 | 474.0 | 474.0 | 474.0 |
| Oracle (True RUL $\le 15$) | - | - | 0 | 0.0 % | 15.0 | 450.0 | 450.0 | 450.0 | 450.0 |

*Key finding: AeroGuard achieves 0 in-service failures across all 30 holdout run-to-failure engines, operating within 1.17 cycles of the theoretical oracle at $R=1$ while providing strict risk controls as $R$ scales.*

### 6.5 Quantile 1D-CNN Multi-Seed Stability
| Seed | Best Epoch | Val Loss | RMSE | MAE | NASA Score (Sum) | Late Rate | Coverage | Mean Width |
|---|---|---|---|---|---|---|---|---|
| Seed 42 | 4 | 0.032 | 18.2154 | 13.602 | 809.3791 | 50.0 % | 83.0 % | 45.7664 |
| Seed 7 (Selected) | 6 | 0.0305 | 17.3194 | 14.0618 | 493.0772 | 44.0 % | 82.0 % | 45.9967 |
| Seed 2026 | 11 | 0.0337 | 18.981 | 14.9415 | 1189.3459 | 55.0 % | 64.0 % | 37.9243 |
| Aggregate (Mean) | - | - | 18.1719 | 14.2018 | 830.6007 | 49.7 % | 76.3 % | - |
| Aggregate (Std) | - | - | 0.8316 | 0.6806 | 348.6191 | 5.5 % | 10.7 % | - |

---

## 7. Application Screenshots

The 11 high-resolution application screenshots below (located in `reports/screenshots/`) demonstrate the live Streamlit user interface across diverse operational workflows:

| Screenshot | Description | File Link |
|---|---|---|
| **Fleet Overview** | Real-time risk distribution across 100 engines, risk stratification cards, interactive slider, and CSV export. | [`reports/screenshots/06_fleet_overview.png`](reports/screenshots/06_fleet_overview.png) |
| **Single-Engine: SAFE TO FLY** | Holdout Engine 7 at cycle 1 ($RUL > 40$ cycles), showing calibrated 80% interval and green action badge. | [`reports/screenshots/01_inspector_safe.png`](reports/screenshots/01_inspector_safe.png) |
| **Single-Engine: PLAN SOON** | Holdout Engine 7 at cycle 178 ($15 < RUL \le 40$ cycles), alerting planners to schedule shop maintenance. | [`reports/screenshots/02_inspector_plan.png`](reports/screenshots/02_inspector_plan.png) |
| **Single-Engine: PULL NOW** | Holdout Engine 7 at cycle 259 ($RUL \le 15$ cycles), commanding immediate engine removal. | [`reports/screenshots/03_inspector_pull.png`](reports/screenshots/03_inspector_pull.png) |
| **Cost Slider R=1** | Risk-neutral configuration ($\tau^* = 0.50$), median-based maintenance planning. | [`reports/screenshots/04_slider_R1.png`](reports/screenshots/04_slider_R1.png) |
| **Cost Slider R=20** | Highly risk-averse configuration ($\tau^* = 0.05$), conservative lower-bound protection. | [`reports/screenshots/05_slider_R20.png`](reports/screenshots/05_slider_R20.png) |
| **Model Performance** | Benchmark comparison, CQR empirical calibration curves, and error distribution charts. | [`reports/screenshots/07_model_performance.png`](reports/screenshots/07_model_performance.png) |
| **Policy Simulation** | Cumulative maintenance cost curves and failure counts across cost ratios on 30 holdout engines. | [`reports/screenshots/08_policy_simulation.png`](reports/screenshots/08_policy_simulation.png) |
| **CSV Upload Validation** | Successful user telemetry upload and automated schema validation. | [`reports/screenshots/09_upload_success.png`](reports/screenshots/09_upload_success.png) |
| **CSV Upload Error Handling** | Graceful error diagnostics for malformed or missing telemetry columns. | [`reports/screenshots/10_upload_error.png`](reports/screenshots/10_upload_error.png) |
| **How It Works** | Interactive educational walkthrough of system architecture, CQR theory, and Newsvendor decision rules. | [`reports/screenshots/11_how_it_works.png`](reports/screenshots/11_how_it_works.png) |

---

## 8. Project Structure

```text
AeroGuard/
├── AGENTS.md                  # Development rules and session protocols for AI agents
├── app.py                     # Streamlit application entry point (4 tabs)
├── aeroguard/                 # Core Python package
│   ├── config.py              # Central source of truth for constants, paths, thresholds
│   ├── utils.py               # Deterministic seeding, logging, GPU device detection
│   ├── data.py                # C-MAPSS dataset loaders and column definitions
│   ├── preprocessing.py       # Train-only StandardScaler and per-engine sliding window generator
│   ├── features.py            # 56 tabular rolling features for tree-based baselines
│   ├── regime.py              # K-Means clustering (k=6) for multi-condition adaptation
│   ├── datasets.py            # PyTorch Dataset wrappers and tensor batch builders
│   ├── metrics.py             # RMSE, MAE, NASA asymmetric scoring, coverage, pinball loss
│   ├── calibration.py         # Split Conformalized Quantile Regression (CQR)
│   ├── decision.py            # Bayes-optimal quantile mapper and action classifier
│   ├── policy.py              # Run-to-failure fleet maintenance simulation engine
│   ├── explain.py             # TreeSHAP, permutation importance, local channel occlusion
│   ├── inference.py           # Production predictor engine (AeroGuardPredictor)
│   ├── evaluation.py          # Unified multi-split model evaluation harness
│   ├── plotting.py            # High-resolution matplotlib visualization generators
│   ├── models/                # Architecture implementations
│   │   ├── baselines.py       # MeanBaseline and Ridge regression wrappers
│   │   ├── lgbm.py            # LightGBM point and multi-quantile regressors
│   │   └── cnn.py             # Monotonic Quantile 1D-CNN and MSE ablation
│   └── ui/                    # Streamlit modular user interface components
│       ├── sidebar.py         # Navigation and cost-ratio risk controls
│       ├── fleet.py           # Fleet Overview tab implementation
│       ├── inspector.py       # Single-Engine Inspector tab implementation
│       ├── performance.py     # Model Performance tab implementation
│       └── about.py           # How It Works educational tab implementation
├── scripts/                   # CLI automation and orchestration scripts
│   ├── run_all.py             # Master end-to-end pipeline execution runner
│   ├── check_env.py           # Virtual environment and package verification
│   ├── download_data.py       # NASA C-MAPSS dataset verification and ingestion
│   ├── eda.py                 # Exploratory data analysis figure generation
│   ├── export_pdfs.py         # Word and PowerPoint COM automation to PDF
│   └── tasks.py               # Task queue manager
├── report/                    # Final academic report
│   ├── report_template.md     # 15-section markdown report template with metric placeholders
│   ├── build_report.py        # Compiles DOCX report via Pandoc with live metrics
│   ├── AeroGuard_Report.docx  # Compiled Word document (62 pages, 10,655 words)
│   └── AeroGuard_Report.pdf   # Exported PDF deliverable (62 pages)
├── slides/                    # Final presentation deck
│   ├── build_slides.py        # 22-slide widescreen PowerPoint generator
│   ├── AeroGuard_Slides.pptx  # Compiled PPTX deck with speaker notes
│   └── AeroGuard_Slides.pdf   # Exported PDF presentation deliverable
├── docs/                      # Technical specifications and compliance audits
│   ├── SPEC.md                # Binding technical specification and mathematical formulas
│   ├── COMPLIANCE_CHECK.md    # 39-item line-by-line course statement compliance matrix
│   ├── TEST_EVIDENCE.md       # Empirical evidence across 6 operational test scenarios
│   ├── DEMO_SCRIPT.md         # Timed 7m 15s live presentation and demo walkthrough
│   ├── VIVA_PREP.md           # 44 Q&A viva preparation and 29-module code guide
│   ├── APP_GUIDE.md           # Comprehensive user manual for Streamlit dashboard
│   ├── DATASET.md             # Dataset documentation, physics background, limitations
│   ├── DECISIONS.md           # Recorded architectural choices and approved amendments
│   ├── ENVIRONMENT.md         # Hardware specifications and environment configuration
│   └── TEAM.md                # Team members, student roll numbers, and contribution statements
└── tests/                     # Automated test suite (296 passing tests across 39 modules)
```

---

## 9. Deliverables & Documentation Index

| Deliverable | Description | Format / Path |
|---|---|---|
| **Project Report** | 62-page academic report with pipeline diagram, results, and appendices | [`report/AeroGuard_Report.pdf`](report/AeroGuard_Report.pdf) · [`report/AeroGuard_Report.docx`](report/AeroGuard_Report.docx) |
| **Presentation Deck** | 22-slide widescreen presentation with complete speaker notes | [`slides/AeroGuard_Slides.pdf`](slides/AeroGuard_Slides.pdf) · [`slides/AeroGuard_Slides.pptx`](slides/AeroGuard_Slides.pptx) |
| **Streamlit Application** | Interactive maintenance dashboard (Fleet, Inspector, Performance, About), deployed on Streamlit Community Cloud | [https://aeroguard-ai2002-group10.streamlit.app/](https://aeroguard-ai2002-group10.streamlit.app/) · [`app.py`](app.py) (`streamlit run app.py`) |
| **Evaluation Notebook** | Executed notebook that recomputes accuracy, calibrated coverage, decision confusion matrices and the policy simulation from the saved models, and checks each against `summary.json` | [`notebooks/AeroGuard_Evaluation.ipynb`](notebooks/AeroGuard_Evaluation.ipynb) (rebuild: `python scripts/make_notebook.py`) |
| **Exhibition Videos** | Video 1: 40 s promotional teaser. Video 2: 2 min 20 s feature showcase of the live app (display only, no audio) | `video/AeroGuard_Video_1_Promo_Teaser.mp4` · `video/AeroGuard_Video_2_Feature_Showcase.mp4` (in the submission ZIP; not stored in git) |
| **Compliance Matrix** | Itemized audit against `AI_Project_Statement.md` and SPEC §16 | [`docs/COMPLIANCE_CHECK.md`](docs/COMPLIANCE_CHECK.md) |
| **Operational Test Evidence** | Validation evidence across 6 real-world input scenarios | [`docs/TEST_EVIDENCE.md`](docs/TEST_EVIDENCE.md) |
| **Live Demo Script** | 7-minute rehearsal script with assigned speaker roles and fallbacks | [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |
| **Viva Examination Guide** | 44 technical Q&As and 29-module codebase guide for defense | [`docs/VIVA_PREP.md`](docs/VIVA_PREP.md) |
| **User Application Guide** | Operational user manual for fleet planners and maintenance personnel | [`docs/APP_GUIDE.md`](docs/APP_GUIDE.md) |

---

## 10. Team & Course Information

- **Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus
- **Course:** `AI2002: Artificial Intelligence` (Fall 2026)
- **Selected Path:** Path A — Software-Based
- **Section:** SE-A
- **Group ID:** Group 10
- **Instructors:** Dr. Bilal · Ms. Noor ul Ain

### Team Members
| # | Name | Student ID | Primary Responsibilities |
|---|---|---|---|
| 1 | **Jaweria Abdul Hameed** | `24i-3025` | Data engineering, feature extraction (56 rolling metrics), tabular benchmarks (Mean, Ridge, LightGBM), and TreeSHAP explainability. |
| 2 | **Mohsin Khan** | `24i-3135` | Deep learning architecture (Monotonic Quantile 1D-CNN), multi-pinball loss, Conformalized Quantile Regression (CQR), K-Means regime clustering, and stress testing. |
| 3 | **Abdul Rafay Jamil** | `24i-3177` | Interactive Streamlit application (4 tabs, AppTest suite), CSV upload validation, scenario testing, pipeline runner, project report, and presentation deck. |

- **GitHub Repository (Private):** [`https://github.com/mohsinkhandevs/aeroguard-ai2002-group10`](https://github.com/mohsinkhandevs/aeroguard-ai2002-group10)
- **Streamlit App URL:** [https://aeroguard-ai2002-group10.streamlit.app/](https://aeroguard-ai2002-group10.streamlit.app/) (Streamlit Community Cloud, deployed from the fork `Jaweria-Abdul-Hameed/aeroguard-ai2002-group10`). Local fallback: `streamlit run app.py`; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## 11. Academic Disclaimer

AeroGuard is an academic semester research project created for FAST-NUCES AI2002 (Fall 2026). All models are trained and evaluated solely on the simulated NASA C-MAPSS benchmark dataset rather than operational airline sensor streams or live maintenance records. This software is an educational prototype and is not certified or intended for real-world aviation maintenance, airworthiness determination, or flight-release decisions.
