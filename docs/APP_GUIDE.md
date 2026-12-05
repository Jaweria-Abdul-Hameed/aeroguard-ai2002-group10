# AeroGuard Application Guide & Operating Manual

This manual provides instructions for launching, navigating, and interpreting the
**AeroGuard** interactive Streamlit application (`app.py`). AeroGuard is an AI-driven,
cost-aware decision support system designed to predict the Remaining Useful Life (RUL) of jet
engines from multivariate sensor telemetry (NASA C-MAPSS turbofan dataset) and recommend
optimal maintenance actions under asymmetric operational risk.

---

## 1. Quick Launch Instructions

### 1.1 Prerequisites
- Python 3.10+ installed within the project virtual environment (`.venv`).
- All dependencies installed (`requirements.txt`).
- Pre-trained models and calibration artifacts present in `models/fd001/` (and optionally `models/fd002_regime/`).
- Pre-computed metrics artifacts present in `reports/metrics/`.

### 1.2 Running the Application
From the repository root on Windows 11 (PowerShell):

```powershell
# Interactive foreground execution (opens default browser automatically)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Headless / background execution (custom port 8501)
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "-m streamlit run app.py --server.port 8501 --server.headless true" -PassThru
```

Once launched, access the web interface at:
**`http://localhost:8501`**

### 1.3 Stopping the Application
When finished, terminate the Streamlit server process:

```powershell
# In interactive mode: press Ctrl+C in the terminal.
# In background mode:
Get-Process -Name python | Where-Object { $_.CommandLine -like "*streamlit*" } | Stop-Process
```

---

## 2. Global Navigation & Sidebar Controls

The sidebar persists across all four application tabs, providing global configuration and risk parameter controls:

### 2.1 Model Artifact Selector
- **Options:**
  - `FD001 – single condition (CNN)`: Trained on sea-level HPC degradation (single flight regime).
  - `FD002 – regime-aware (CNN)`: Trained with K-Means operating regime clustering across 6 distinct flight conditions (dynamically displayed when artifacts exist in `models/fd002_regime/`).
- **Function:** Loads the corresponding PyTorch 1D-CNN weights, feature scaler, calibration non-conformity scores, and LightGBM model into memory via `@st.cache_resource`.

### 2.2 Maintenance Policy Risk Slider ($R$)
- **Control:** Continuous slider for cost ratio $R \in [1.0, 20.0]$ (default $R = 5.0$, step 0.5).
- **Physical Meaning:** Ratio of penalty for an unscheduled in-service engine failure / late removal ($C_{\text{over}}$) versus premature overhaul / wasted life ($C_{\text{under}}$):
  $$R = \frac{C_{\text{over}}}{C_{\text{under}}}$$
- **Live Text Feedback:** Dynamic caption displaying the optimal target quantile $\tau^*(R) = \frac{1}{1 + R}$:
  > *"Late removal is R× as costly as early removal → AeroGuard plans with a pessimistic estimate ($\tau^* = \dots$) that the true RUL exceeds with probability $\approx \dots$."*
  - $R = 1.0 \implies \tau^* = 0.50$ (Risk-neutral median planning).
  - $R = 5.0 \implies \tau^* = 0.167$ (Balanced industrial safety policy).
  - $R = 20.0 \implies \tau^* = 0.048$ (Ultra-conservative fail-safe policy).

### 2.3 Regulatory Airworthiness Disclaimer
- Prominently displayed in the sidebar:
  > *"Decision support on simulated NASA C-MAPSS data. Not for real airworthiness decisions."*

---

## 3. Tab-by-Tab Feature Walkthrough

### 3.1 Tab 1: 🔧 Engine Inspector
The diagnostic engine inspector allows maintenance engineers to investigate a single turbofan engine's full historical trajectory, examine predicted RUL degradation curves, view calibrated uncertainty intervals, and inspect local feature attributions.

1. **Telemetry Data Source Radio:**
   - `Official test fleet`: 100 engines from NASA FD001 test set (truncated prior to failure).
   - `Holdout run-to-failure engines`: 30 held-out engines monitored from cycle 1 to terminal failure.
   - `Upload CSV`: Custom operator CSV file conforming to the 26 C-MAPSS columns.
2. **Engine ID Selector & Cycle Slider:**
   - Dropdown selects the target engine (e.g. Engine 7).
   - The inspection cycle slider scrubs backwards and forwards in operational history (1 to max cycle). The analysis window represents the 30-cycle observation window ending at the selected cycle.
3. **Action Badge & Metric Cards:**
   - **Large Action Badge:** Styled color-coded status banner (`SAFE TO FLY`, `PLAN SOON`, or `PULL NOW`) with the exact Decision RUL.
   - **Median RUL ($q_{50}$):** Point prediction from the 1D-CNN (50th percentile).
   - **Calibrated 80% Interval:** Conformalized Quantile Regression (CQR) $[q_{10} - s, q_{90} + s]$ interval in cycles.
   - **Decision RUL:** Risk-adjusted RUL evaluated at $\tau^*(R)$ in cycles.
   - **Current Cycle:** Active operating cycle selected.
4. **Interactive Plotly RUL Progression Chart:**
   - **Blue Solid Line:** Predicted median RUL ($q_{50}$).
   - **Blue Shaded Band:** Calibrated 80% prediction interval.
   - **Orange Dashed Line:** Continuous risk-adjusted Decision RUL at current $R$.
   - **Red & Amber Dotted Horizontal Lines:** Operational thresholds at 15 cycles (`PULL NOW`) and 40 cycles (`PLAN SOON`).
   - **Vertical Dashed Line:** Currently inspected flight cycle.
   - **Ground Truth Checkbox:** Toggle to overlay the true capped RUL trajectory (available on holdout engines).
5. **Sensor Telemetry Trends:**
   - Multiselect dropdown to plot standardized telemetry histories across active sensors (defaulting to primary degradation indicators: $T_{48}$ sensor 11, $T_{24}$ sensor 4, and $BPR$ sensor 12).
   - Shaded rectangle highlights the active 30-cycle observation window.
6. **Window Feature Attribution & Explanations Panel:**
   - **Plain-Language Summary:** One-sentence natural language interpretation of dominant degradation drivers.
   - **LightGBM SHAP Top-5 Table:** Local Tree SHAP attributions indicating which rolling statistics (mean, std, slope, min) exerted the strongest positive or negative impact on RUL.
   - **1D-CNN Channel Occlusion Bar Chart:** Local perturbation sensitivity showing RUL shift (in cycles) when each sensor channel is zeroed out.

---

### 3.2 Tab 2: 🛫 Fleet Overview
Designed for fleet reliability managers to review and prioritize maintenance across all active aircraft engines simultaneously.

1. **Fleet Source Selector:**
   - Toggle between `Official test fleet` (100 engines), `Holdout run-to-failure engines` (30 engines), or `Upload CSV` (multi-engine telemetry).
2. **Fleet Summary Metric Cards:**
   - `🚨 PULL NOW`: Number and percentage of engines requiring immediate shop removal.
   - `⚠️ PLAN SOON`: Number and percentage of engines scheduled for maintenance within 40 cycles.
   - `✅ SAFE TO FLY`: Number and percentage of healthy engines dispatched for flight.
3. **Interactive Fleet Distribution Charts:**
   - **Distribution Histogram:** Stacked histogram of Decision RUL across 5-cycle bins, color-coded by action category, with clear vertical threshold markers.
   - **Ranked Engine Bars:** Horizontal bar ranking of all fleet engines ordered ascending by Decision RUL, allowing immediate identification of the most critical units.
4. **Prioritised Maintenance Schedule Table:**
   - Interactive table listing: `Engine`, `Cycle`, `Median RUL`, `80 % interval`, `Decision RUL`, and `Action`.
   - Each row is subtly tinted by action status (red, amber, green).
   - Re-ranks instantly when $R$ is adjusted without re-running heavy neural inferences.
5. **Maintenance Plan CSV Export:**
   - `Download maintenance plan (CSV)` button exports the prioritized schedule with current timestamps and risk parameters for enterprise ERP/MRO systems.

---

### 3.3 Tab 3: 📊 Model Performance
Presents comprehensive offline empirical benchmark evidence read dynamically from `reports/metrics/*.json`:

1. **Section 1 — Benchmark Model Comparison:**
   - Performance table on the official C-MAPSS test set ($N=100$): Mean Baseline (M0), Ridge (M1), LightGBM (M2/M2b), 1D-CNN Quantile (M3), and MSE Ablation.
   - Metrics: RMSE (capped/uncapped), MAE, NASA asymmetric penalty score, Late Rate ($ŷ > y$), 80% Coverage, and Mean Interval Width.
   - Actual vs. predicted RUL scatter plot (`cnn_pred_vs_true_fd001.png`).
2. **Section 2 — Uncertainty Calibration (CQR Coverage):**
   - Empirical coverage and interval width before vs. after Conformalized Quantile Regression.
   - Displays conformal correction parameter $s$ fitted on calibration engines.
   - Calibration reliability curve (`calibration_coverage_fd001.png`).
3. **Section 3 — Maintenance Decision Quality:**
   - Classification accuracy, Macro F1, PULL NOW recall, and critical-miss rate across $R \in \{1, 5, 20\}$.
   - Confirms **0.0% critical-miss rate** (engines with true RUL $\le 15$ misclassified as SAFE TO FLY).
   - Multi-panel confusion matrix figure (`decision_confusion_fd001.png`).
4. **Section 4 — Policy Simulation & Cost Optimization:**
   - Operational lifecycle simulation across run-to-failure engines.
   - Interactive selectbox for catastrophic failure penalty multiplier ($C_{\text{fail}} \in \{50, 150, 500\}$).
   - Interactive dual-axis tradeoff plot (wasted cycles vs. in-service failures) and total cost curve comparing 1D-CNN against the Oracle and LightGBM point baseline.
5. **Section 5 — Cross-Condition Generalization:**
   - Evaluation of model transfer from single-condition FD001 to 6-condition FD002/FD004.
   - Compares zero-shot direct transfer against K-Means regime-aware normalisation.
   - Comparison chart (`cross_condition_comparison.png`).
6. **Section 6 — Model Explainability & Sensor Consensus:**
   - Global agreement metrics between 1D-CNN permutation importance and LightGBM Tree SHAP.
   - Displays Spearman rank correlation coefficient ($\rho$) and statistical significance ($p$-value).
   - Consensus ranking table identifying primary degradation sensors ($T_{48}$ HPC outlet temperature, $T_{24}$, $BPR$).
   - Consensus importance figure (`importance_comparison_fd001.png`).

---

### 3.4 Tab 4: ℹ️ How It Works (Methodology & Architecture)
Provides examiners, auditors, and technical personnel with complete mathematical and systemic documentation:

1. **Problem Statement & Personas:** Economic trade-offs of commercial aircraft turbofan maintenance and target airline reliability roles.
2. **End-to-End System Pipeline:** High-resolution 10-stage architecture diagram (`pipeline_diagram.png`).
3. **Deep Learning Model (Quantile 1D-CNN):** ConvBlock architecture, adaptive pooling, multi-quantile pinball loss, and mathematical formulation of the strictly monotonic Softplus offset head:
   $$q_{50} = m, \quad q_{25} = q_{50} - \text{softplus}(\delta_1), \quad q_{10} = q_{25} - \text{softplus}(\delta_2), \quad q_{05} = q_{10} - \text{softplus}(\delta_3)$$
   $$q_{75} = q_{50} + \text{softplus}(\delta_4), \quad q_{90} = q_{75} + \text{softplus}(\delta_5), \quad q_{95} = q_{90} + \text{softplus}(\delta_6)$$
4. **Cost-Aware Decision Rule:** Derivation of asymmetric risk parameter $R$, optimal decision quantile $\tau^*(R) = \frac{1}{1+R}$, continuous quantile curve interpolation, and operational action threshold mapping:
   $$\text{Action} = \begin{cases} \textbf{PULL NOW} & \text{if } \text{Decision RUL} \le 15 \text{ cycles} \\ \textbf{PLAN SOON} & \text{if } 15 < \text{Decision RUL} \le 40 \text{ cycles} \\ \textbf{SAFE TO FLY} & \text{if } \text{Decision RUL} > 40 \text{ cycles} \end{cases}$$
5. **Dataset & Technical Limitations:** Full disclosure of NASA C-MAPSS simulator characteristics and constraints per `docs/SPEC.md` §4.
6. **Project Team & Academic Credits:** Author roster, student roll numbers, instructor credits, and literature citations.

---

## 4. Operational Interpretation Guide

### 4.1 Action Thresholds & Maintenance Actions
AeroGuard maps continuous risk-adjusted Decision RUL into three distinct fleet maintenance categories:

| Action Badge | Decision RUL Range | Operational Definition & Protocol |
|---|---|---|
| 🚨 **PULL NOW** | $\le 15.0\text{ cycles}$ | **Critical Overhaul Required:** Engine has entered terminal degradation. Remove immediately for heavy shop maintenance before next flight. Prevents catastrophic in-service failure. |
| ⚠️ **PLAN SOON** | $15.0 < \text{RUL} \le 40.0\text{ cycles}$ | **Scheduled Maintenance Window:** Degradation detected. Order replacement parts, allocate shop bay capacity, and schedule maintenance at the next scheduled turnaround. |
| ✅ **SAFE TO FLY** | $> 40.0\text{ cycles}$ | **Nominal Operations:** Engine is healthy with sufficient operating margin. Dispatch aircraft without maintenance restriction. |

### 4.2 Prediction Interval vs. Decision RUL
- **Median RUL ($q_{50}$):** The central point estimate. In a symmetric world, 50% of engines fail before this cycle and 50% fail after. Relying solely on $q_{50}$ leads to unacceptably high in-service failure rates.
- **Calibrated 80% Prediction Interval $[lo, hi]$:** Derived using distribution-free Conformalized Quantile Regression (CQR). Guarantees that on unseen engines from the same distribution, the true RUL falls inside $[lo, hi]$ with $\ge 80\%$ probability.
- **Decision RUL:** Evaluated at $\tau^*(R) = \frac{1}{1+R}$. When $R > 1$, $\tau^* < 0.50$, shifting the planning value downward along the calibrated quantile curve. For example, at $R=5.0$ ($\tau^*=0.167$), the Decision RUL is a conservative estimate that true life will exceed with $\approx 83.3\%$ probability.

---

## 5. Upload Format & Data Specifications

Users can upload custom engine telemetry into Tab 1 or Tab 2 using standard CSV files:

### 5.1 CSV Schema Requirements
The uploaded CSV must contain a header row with the 26 standard NASA C-MAPSS column names (order-independent; extra columns are ignored):

```csv
engine_id,cycle,setting_1,setting_2,setting_3,sensor_1,sensor_2,sensor_3,sensor_4,sensor_5,sensor_6,sensor_7,sensor_8,sensor_9,sensor_10,sensor_11,sensor_12,sensor_13,sensor_14,sensor_15,sensor_16,sensor_17,sensor_18,sensor_19,sensor_20,sensor_21
```

### 5.2 Formatting Rules
- **Delimiter:** Standard comma (`,`). Files delimited by tab, semicolon, or pipe are automatically rejected with a helpful warning.
- **Data Types:** All columns must be strictly numeric (integers or floats).
- **Cycle Ordering:** Operating cycles must be strictly increasing per engine without duplicate cycles.
- **Trajectory Length:**
  - Standard sequences should have $\ge 30$ cycles.
  - Short sequences ($< 30$ cycles) are automatically padded via edge replication with a visible UI warning.
- **Payload Ceiling:** Maximum uploaded file size is **5.0 MB**.

### 5.3 Reference Sample Files
Sample datasets are available in `data/sample/`:
- `sample_healthy_engine.csv`: Engine 1, cycles 1–60 (early healthy life).
- `sample_degrading_engine.csv`: Engine 40, cycles 1–133 (moderate wear).
- `sample_near_failure_engine.csv`: Engine 34, cycles 1–170 (terminal degradation).
- `sample_short_sequence.csv`: Engine 12, cycles 1–12 (tests replicate padding).
- `sample_fleet_5_engines.csv`: Multi-engine fleet containing 5 distinct engine trajectories.
- `sample_malformed.csv`: Corrupt file (missing `sensor_11`) used to verify error trapping.

---

## 6. Verified Demo Engine Reference List

The following benchmark engines and operating cycles have been verified in this session to produce the full spectrum of operational maintenance actions and demonstrate risk sensitivity during examiner live demos:

### 6.1 Individual Engine Trajectory Demos (Tab 1: Engine Inspector)

Select **`Holdout run-to-failure engines`** in Tab 1, choose **`Engine 7`**, and set the sidebar cost ratio to **$R = 5.0$**:

| Demo Action | Target Engine | Operating Cycle | Median RUL ($q_{50}$) | 80% Calibrated Interval | Decision RUL ($R=5.0$) | Verified Action |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **SAFE TO FLY** | Engine 7 | **Cycle 1** | 135.1 cycles | [121.1, 154.3] cycles | **124.5 cycles** | ✅ **SAFE TO FLY** |
| **PLAN SOON** | Engine 7 | **Cycle 178** | 57.3 cycles | [33.7, 89.1] cycles | **39.2 cycles** | ⚠️ **PLAN SOON** |
| **PULL NOW** | Engine 7 | **Cycle 259** (last) | 3.5 cycles | [0.0, 23.4] cycles | **0.0 cycles** | 🚨 **PULL NOW** |

*(Examiner note: Engine 7 reaches true failure at cycle 259. Toggling the "Show ground truth RUL" checkbox visually validates the model's tracking against actual engine life).*

---

### 6.2 Risk Parameter Sensitivity Demos ($R$ Slider)

Demonstrates how adjusting planner risk tolerance changes operational recommendations for identical physical telemetry:

#### Example A: Holdout Engine 7 at Cycle 178
With **Holdout Engine 7** selected at **Cycle 178** ($q_{50} = 57.3\text{ cyc}$, interval $[33.7, 89.1]\text{ cyc}$):
- **$R = 1.0$ ($\tau^* = 0.50$):** Decision RUL = **$57.3\text{ cycles}$** $\implies$ ✅ **SAFE TO FLY** (Aggressive / risk-neutral policy).
- **$R = 5.0$ ($\tau^* = 0.167$):** Decision RUL = **$39.2\text{ cycles}$** $\implies$ ⚠️ **PLAN SOON** (Balanced safety policy).
- **$R = 20.0$ ($\tau^* = 0.048$):** Decision RUL = **$23.2\text{ cycles}$** $\implies$ ⚠️ **PLAN SOON** (Deep conservative planning).

#### Example B: Test Fleet Engine 40 at Final Cycle (Cycle 133)
Select **`Official test fleet`**, choose **`Engine 40`** at its final cycle (**Cycle 133**, $q_{50} = 32.8\text{ cyc}$, interval $[19.7, 54.0]\text{ cyc}$):
- **$R = 1.0$ ($\tau^* = 0.50$):** Decision RUL = **$32.8\text{ cycles}$** $\implies$ ⚠️ **PLAN SOON**.
- **$R = 5.0$ ($\tau^* = 0.167$):** Decision RUL = **$21.6\text{ cycles}$** $\implies$ ⚠️ **PLAN SOON**.
- **$R = 20.0$ ($\tau^* = 0.048$):** Decision RUL = **$13.1\text{ cycles}$** $\implies$ 🚨 **PULL NOW** (*Shifts action group from PLAN SOON to PULL NOW!*).

#### Example C: Test Fleet Engine 3 at Final Cycle (Cycle 126)
Select **`Official test fleet`**, choose **`Engine 3`** at its final cycle (**Cycle 126**, $q_{50} = 60.6\text{ cyc}$, interval $[38.1, 92.5]\text{ cyc}$):
- **$R = 1.0$ ($\tau^* = 0.50$):** Decision RUL = **$60.6\text{ cycles}$** $\implies$ ✅ **SAFE TO FLY**.
- **$R = 5.0$ ($\tau^* = 0.167$):** Decision RUL = **$43.1\text{ cycles}$** $\implies$ ✅ **SAFE TO FLY**.
- **$R = 20.0$ ($\tau^* = 0.048$):** Decision RUL = **$27.7\text{ cycles}$** $\implies$ ⚠️ **PLAN SOON** (*Shifts action group from SAFE TO FLY to PLAN SOON!*).

---

### 6.3 Fleet-Wide Overview Demos (Tab 2: Fleet Overview)

On the **`Official test fleet`** ($N = 100$ engines at final observed cycles), modifying $R$ in the sidebar triggers instant fleet-wide re-classification:

| Risk Setting | $\tau^*(R)$ Policy | 🚨 PULL NOW Engines | ⚠️ PLAN SOON Engines | ✅ SAFE TO FLY Engines |
|---|:---:|:---:|:---:|:---:|
| **$R = 1.0$** | $\tau^* = 0.50$ | 10 engines (10.0%) | 14 engines (14.0%) | 76 engines (76.0%) |
| **$R = 5.0$ (Default)** | $\tau^* = 0.167$ | 19 engines (19.0%) | 12 engines (12.0%) | 69 engines (69.0%) |
| **$R = 20.0$** | $\tau^* = 0.048$ | 24 engines (24.0%) | 15 engines (15.0%) | 61 engines (61.0%) |

---

## 6a. Additional Features

| Where | Feature | What to show |
|---|---|---|
| Engine Inspector | "Why this recommendation" panel and position bar | How the cost ratio turns a range into an action. |
| Engine Inspector | Enter readings (single prediction) | Load an example engine, type its latest 14 sensor readings, press Predict: both models' results, a comparison chart and the drivers of each. |
| Engine Inspector | Second opinion: LightGBM | CNN and LightGBM side by side, plus a LightGBM line on the trend chart. The action still comes from the CNN. |
| Engine Inspector | Show ground truth RUL | Cards comparing prediction, interval and action with the truth. |
| Engine Inspector | Cost-ratio table (expander) | Action at R = 1, 3, 5, 10, 20 for the same window. |
| Engine Inspector | What-if simulator (expander) | Shift a sensor and the CNN predicts again, live. |
| Upload CSV | Sample downloads and range guard | A file with zeroed or wrong-unit sensors is refused. |
| Fleet Overview | Priority cards, Uncertainty Ranges chart, action filter | Most urgent engines first. |
| Model Performance | Section 7 Error Analysis | Predicted vs true, error by band, five largest misses. |
| Model Performance | Section 9 Inside the Models | Pick CNN, LightGBM or Ridge: a layer table traced through the saved CNN, a real LightGBM tree, Ridge weights, and every figure with what it shows, how to read it and what it tells us. |
| Model Performance | Section 9 confusion matrices and error heatmaps | Below the chosen model: action confusion matrices for the CNN (at the sidebar R), LightGBM and Ridge on the 100 test engines, and heatmaps of error size and direction by true-RUL band. |
| Model Performance | Section 8 Live Reliability Checks | Press the button: 10 valid and invalid cases. |

## 7. Performance Benchmarks & Response Latency

AeroGuard leverages two-level caching (`@st.cache_resource` for PyTorch/LightGBM model weights and `@st.cache_data` for raw telemetry and full-trajectory quantiles). In-session performance profiling on laptop CPU demonstrates sub-second responsiveness for all live user interactions (target $< 3.0\text{ s}$ per SPEC §14):

| Interaction / Workflow | Measured Latency | Target Latency | Status |
|---|:---:|:---:|:---:|
| **Initial Cold App Load** | 4.93 s | $< 10.0\text{ s}$ | ✅ Pass (One-time artifact load) |
| **Tab 1: Switch Fleet Data Source** | 0.62 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 1: Select Different Engine** | 0.54 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 1: Move Inspection Cycle Slider** | 0.55 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Sidebar: Adjust Cost Ratio $R$ Slider** | 0.54 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 2: Switch Fleet Telemetry Source** | 0.71 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 2: Toggle Fleet Visualization View** | 0.53 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 3: Select Failure Cost Penalty ($C_{\text{fail}}$)** | 0.51 s | $< 3.0\text{ s}$ | ✅ Pass |
| **Tab 1/2: Upload & Validate Sample CSV** | 1.04 s | $< 3.0\text{ s}$ | ✅ Pass |

---

## 8. Troubleshooting & FAQ

### Q1: The browser shows "Unable to connect" when opening `http://localhost:8501`.
- **Solution:** Verify the Streamlit server is active. Run `Get-Process python` in PowerShell. Ensure port 8501 is not occupied by another instance. If needed, launch with an alternate port:
  `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502`

### Q2: I see "No trained predictor available. Select a valid model tag in the sidebar."
- **Solution:** Pre-trained model weights are missing from `models/fd001/`. Run the training pipeline to regenerate them:
  `.\.venv\Scripts\python.exe -m aeroguard.train_cnn`
  `.\.venv\Scripts\python.exe -m aeroguard.calibrate`

### Q3: Tab 3 displays warnings saying metrics files are missing.
- **Solution:** Run the summary aggregator script to compile all offline evaluation JSONs:
  `.\.venv\Scripts\python.exe -m aeroguard.summarize`

### Q4: Uploaded CSV displays an error: "Wrong delimiter detected".
- **Solution:** AeroGuard strictly requires standard comma-separated CSV format. If exporting from Excel on European locale systems where semicolons (`;`) are default, convert the file to comma delimiters before uploading.

### Q5: Uploaded CSV displays a replicate padding warning.
- **Solution:** Sequences with fewer than 30 cycles cannot form a complete temporal receptive field for the 1D-CNN. AeroGuard gracefully replicates the earliest cycle to reach 30 rows. The warning is informational and predictions will still render.
