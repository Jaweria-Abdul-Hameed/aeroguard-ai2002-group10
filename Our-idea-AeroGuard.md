# **AeroGuard: Cost-Aware Engine Maintenance Planner**

**One-line idea:** A machine-learning application that predicts how many flights a jet engine has left (Remaining Useful Life - RUL), provides a calibrated prediction range, and informs a maintenance planner whether to **PULL NOW, PLAN SOON, or KEEP FLYING** based on asymmetric cost penalties (where a late repair is far more dangerous and expensive than an early one).

Course: AI2002 Artificial Intelligence, Fall 2026 | Software-Based AI Semester Project | Group of 2-3

**Sheet pitch:** "AeroGuard: cost-aware pull-or-fly maintenance decisions for jet engines (NASA C-MAPSS, 1D-CNN + LightGBM, prediction ranges, Streamlit planner)."

---

## **1. The Problem (in Simple Words)**

An airline operates a fleet of jet engines. Each engine degrades gradually with every flight cycle. Onboard sensors record telemetry data during every flight (temperatures, pressures, fan speeds, bleed pressures). A maintenance planner must answer one critical question:

> **"Should this engine be pulled for workshop maintenance NOW, or is it safe to fly more missions?"**

* **Early Prediction (Conservative):** The model predicts failure sooner than it actually occurs. The engine is serviced slightly early, resulting in a minor loss of remaining component life.
* **Late Prediction (Catastrophic):** The model predicts the engine is safe to fly when it is actually near failure. The engine fails in service, causing flight cancellations, severe unscheduled maintenance costs, or catastrophic in-flight hazards.

**Late predictions are significantly worse than early ones.** Standard ML models minimize symmetric error (treating a 5-flight late error identically to a 5-flight early error). AeroGuard introduces **cost-aware, asymmetric decision-making**: the model produces a calibrated prediction interval, and the planner can adjust how heavily "late" errors are penalized relative to "early" ones.

* **Honest Note on Data:** The data is generated from NASA's C-MAPSS turbofan engine simulation tool. It is not proprietary commercial airline data. This is explicitly stated and justified in the project report.
* **Compliance:** The problem is specific, measurable, addresses a verified real-world stakeholder (airline fleet maintenance planner), and avoids generic buzzwords.

---

## **2. Project Scope, Team & Objectives**

* **Nature:** Software-based AI application (no hardware components required).
* **Team Size:** Group of 2-3 members.
* **Core Function:** Supervised sequence regression and uncertainty estimation deployed via an interactive web interface.

### **Core Objectives**
1. **Predict RUL:** Estimate Remaining Useful Life (flights left) from a rolling 30-flight window of multivariate sensor telemetry.
2. **Prediction Intervals:** Output a calibrated uncertainty range (e.g., "18 to 36 flights left") rather than a brittle single point estimate.
3. **Cost-Aware Decision Logic:** Allow the maintenance planner to adjust penalty weighting (Late Cost vs. Early Cost) in real time to shift operational decision thresholds.
4. **Stress Testing Across Conditions:** Evaluate model robustness on unseen operating conditions (FD001 vs. FD002/FD004).
5. **Interactive Streamlit Application:** Deliver an intuitive planner dashboard featuring operational badges (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`), fleet prioritization, and sensor degradation plots.

---

## **3. Problem Definition Table**

| **Item** | **Specification** |
|---|---|
| **Primary User** | Airline maintenance engineer / fleet reliability planner |
| **Input Data** | Rolling 30-flight window of 21 sensor channels + 3 operational settings per engine |
| **Core AI Models** | 1D-CNN with multi-quantile pinball loss (primary); LightGBM with rolling statistics (benchmark) |
| **Output** | Expected RUL (flights left), safe prediction interval $[RUL_{\text{low}}, RUL_{\text{high}}]$, and operational status |
| **Decision Supported** | Ground engine immediately (`PULL NOW`), schedule during upcoming turnaround (`PLAN SOON`), or authorize continued flight (`SAFE TO FLY`) |
| **Expected Impact** | Minimizes high-risk late failures while controlling premature maintenance costs |

---

## **4. Why This Model Architecture Fits the Problem**

* **Why a 1D-CNN (Primary Model)?**
  * Turbofan degradation is a dynamic, multivariate temporal process: thermal creep, pressure drop, and rotational wear develop over multiple consecutive flight cycles.
  * A 1-Dimensional Convolutional Neural Network (1D-CNN) slides temporal kernels over the 30-flight sequence across all sensor channels simultaneously, automatically extracting trend shapes (e.g., temperature slopes, pressure variance changes) without fragile manual feature engineering.
* **Why LightGBM (Tabular Benchmark)?**
  * Gradient-boosted decision trees represent the gold standard for structured tabular data.
  * We extract domain-specific rolling summary statistics (rolling mean, rolling standard deviation, and linear slope over the 30-flight window). Comparing the 1D-CNN against LightGBM provides a rigorous, honest baseline to verify whether deep representation learning genuinely adds value.
* **Why Not Standard Mean Squared Error (MSE)?**
  * MSE assumes errors are symmetric. In aviation maintenance, an over-prediction (underestimating risk) can be catastrophic. We formulate our training objective using pinball/quantile loss to output lower and upper uncertainty bounds.

---

## **5. Dataset Specification**

**Primary Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) Turbofan Engine Degradation Simulation Dataset.

### **Subsets Overview**
| **Subset** | **Operating Conditions** | **Fault Modes** | **Train Engines** | **Test Engines** | **Primary Purpose** |
|---|---|---|---|---|---|
| **FD001** | 1 (Sea Level) | 1 (HPC Degradation) | 100 | 100 | Baseline model training & initial benchmark |
| **FD002** | 6 (Variable flight regimes) | 1 (HPC Degradation) | 260 | 259 | Cross-condition stress testing |
| **FD003** | 1 (Sea Level) | 2 (HPC + Fan) | 100 | 100 | Multi-fault validation |
| **FD004** | 6 (Variable flight regimes) | 2 (HPC + Fan) | 249 | 248 | Complex real-world generalization test |

### **Data Structure**
Each record contains 26 space-separated columns (no headers in raw text files):
* Column 1: `Engine_ID` (Unit number)
* Column 2: `Cycle` (Flight count / time in cycles)
* Columns 3–5: `Setting_1`, `Setting_2`, `Setting_3` (Altitude, Mach number, Throttle resolver angle)
* Columns 6–26: `Sensor_1` to `Sensor_21` (Temperatures, pressures, spool speeds, bleed ratios)

### **Verified Dataset Repositories**
* NASA Open Data Portal: `catalog-old.data.gov/dataset/cmapss-jet-engine-simulated-data`
* Kaggle Repository: `kaggle.com/datasets/behrad3d/nasa-cmaps`
* Official Benchmark Mirror: `github.com/edwardzjl/CMAPSSData`

### **Data Preprocessing Pipeline**
1. **Target Formulation (Piecewise Linear RUL):**
   * Raw $RUL = (\text{Max Cycle for Engine}) - (\text{Current Cycle})$.
   * **Capping at 125 Cycles:** Turbofan engines show negligible initial wear during early life cycles. Following standard literature, RUL is capped at an upper threshold of 125 cycles ($RUL = \min(RUL, 125)$) so the model focuses gradient updates on active degradation patterns rather than distinguishing healthy engines.
2. **Sensor Filtering (Dead Sensor Elimination):**
   * Sensors exhibiting zero variance ($std < 10^{-5}$) across all engines are pruned. For FD001, sensors `1, 5, 6, 10, 16, 18, 19` are constant and discarded. For FD002/FD004, variance is computed dynamically on the training split to preserve valid multi-condition signals.
3. **Strict Normalization (Zero Data Leakage):**
   * Scalers (`MinMaxScaler` or `StandardScaler`) are fit exclusively on the training engine partition. Test and validation data are transformed using training parameters.
4. **Sliding Window Generation:**
   * Sequence length = 30 flight cycles. Input tensor shape: `(Batch_Size, 30, Features)`.
   * **Boundary Padding:** If an engine sequence has fewer than 30 cycles (e.g., during early test cycles), the earliest available cycle is repeated at the start of the window (replicate padding) to maintain valid tensor dimensions without zero-bias distortion.

---

## **6. AI Model Pipeline & Cost-Aware Decision Logic**

```
+-------------------------------------------------------------+
|                 Raw NASA C-MAPSS Telemetry                  |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|   Preprocessing: Prune Zero-Var Sensors, Normalization,    |
|       Piecewise Target Capping (125), 30-Cycle Windows      |
+-------------------------------------------------------------+
                              |
              +---------------+---------------+
              |                               |
              v                               v
+-----------------------------+ +-----------------------------+
|    Tabular Feature Eng.     | |      Raw 30-Cycle Tensor    |
| (Rolling Mean, Std, Slope)  | |        (Batch, 30, F)       |
+-----------------------------+ +-----------------------------+
              |                               |
              v                               v
+-----------------------------+ +-----------------------------+
|      LightGBM Benchmark     | |      1D-CNN Core Model      |
|  (Point Estimate Baseline)  | |  (Multi-Quantile Pinball)   |
+-----------------------------+ +-----------------------------+
                                              |
                                              v
                              +-------------------------------+
                              | Multi-Quantile Predictions:   |
                              | q_10 (Cautious / Low bound)   |
                              | q_50 (Median / Expected RUL)  |
                              | q_90 (Optimistic / High bound)|
                              +-------------------------------+
                                              |
                                              v
                              +-------------------------------+
                              |    Interactive Cost Slider    |
                              |   Penalty Ratio R = Late/Early|
                              |  RUL_decision = q_50 - w(q_50-q_10)
                              +-------------------------------+
                                              |
                                              v
                              +-------------------------------+
                              | Streamlit Decision Badges:    |
                              | <= 15: PULL NOW   (Red)       |
                              | 16-40: PLAN SOON  (Yellow)    |
                              |  > 40: SAFE TO FLY (Green)    |
                              +-------------------------------+
```

### **1. Dumb Baseline**
Predicts the static mean/median RUL of the training set for every engine. Establishes the absolute performance floor.

### **2. Benchmark: LightGBM Regressor**
Trained on aggregated summary features derived from the 30-cycle window (mean, standard deviation, and first-order linear trend per sensor). Serves as the performance hurdle for the deep neural network.

### **3. Core Model: Multi-Quantile 1D-CNN**
* **Network Backbone:**
  * Layer 1: Conv1D (Filters: 32, Kernel: 3, Padding: 'same') $\rightarrow$ BatchNorm $\rightarrow$ ReLU $\rightarrow$ Dropout(0.2)
  * Layer 2: Conv1D (Filters: 64, Kernel: 3, Padding: 'same') $\rightarrow$ BatchNorm $\rightarrow$ ReLU $\rightarrow$ MaxPool1D(2)
  * Layer 3: Conv1D (Filters: 128, Kernel: 3) $\rightarrow$ GlobalAveragePooling1D
  * Dense Output Head: Fully connected layer outputting 3 heads simultaneously:
    * $q_{0.10}$: 10th percentile (conservative lower bound)
    * $q_{0.50}$: 50th percentile (median prediction)
    * $q_{0.90}$: 90th percentile (optimistic upper bound)
* **Multi-Quantile Pinball Loss Formulation:**
  For any quantile $\tau \in (0, 1)$, the pinball loss between ground truth $y$ and prediction $\hat{y}$ is:
  $$\mathcal{L}_{\tau}(y, \hat{y}) = \max\Big(\tau(y - \hat{y}), (\tau - 1)(y - \hat{y})\Big)$$
  The total training loss minimizes:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{0.10}(y, \hat{y}_{10}) + \mathcal{L}_{0.50}(y, \hat{y}_{50}) + \mathcal{L}_{0.90}(y, \hat{y}_{90})$$

### **4. Real-Time Cost Slider (Zero Retraining)**
* In Streamlit, the maintenance planner adjusts the penalty ratio slider:
  $$R = \frac{\text{Late Cost}}{\text{Early Cost}} \in [1, 20]$$
* Rather than retraining the neural network, the app maps $R$ to a risk weighting parameter:
  $$w = \frac{R - 1}{R + 1} \quad (0 \le w < 1)$$
* The operational decision metric ($RUL_{\text{decision}}$) is computed instantaneously:
  $$RUL_{\text{decision}} = \hat{y}_{50} - w \cdot (\hat{y}_{50} - \hat{y}_{10})$$
  * When $R = 1$ (symmetric cost): $w = 0 \implies RUL_{\text{decision}} = \hat{y}_{50}$ (standard median).
  * When $R \gg 1$ (late failure is critical): $w \to 1 \implies RUL_{\text{decision}} \to \hat{y}_{10}$ (cautious lower bound).
* **Operational Action Rules:**
  * $RUL_{\text{decision}} \le 15$ cycles $\implies$ **`PULL NOW`** (Red)
  * $15 < RUL_{\text{decision}} \le 40$ cycles $\implies$ **`PLAN SOON`** (Yellow)
  * $RUL_{\text{decision}} > 40$ cycles $\implies$ **`SAFE TO FLY`** (Green)

### **5. Safety Margin & Range Coverage Validation**
On the held-out validation engines (20% of training units), we verify that the empirical coverage of $[\hat{y}_{10}, \hat{y}_{90}]$ contains the true remaining life $\ge 80\%$ of the time. If coverage underperforms due to noise, an empirical conformal residual scalar $s$ is calculated:
$$\text{Interval} = [\hat{y}_{10} - s, \hat{y}_{90} + s]$$

---

## **7. Rigorous Evaluation Protocol**

### **Anti-Data-Leakage Rules**
* **Split Exclusively by Engine ID:** All cycles of any individual engine must reside entirely in either Train, Validation, or Test splits. Cross-engine row splitting is strictly prohibited.
* **Normalization Parameters:** Means, standard deviations, and min/max values are computed strictly from the training partition.

### **Evaluation Metrics**
1. **RMSE & MAE:** Measures standard symmetric deviation across all predictions.
2. **NASA Asymmetric Scoring Metric:**
   Official C-MAPSS benchmark penalty function. Let error $d_i = \hat{y}_i - y_i$ (predicted RUL minus true RUL):
   $$s_i = \begin{cases} \exp\left(-\frac{d_i}{13}\right) - 1 & \text{if } d_i < 0 \quad (\text{Early prediction, minor penalty}) \\ \exp\left(\frac{d_i}{10}\right) - 1 & \text{if } d_i \ge 0 \quad (\text{Late prediction, severe penalty}) \end{cases}$$
   $$\text{Total NASA Score} = \sum_{i=1}^{N} s_i$$
   *Late errors are penalized exponentially harder because $10 < 13$.*
3. **Late Prediction Rate (%):**
   $$\text{Late Rate} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(d_i > 0) \times 100\%$$
   The primary objective of the cost-aware model is to drive this metric as close to 0% as possible under high risk settings.
4. **Interval Coverage Probability (ICP):**
   Percentage of test observations where $y_{\text{true}} \in [\hat{y}_{10}, \hat{y}_{90}]$.

### **Stress Tests & Interpretability**
* **Cross-Condition Transfer ("The Hardest Test"):**
  * Train model on FD001 (single condition).
  * Evaluate zero-shot on FD002 and FD004 (six flight conditions).
  * Document the degradation in performance and demonstrate how the conservative bound ($\hat{y}_{10}$) guards against catastrophic over-estimations even under severe domain shift.
* **Model Explainability (SHAP):**
  * Use SHAP (`TreeExplainer`) on the LightGBM model to identify top degradation indicators (e.g., Total Temperature at LPT Outlet `T50`, Static Pressure at HPC Outlet `Ps30`).
  * Verify that neural network attributions correlate with known thermodynamic engine wear signatures.

---

## **8. Streamlit Application Design**

The application must be a clean, production-ready interactive dashboard consisting of two focused tabs:

### **Tab 1: Single Engine Diagnostic Inspector**
* **Controls:**
  * Engine Selector (dropdown of test engines or upload custom sequence CSV).
  * Flight Cycle Slider: Scrub across engine lifetime (e.g., inspect cycle 80 vs. cycle 160).
  * Cost Penalty Slider: Adjust late-penalty multiplier ($1\times$ to $20\times$).
* **Visual Display:**
  * **Top Banner:** High-visibility decision badge (`PULL NOW` / `PLAN SOON` / `SAFE TO FLY`).
  * **Metrics Cards:** Predicted RUL (Median), Cautious Lower Bound ($q_{10}$), Optimistic Upper Bound ($q_{90}$), Current Operating Cycle.
  * **Interactive Line Charts (Plotly):** Sensor degradation trajectories over time with historical normal thresholds.
  * **Model Explanation Panel:** Top contributing sensors indicating why the current risk level was assigned.

### **Tab 2: Fleet-Wide Risk Overview**
* Summary table of all engines in the test fleet sorted by operational urgency ($RUL_{\text{decision}}$ ascending).
* Color-coded rows allowing fleet coordinators to prioritize hangar maintenance schedules in a single glance.

---

## **9. Mandatory Course Deliverables Checklist**

| **Deliverable** | **Content Requirement** | **Status** |
|---|---|---|
| **Source Code** | Clean, commented, PEP8-compliant repository containing preprocessing, model training scripts, evaluation notebooks, and `app.py`. | Planned |
| **Project Report** | Problem justification, dataset documentation, mathematical methodology, pipeline diagram, test results, limitations, and conclusion. | Planned |
| **Working Demo** | Live interactive Streamlit application displaying real-time predictions, range estimation, and responsive cost slider. | Planned |
| **Presentation Slides** | Slide deck covering real-world motivation, 1D-CNN vs. LightGBM architecture, NASA score evaluation, and viva defense topics. | Planned |
| **Evaluation Evidence**| Detailed tables reporting RMSE, NASA score, Late Rate (%), and coverage intervals across FD001 and cross-condition tests. | Planned |

---

## **10. Project Milestones & Timeline**

| **Target Date** | **Deliverables & Actions** |
|---|---|
| **11 Oct 2026** | Group registration and project topic reservation on official course sheet. |
| **12–18 Oct 2026** | Ingest NASA C-MAPSS dataset, verify column definitions, implement 30-cycle windowing, and establish dumb baseline. |
| **19–25 Oct 2026** | Build LightGBM benchmark, compute rolling statistics, implement NASA scoring function, and submit Dataset + Model checkpoint. |
| **26 Oct – 08 Nov 2026** | Implement PyTorch 1D-CNN architecture with multi-quantile pinball loss. Validate convergence. |
| **09–15 Nov 2026** | Implement cost slider decision rule and compute empirical prediction interval coverage on validation split. |
| **16–22 Nov 2026** | Conduct cross-condition evaluation (FD001 $\rightarrow$ FD002/FD004) and run SHAP interpretability analysis. |
| **23–29 Nov 2026** | Build and test Streamlit dashboard (`app.py`) with single-engine diagnostics and fleet table. |
| **30 Nov – 02 Dec 2026** | Final code freeze; generate final figures, pipeline diagrams, and compile project report and slides. |
| **03–05 Dec 2026** | Rehearse live demonstration and conduct team mock viva examinations. |
| **06 Dec 2026** | Final submission: packaged ZIP archive submitted to Google Classroom (GCR). |
| **07–09 Dec 2026** | Final project presentation and live demonstration defense. |

---

## **11. Team Role Allocation**

* **Member 1 (Data Engineering & Tabular Benchmarking):**
  * Dataset download, cleaning, zero-leakage scaling, and rolling window generator.
  * LightGBM feature engineering (mean, std, slope) and SHAP feature importance analysis.
* **Member 2 (Deep Learning & Uncertainty Estimation):**
  * PyTorch 1D-CNN architecture, multi-quantile pinball loss implementation, and model training.
  * Prediction interval calibration, NASA scoring evaluation, and cross-condition stress testing.
* **Member 3 (Deployment & Documentation - or Shared by 1 & 2):**
  * Streamlit application development (`app.py`), UI layout, Plotly visual charts, and model inference integration.
  * Project report compilation, pipeline diagram formatting, and presentation slide deck.

*Note: All group members must understand and be prepared to defend all aspects of the pipeline during the oral examination.*

---

## **12. Risk Management & Fallback Plan**

| **Identified Risk** | **Probability / Impact** | **Mitigation / Fallback Strategy** |
|---|---|---|
| **1D-CNN does not beat LightGBM** | Medium / Low | Document results transparently. An honest comparison showing gradient boosting matching or outperforming deep learning with proper feature engineering is a scientifically valid finding. |
| **Cross-condition test fails severely** | High / Low | Expected due to thermodynamic domain shift across altitudes. Report the degradation, analyze why features shifted, and retrain on combined FD001+FD002 to show adaptation. |
| **Local GPU hardware unavailable** | Low / Medium | C-MAPSS is compact. Train 1D-CNN on Google Colab free T4 GPU tier or locally on CPU with batch size 64. |
| **Multi-quantile training unstable** | Low / Medium | Fall back to training single-output MSE 1D-CNN and compute prediction intervals via empirical split-conformal residuals. |

---

## **13. Viva & Technical Defense Questions to Prepare**

1. **Why is the NASA asymmetric score preferable to RMSE for turbofan maintenance?**
   * *Answer:* RMSE penalizes over-predictions and under-predictions symmetrically. An over-prediction in aviation maintenance means flying an engine past its fatigue limit (catastrophic failure), whereas an under-prediction merely triggers early scheduled maintenance.
2. **Why use a 1D-CNN instead of an LSTM or GRU?**
   * *Answer:* 1D-CNNs train significantly faster through parallel convolution over the 30-cycle window, are less susceptible to vanishing gradients, and excel at extracting local temporal deterioration patterns across multiple sensor channels simultaneously.
3. **What is the mathematical justification for capping RUL at 125 cycles?**
   * *Answer:* Turbofan health indicators remain virtually unchanged during the initial 60–70% of an engine's operating life. Capping RUL at 125 cycles prevents the regression model from fitting spurious noise in healthy engines, allowing gradients to focus entirely on the degradation slope.
4. **Why must data splitting be conducted by engine ID rather than by random cycle rows?**
   * *Answer:* Splitting by row causes severe temporal data leakage, as adjacent flight cycles of the same engine would appear in both train and test partitions, resulting in artificially inflated test accuracy that collapses in real-world deployment.
5. **How does the cost slider work in Streamlit without retraining the neural network?**
   * *Answer:* The model predicts fixed quantile heads ($q_{10}, q_{50}, q_{90}$) simultaneously during training. The cost slider dynamically alters the operational risk weighting ($w$), shifting the decision threshold along the precomputed uncertainty distribution in real time.
6. **What does cross-condition testing (FD001 to FD002) reveal about domain adaptation?**
   * *Answer:* FD001 operates at sea level, while FD002 incorporates six distinct flight regimes (altitude and speed variations). Testing FD001 models on FD002 without condition normalization causes severe distribution shift, demonstrating why operational settings must be accounted for in industrial ML systems.
