# AeroGuard — Live Demonstration Script & Operational Protocol

**Course:** AI2002 Artificial Intelligence (Fall 2026)  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Project:** AeroGuard: Cost-Aware Jet Engine Maintenance Planner  
**Group:** 10 (Section SE-A)  
**Presenters & Roster:**  
1. **Abdul Rafay Jamil (24i-3177)** — UI Architecture, Fleet Manager & Script Narrator (Lead)  
2. **Mohsin Khan (24i-3135)** — Deep Learning & Uncertainty Lead (1D-CNN, CQR, Risk Sensitivity)  
3. **Jaweria Abdul Hameed (24i-3025)** — Data Engineering & Tabular Benchmarks Lead (LightGBM, SHAP, Fleet & Metrics)  

**Allocated Demo Duration:** **6 to 8 minutes** (Target: **7 minutes 15 seconds**, leaving 3–5 minutes for viva Q&A).  

---

## 1. Pre-Demo Setup & Verification Checklist

> **MANDATORY RUBRIC RULE (Avoids -20% Deduction):** Per `Rubrics_SoftwareCategory.pdf` p. 2, **every group member (all 3 students: Jaweria, Mohsin, and Abdul Rafay) MUST bring their own laptop with AeroGuard set up and running in parallel** (`streamlit run app.py` active on all 3 machines simultaneously). Failure to run in parallel on each member's laptop incurs an automatic **20% deduction**.

Complete this checklist **15 minutes before** entering the examination room on **all 3 laptops**:

| Item | Step / Command | Target State / Expected Output | Checked? |
|:---:|---|---|:---:|
| **0. All 3 Laptops Parallel** | Run steps 1–3 on **all 3 members' laptops** | AeroGuard running live in parallel on Jaweria's, Mohsin's, and Rafay's laptops | [ ] |
| **1. Python Environment** | `.\.venv\Scripts\python.exe --version` | Python 3.12 within project virtual environment (`.venv`) with `requirements-dev.txt` | [ ] |
| **2. App Pre-Launch** | `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501` | Server active at `http://localhost:8501`; zero terminal tracebacks | [ ] |
| **3. Pre-Warming Cache** | Click through Tabs 1, 2, 3 once in the browser | Artifacts loaded into `@st.cache_resource` and `@st.cache_data`; instant tab switching | [ ] |
| **4. Display & Zoom** | Press `F11` in Chrome/Edge; set browser zoom to **100%** (or **90%** if 1080p display) | Clean widescreen view; sidebar fully visible without horizontal scroll | [ ] |
| **5. Default Controls** | Set Sidebar: Model tag = `FD001 – single condition (CNN)`, Cost ratio $R = 5.0$ | Live caption confirms: *"pessimistic estimate ($\tau^* = 0.167$)..."* | [ ] |
| **6. Offline Isolation** | Disconnect Wi-Fi or toggle Airplane Mode | App runs 100% locally with zero external API calls or network latency | [ ] |
| **7. Sample File Staging** | Check folder `data/sample/` in file explorer | Sample CSVs (`sample_healthy_engine.csv`, `sample_fleet_5_engines.csv`, etc.) ready | [ ] |
| **8. Fallback Slide Deck** | Open `slides/AeroGuard_Slides.pptx` minimized | Slides 14–19 ready as visual fallback in case of hardware anomaly | [ ] |

---

## 2. Failure Fallbacks & Redundancy Protocol

If an unexpected technical glitch occurs during the live demonstration, execute the corresponding contingency immediately without panic:

### Fallback A: Streamlit Cloud Unreachable / Network Timeout
- **Action:** Never rely on Streamlit Community Cloud during the viva. The primary demonstration is **strictly local** on the laptop (`http://localhost:8501`).
- **Speaking Script:** *"We are running our demonstration on our local deployment instance to ensure zero latency and full offline data privacy."*

### Fallback B: Port 8501 Conflict or Streamlit Process Crash
- **Action:** Open PowerShell, terminate stale Python instances, and relaunch on port 8502:
  ```powershell
  Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*streamlit*" } | Stop-Process
  .\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
  ```
- **Fallback URL:** Open `http://localhost:8502`. Relaunch takes under 5 seconds.

### Fallback C: Browser Freeze or WebGL Rendering Stalls
- **Action:** Press `Ctrl + Shift + R` (hard reload without cache). Caching decorators (`@st.cache_resource` and `@st.cache_data`) prevent model re-loading, restoring state within 1 second.

### Fallback D: Complete Machine / Operating System Freeze
- **Action:** Transition immediately to the pre-compiled slide deck (`slides/AeroGuard_Slides.pptx` on secondary device / USB):
  - **Slide 18:** Explainability (Tree SHAP & Permutation bar charts).
  - **Slide 19:** Full-resolution app screenshots of the Engine Inspector, Fleet Overview, and Policy Simulator captured during automated testing (`reports/screenshots/`).

---

## 3. Minute-by-Minute Live Demo Script (Total: 7 min 15 sec)

```
0:00 ───[ Abdul Rafay: Introduction & Problem Framing ]─── 1:15
1:15 ───[ Mohsin Khan: Engine Inspector & Risk Demo ]───── 3:45
3:45 ───[ Jaweria Hameed: Explainability & Fleet Ops ]──── 5:45
5:45 ───[ Team: Model Performance & Viva Handover ]─────── 7:15
```

---

### Act 1: Introduction, Problem Framing & Global Sidebar Controls
**Speaker:** **Abdul Rafay Jamil (24i-3177)**  
**Time:** **0:00 – 1:15** (Elapsed: 75 seconds)  
**Starting Screen:** Browser at `http://localhost:8501`, Tab 1 active, Sidebar visible.

#### Action 1.1: Welcome & Operational Dilemma (0:00 – 0:35)
- **UI Interaction:** Point mouse cursor at the AeroGuard title banner and the sidebar.
- **Spoken Script:**
  > *"Good morning, respected examiners. We are Group 10, presenting **AeroGuard**—our cost-aware decision support system for commercial aircraft turbofan maintenance.*  
  >  
  > *In commercial aviation, predictive maintenance faces a fundamental asymmetry: an in-service engine failure during flight is catastrophic, costing up to 20 times more than scheduled shop maintenance and risking human lives. Conversely, pulling an engine too early wastes thousands of cycles of expensive remaining life. Standard machine learning models predict symmetric conditional mean life, ignoring this cost asymmetry. AeroGuard bridges this gap: we combine a calibrated 1D-CNN with a Bayes-optimal risk parameter to output actionable maintenance decisions: `PULL NOW`, `PLAN SOON`, or `SAFE TO FLY`."*

#### Action 1.2: Global Sidebar & Risk Parameter $R$ (0:35 – 1:15)
- **UI Interaction:** Highlight the **Sidebar Controls** on the left:
  1. Hover over the **Model Artifact Selector** (`FD001 – single condition (CNN)`).
  2. Point to the **Maintenance Policy Risk Slider ($R$)** currently set at **$5.0$**.
  3. Point out the dynamic caption text updating underneath the slider.
- **Spoken Script:**
  > *"Everything in AeroGuard is driven by this sidebar. Here, the maintenance planner sets the operational cost ratio $R = C_{\text{over}} / C_{\text{under}}$, which defines how many times more costly a late failure is compared to early replacement.*  
  >  
  > *At our default setting of $R = 5.0$, AeroGuard automatically derives the Bayes-optimal decision quantile: $\tau^*(R) = 1 / (1 + R) = 0.167$. Notice the live feedback: AeroGuard plans with a pessimistic estimate that true RUL will exceed with approximately 83.3% probability. If the airline operates in an ultra-critical ETOPS flight corridor, the planner can slide $R$ up to 20; for non-critical cargo operations, $R$ can be lowered toward 1.*  
  >  
  > *I will now hand over to Mohsin to demonstrate single-engine degradation and uncertainty calibration in our Engine Inspector."*

---

### Act 2: Single-Engine Deep Dive & Risk Sensitivity in Engine Inspector
**Speaker:** **Mohsin Khan (24i-3135)**  
**Time:** **1:15 – 3:45** (Elapsed: 150 seconds)  
**Active Screen:** Tab 1: 🔧 **Engine Inspector**.

#### Action 2.1: Healthy Early-Life Trajectory — Engine 7 at Cycle 1 (1:15 – 1:55)
- **UI Interaction:**
  1. Under **Telemetry Data Source**, ensure radio button is on `Holdout run-to-failure engines`.
  2. In the **Engine ID** dropdown, select **`Engine 7`**.
  3. Scrub the **Operating Cycle** slider all the way to **Cycle 1**.
- **Expected Screen State:**
  - **Action Badge:** Large Green Banner displaying **`✅ SAFE TO FLY`**.
  - **Metric Cards:**
    - Median RUL ($q_{50}$): **135.1 cycles**
    - Calibrated 80% Interval: **[121.1, 154.3] cycles**
    - Decision RUL ($R=5.0$): **124.5 cycles**
    - Current Cycle: **Cycle 1**
- **Spoken Script:**
  > *"Thank you, Rafay. We are looking at Tab 1: the Engine Inspector. We have selected Engine 7 from our held-out run-to-failure fleet, currently at its very first flight cycle.*  
  >  
  > *Notice the prominent green action badge: **SAFE TO FLY**. Our 1D-CNN predicts a median RUL of 135.1 cycles. More importantly, notice our uncertainty quantification: using Conformalized Quantile Regression (CQR), AeroGuard outputs a calibrated 80% prediction interval of [121.1, 154.3] cycles.*  
  >  
  > *Because our risk slider is at $R = 5.0$, the decision engine computes a risk-adjusted Decision RUL of 124.5 cycles. Since this is well above our 40-cycle planning threshold, the engine is dispatched for revenue service with total operational confidence."*

#### Action 2.2: Active Degradation Alert — Engine 7 at Cycle 178 (1:55 – 2:35)
- **UI Interaction:** Scrub the **Operating Cycle** slider forward to **Cycle 178**.
- **Expected Screen State:**
  - **Action Badge:** Large Amber Banner displaying **`⚠️ PLAN SOON`**.
  - **Metric Cards:**
    - Median RUL ($q_{50}$): **57.3 cycles**
    - Calibrated 80% Interval: **[33.7, 89.1] cycles**
    - Decision RUL ($R=5.0$): **39.2 cycles**
    - Current Cycle: **Cycle 178**
- **Spoken Script:**
  > *"Now, watch what happens as the engine accumulates wear. I will scrub our flight cycle slider to Cycle 178.*  
  >  
  > *This demonstrates the core intellectual contribution of our project. Look closely at the numbers: the median predicted RUL is 57.3 cycles. A conventional regression system would say: '57 cycles is greater than 40—keep flying!'. But look at our 80% interval: the lower bound reaches down to 33.7 cycles. Because $R = 5.0$, our Bayes-optimal decision quantile $\tau^* = 0.167$ pulls the Decision RUL down to exactly **39.2 cycles**.*  
  >  
  > *Because 39.2 is below the 40-cycle threshold, the badge immediately flips to amber: **PLAN SOON**. The airline reliability planner receives an early alert to order spare turbine blades and schedule a shop bay before emergency grounding is required."*

#### Action 2.3: Terminal Overhaul & Ground Truth Tracking — Engine 7 at Cycle 259 (2:35 – 3:05)
- **UI Interaction:**
  1. Scrub the slider to the final cycle: **Cycle 259**.
  2. Toggle the checkbox: **"Show ground truth RUL"**.
- **Expected Screen State:**
  - **Action Badge:** Large Red Banner displaying **`🚨 PULL NOW`**.
  - **Metric Cards:**
    - Median RUL ($q_{50}$): **3.5 cycles**
    - Calibrated 80% Interval: **[0.0, 23.4] cycles**
    - Decision RUL ($R=5.0$): **0.0 cycles**
  - **Plotly Chart:** Green true RUL trajectory coincides tightly with the blue predicted curve down to zero.
- **Spoken Script:**
  > *"Finally, we advance to Cycle 259—the terminal cycle before failure. The badge flashes red: **PULL NOW**, with a Decision RUL of 0.0 cycles.*  
  >  
  > *I will now toggle the ground-truth overlay checkbox. You can see the green ground truth line tracking directly inside our blue calibrated prediction interval all the way down to failure. Our Softplus monotonic head ensures the interval never crosses, and our non-negative clipping guarantees RUL never produces nonsensical negative numbers."*

#### Action 2.4: Real-Time Risk Slider Sensitivity Demo (3:05 – 3:45)
- **UI Interaction:**
  1. Scrub back to **Cycle 178** on Engine 7.
  2. In the Sidebar, drag $R$ down to **$1.0$** ($\tau^* = 0.50$).
     - *Screen updates:* Decision RUL jumps to **57.3 cycles** $\implies$ Badge flips to **`SAFE TO FLY`**.
  3. Drag $R$ back to **$5.0$** ($\tau^* = 0.167$).
     - *Screen updates:* Decision RUL drops to **39.2 cycles** $\implies$ Badge flips to **`PLAN SOON`**.
  4. Switch source to `Official test fleet`, select **`Engine 40`** at final cycle (**Cycle 133**).
     - At $R = 5.0$: Decision RUL is **21.6 cycles** (`PLAN SOON`).
     - Drag $R$ up to **$20.0$** ($\tau^* = 0.048$): Decision RUL drops to **13.1 cycles** $\implies$ Badge flips to **`🚨 PULL NOW`**!
- **Spoken Script:**
  > *"To prove that our decision rule is truly dynamic and risk-sensitive, watch the badge as I adjust the risk slider $R$.*  
  >  
  > *On Engine 7 at cycle 178, if management adopts a risk-neutral policy ($R = 1.0$), the system relies purely on the median of 57.3 cycles and flips to green **SAFE TO FLY**. But if an engineer sets $R = 5.0$, it immediately shifts back to amber **PLAN SOON**.*  
  >  
  > *Even more dramatically, look at Test Fleet Engine 40 at cycle 133. Under standard $R = 5.0$, it is in **PLAN SOON** with 21.6 cycles. But if the engine is scheduled for an ultra-long-haul flight over the Pacific and we raise $R$ to 20, the Decision RUL plunges to 13.1 cycles, crossing our 15-cycle emergency threshold and flipping directly to red **PULL NOW**.*  
  >  
  > *I will now hand over to Jaweria to demonstrate feature explainability and fleet-wide prioritization."*

---

### Act 3: Explainability, Fleet Prioritization & Offline Benchmarks
**Speaker:** **Jaweria Abdul Hameed (24i-3025)**  
**Time:** **3:45 – 5:45** (Elapsed: 120 seconds)  
**Active Screen:** Tab 1 (scroll down to Explainability), then Tab 2: 🛫 **Fleet Overview**, then Tab 3: 📊 **Model Performance**.

#### Action 3.1: Sensor Explainability & Physics Consensus (3:45 – 4:25)
- **UI Interaction:** In Tab 1, scroll down below the RUL chart to the **Feature Attribution & Explanations Panel**.
- **Expected Screen State:**
  - **Plain-Language Summary:** Text explaining degradation drivers.
  - **LightGBM SHAP Top-5 Table:** Sensor 4 ($T_{24}$) and Sensor 11 ($T_{48}$) top contributors.
  - **1D-CNN Channel Occlusion Bar Chart:** Horizontal bars highlighting cycle impact per channel.
- **Spoken Script:**
  > *"Thank you, Mohsin. In aviation maintenance, an algorithm cannot be a black box; maintenance chiefs must understand why an engine is flagged.*  
  >  
  > *Here in our explainability panel, we combine two complementary methods: Tree SHAP on our LightGBM model, and Channel Occlusion sensitivity on our 1D-CNN.*  
  >  
  > *Notice the strong physical consensus: both models independently identify **Sensor 4 (LPT outlet temperature)** and **Sensor 11 (HPC outlet temperature)** as the primary wear indicators. Thermodynamically, as high-pressure compressor blades erode, internal gas temperatures rise to maintain thrust. AeroGuard detects this thermal signature over our 30-cycle observation window."*

#### Action 3.2: Fleet Overview & Sub-Second Maintenance Prioritization (4:25 – 5:05)
- **UI Interaction:**
  1. Click Tab 2: 🛫 **Fleet Overview**.
  2. Select Data Source: `Official test fleet` ($N=100$ engines). Ensure $R = 5.0$.
  3. Point out the Fleet Metric Cards: **19 PULL NOW**, **12 PLAN SOON**, **69 SAFE TO FLY**.
  4. In the Sidebar, slide $R$ to **$1.0$**.
     - *Screen updates instantly:* **10 PULL NOW**, **14 PLAN SOON**, **76 SAFE TO FLY**.
  5. Slide $R$ to **$20.0$**.
     - *Screen updates instantly:* **24 PULL NOW**, **15 PLAN SOON**, **61 SAFE TO FLY**.
  6. Return $R$ to **$5.0$**; click the `Download maintenance plan (CSV)` button.
- **Expected Screen State:**
  - Distribution histogram showing color-coded counts in 5-cycle bins.
  - Interactive table ranked from lowest Decision RUL (most urgent) to highest.
  - Download trigger initiates maintenance plan CSV export.
- **Spoken Script:**
  > *"Now we zoom out from a single engine to the entire airline fleet in Tab 2: Fleet Overview.*  
  >  
  > *Here we see all 100 aircraft engines in the NASA test fleet. At $R = 5.0$, AeroGuard immediately flags 19 engines requiring emergency pulling, 12 engines needing maintenance planning, and 69 healthy engines.*  
  >  
  > *Watch the response speed: when I slide $R$ to 1.0, the fleet recalculates in under 0.6 seconds to 10 PULL NOW and 76 SAFE TO FLY. When I slide $R$ to 20, it instantly expands to 24 PULL NOW engines. Because our quantile predictions are cached in memory, re-evaluating the decision rule across the entire fleet requires zero neural re-computation.*  
  >  
  > *The planner can click this download button to immediately export an ERP-ready CSV schedule containing exact engine rankings, calibrated intervals, and recommended shop dates."*

#### Action 3.3: Model Benchmarks & 0.0% Critical-Miss Rate (5:05 – 5:45)
- **UI Interaction:** Click Tab 3: 📊 **Model Performance**.
- **Expected Screen State:**
  - **Section 1 Comparison Table:** M0 Mean ($41.91$), M1 Ridge ($16.20$), M2 LightGBM ($13.30$), M3 1D-CNN ($17.32$).
  - **Section 3 Decision Quality Card:** Accuracy $86.0\%$, Critical-Miss Rate **$0.0\%$**.
  - **Section 5 Cross-Condition Section:** Zero-shot RMSE ($47.41$) vs. Regime-aware RMSE ($16.96$).
- **Spoken Script:**
  > *"Tab 3 presents our rigorous offline empirical validation, loaded dynamically from our experimental JSON files.*  
  >  
  > *Looking at our benchmark ladder: our 1D-CNN achieves a test RMSE of 17.32, drastically outperforming the Mean baseline of 41.91 and beating linear Ridge at 16.20. While LightGBM achieved a lower RMSE of 13.30 on tabular features, LightGBM suffered from an unacceptable 62% late rate. Our 1D-CNN achieved a far safer late rate of 44%.*  
  >  
  > *Most importantly for aviation safety: look at Section 3. Across all 100 test engines and all risk settings, AeroGuard achieved a **0.0% Critical-Miss Rate**—not a single engine near failure was ever misclassified as SAFE TO FLY.*  
  >  
  > *Finally, in Section 5: when tested across 6 flight conditions in FD002, our unsupervised K-Means regime clustering rescued test RMSE from a zero-shot crash of 47.41 down to 16.96 cycles."*

---

### Act 4: System Architecture, Airworthiness Disclaimer & Viva Handover
**Speaker:** **All Team Members / Abdul Rafay Jamil (24i-3177)**  
**Time:** **5:45 – 7:15** (Elapsed: 90 seconds)  
**Active Screen:** Tab 4: ℹ️ **How It Works**.

#### Action 4.1: Code Quality & Architectural Integrity (5:45 – 6:30)
- **UI Interaction:** Click Tab 4: ℹ️ **How It Works**. Scroll to the **10-Stage Pipeline Architecture Diagram**.
- **Spoken Script (Rafay):**
  > *"To ensure software engineering rigor, AeroGuard is packaged as a modular, production-ready Python library with 253 automated pytest test cases covering mathematical invariants, data splits, and UI edge cases—all passing cleanly with zero ruff lint warnings.*  
  >  
  > *Here in Tab 4, examiners can inspect our complete 10-stage architecture diagram, our LaTeX mathematical derivations, and our student contributions."*

#### Action 4.2: Ethics, Safety & Regulatory Airworthiness (6:30 – 7:00)
- **Spoken Script (Mohsin):**
  > *"We conclude with an essential statement on AI ethics and aviation safety: AeroGuard is certified strictly as an advisory Decision Support System trained on simulated NASA C-MAPSS telemetry. In compliance with FAA and EASA regulations, all final maintenance authorizations must remain the prerogative of licensed human maintenance engineers. Our software empowers human experts with calibrated uncertainty; it never overrides them."*

#### Action 4.3: Examiner Handover (7:00 – 7:15)
- **Spoken Script (Jaweria & Team):**
  > *"Respected examiners, thank you for your time. The live dashboard is active and running in front of you. We invite you to test any engine, inspect any sensor channel, or examine any module of our codebase. We are ready for your questions."*

---

## 4. Quick-Reference Presenter Cheatsheet (Keep Beside Laptop)

| Key Interaction / Check | Target Value / Action | Screen Confirmation |
|---|---|---|
| **Holdout Engine 7 @ Cycle 1** | $R=5.0 \implies \text{Decision RUL} = 124.5\text{ cyc}$ | Green Badge: `✅ SAFE TO FLY` |
| **Holdout Engine 7 @ Cycle 178** | $R=5.0 \implies \text{Decision RUL} = 39.2\text{ cyc}$ | Amber Badge: `⚠️ PLAN SOON` |
| **Holdout Engine 7 @ Cycle 259** | $R=5.0 \implies \text{Decision RUL} = 0.0\text{ cyc}$ | Red Badge: `🚨 PULL NOW` |
| **Sensitivity: Engine 7 @ 178** | Drag $R$ from $5.0 \to 1.0$ | Flips from `PLAN SOON` $\to$ `SAFE TO FLY` |
| **Sensitivity: Test Engine 40** | Cycle 133, drag $R$ from $5.0 \to 20.0$ | Flips from `PLAN SOON` ($21.6$) $\to$ `PULL NOW` ($13.1$) |
| **Sensitivity: Test Engine 3** | Cycle 126, drag $R$ from $5.0 \to 20.0$ | Flips from `SAFE TO FLY` ($43.1$) $\to$ `PLAN SOON` ($27.7$) |
| **Fleet Overview (100 engines)** | $R=5.0$ fleet counts | 19 PULL NOW, 12 PLAN SOON, 69 SAFE TO FLY |
| **Fleet Sensitivity ($R=1.0$)** | $R=1.0$ fleet counts | 10 PULL NOW, 14 PLAN SOON, 76 SAFE TO FLY |
| **Fleet Sensitivity ($R=20.0$)** | $R=20.0$ fleet counts | 24 PULL NOW, 15 PLAN SOON, 61 SAFE TO FLY |
| **Model Comparison Metrics** | Test RMSE / NASA Score | CNN: $17.32$ / $493.1$ · LGBM: $13.30$ / $277.8$ · Ridge: $16.20$ · Mean: $41.91$ |
| **Conformal Calibration** | CQR Coverage / Mean Width | Raw CNN: $82.0\%$ ($46.0\text{ cyc}$) $\to$ Calibrated CQR: **$86.0\%$** ($49.2\text{ cyc}$) |
| **Safety Invariant** | Critical-Miss Rate | **$0.0\%$** across all test engines and all $R \in \{1, 5, 20\}$ |
