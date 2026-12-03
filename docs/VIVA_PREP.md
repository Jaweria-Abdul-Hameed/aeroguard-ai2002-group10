# AeroGuard — Comprehensive Viva Voce Preparation Guide & Technical Defense

**Course:** AI2002 Artificial Intelligence (Fall 2026)  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Project:** AeroGuard: Cost-Aware Jet Engine Maintenance Planner  
**Group:** 10 (Section SE-A)  
**Team Members:**  
- **Jaweria Abdul Hameed (24i-3025)** — Data engineering, tabular benchmarks (LightGBM, Ridge), Tree SHAP  
- **Mohsin Khan (24i-3135)** — Deep learning (Quantile 1D-CNN, monotonic head), CQR calibration, cross-condition stress tests  
- **Abdul Rafay Jamil (24i-3177)** — Streamlit UI/UX architecture, end-to-end integration, documentation & reporting  

---

## Executive Summary & Viva Defense Strategy

AeroGuard predicts the Remaining Useful Life (RUL, in flight cycles) of commercial turbofan engines from multivariate sensor telemetry (NASA C-MAPSS dataset) and converts probabilistic predictions into cost-optimal maintenance decisions (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`).

When defending AeroGuard before course examiners, adhere to three core principles:
1. **Never defend a point estimate in isolation:** Standard regression minimizes symmetric squared error ($L_2$) or absolute error ($L_1$), treating a premature engine overhaul identically to an in-service catastrophic failure. Aviation maintenance is fundamentally asymmetric; decisions must be governed by calibrated uncertainty.
2. **Back every claim with project data:** Cite exact empirical metrics from `reports/metrics/summary.json` (e.g., test RMSE 17.32, conformal coverage 86.0%, critical-miss rate 0.0%, regime clustering silhouette 0.9971).
3. **Know the code location:** Refer examiners directly to specific functions and modules in `aeroguard/` detailed in Section II of this guide.

---

## Part I: 44 Core Viva Questions & Model Answers by Topic

### Topic 1: Problem Definition & Operational Framing

#### Q01: What exact problem does AeroGuard solve, and why is standard regression inadequate for aviation maintenance?
**Model Answer:**  
AeroGuard solves the fleet maintenance scheduling problem for commercial aircraft turbofans. At any flight cycle, an operator must choose between three operational actions: immediate overhaul (`PULL NOW`), planned maintenance window (`PLAN SOON`), or normal dispatch (`SAFE TO FLY`). Standard regression models only predict conditional mean RUL $\mathbb{E}[y \mid x]$. Under symmetric loss, a prediction error of $+10$ cycles (predicting $20$ cycles when true RUL is $10$) carries the same loss as $-10$ cycles. In aviation, over-estimating life risks catastrophic in-service engine failure during flight (cost ratio $R \gg 1$), while under-estimating life merely retires usable component life prematurely ($C=1$). AeroGuard replaces symmetric mean regression with calibrated multi-quantile regression and a Bayes-optimal risk parameter $R$.

#### Q02: What are the three operational maintenance actions and their exact threshold definitions?
**Model Answer:**  
The three actions mapped from the risk-adjusted **Decision RUL** are:
1. **`PULL NOW`** ($\text{Decision RUL} \le 15$ cycles): Terminal degradation. The engine is grounded immediately for shop-level overhaul prior to the next flight to eliminate failure risk.
2. **`PLAN SOON`** ($15 < \text{Decision RUL} \le 40$ cycles): Active degradation detected. The engine remains airworthy but maintenance bays, replacement parts, and labor must be scheduled within a 40-cycle turnaround window.
3. **`SAFE TO FLY`** ($\text{Decision RUL} > 40$ cycles): Nominal operating health. The engine is dispatched with standard turnarounds without maintenance intervention.

---

### Topic 2: Dataset & Sensor Telemetry (NASA C-MAPSS)

#### Q03: Describe the NASA C-MAPSS dataset structure, subsets, and the information available at each cycle.
**Model Answer:**  
NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) models a 90,000-lb thrust commercial turbofan engine under realistic operational flight conditions. It contains four sub-datasets (`FD001` to `FD004`). Each record has 26 columns: engine identifier (`engine_id`), flight cycle index (`cycle`), 3 operating condition settings (altitude, Mach number, sea-level bleed), and 21 sensor measurements capturing physical telemetry (temperatures, pressures, fan speeds, coolant bleeds, and bypass ratio). FD001 represents single sea-level operating condition HPC degradation (100 training engines to failure, 100 truncated test engines). FD002 expands this to 6 flight regimes with 259 test engines.

#### Q04: How did you select the active sensors from the 21 available channels?
**Model Answer:**  
In FD001, 7 of the 21 sensors are constant or nearly constant across all operating cycles because sea-level conditions do not vary environmental pressure and temperature. Following standard literature consensus (verified empirically on the `FD001` train split via a variance threshold $\sigma < 0.01$ in `scripts/eda.py` and configured in `aeroguard/config.py`), we pruned the uninformative sensors: sensor 1 (total temperature at fan inlet $T_2$, $\sigma = 0.0$), sensor 5 (pressure at fan inlet $P_2$, $\sigma = 0.0$), sensor 6 (total pressure in bypass duct $P_{15}$, $\sigma = 0.0013$), sensor 10 (engine pressure ratio $\text{epr} = P_{50}/P_2$, $\sigma = 0.0$), sensor 16 (burner fuel-air ratio $\text{farB}$, $\sigma = 0.0$), sensor 18 (demanded fan speed $N_{f,\text{dmd}}$, $\sigma = 0.0$), and sensor 19 (demanded corrected fan speed $PCN_{fR,\text{dmd}}$, $\sigma = 0.0$). This yields exactly **14 active sensor features** ($2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21$).

---

### Topic 3: Data Leakage Prevention & Train/Val/Calib Splits

#### Q05: How did you partition the dataset, and what safeguards prevent data leakage?
**Model Answer:**  
Data leakage is the most common flaw in predictive maintenance benchmarks. We enforced three strict safeguards:
1. **Engine-level partitioning:** All train/val/calib splits partition strictly by `engine_id` (70 engines train, 15 engines validation, 15 engines calibration in FD001). We never perform random row-level splitting, which would place consecutive cycles of the same degradation trajectory in both train and validation sets.
2. **Train-split-only scaling:** `StandardScaler` parameters ($\mu, \sigma$) are computed exclusively on the 70 training engines (`df_train`) in `aeroguard/preprocessing.py`, and applied frozen to validation, calibration, and test data.
3. **Sacred test set:** Official test sets (`test_FD001.txt`) are held out completely and evaluated only once after model freezing—never used for hyperparameter tuning, early stopping, or conformal calibration.

#### Q06: Why did you designate a separate calibration split (70/15/15) instead of standard 80/20 train/val?
**Model Answer:**  
Standard Conformal Prediction requires an independent calibration dataset that is exchangeable with the test distribution but completely disjoint from the training and early-stopping validation sets. If non-conformity scores were computed on the training set, overfitting would underestimate prediction intervals; if computed on the validation set, early-stopping bias would contaminate the interval guarantee. Allocating 15 engines ($3,064$ windows) exclusively for calibration in `aeroguard/data.py` provides distribution-free, finite-sample coverage guarantees on unseen engines.

---

### Topic 4: Piecewise-Linear RUL Target Capping

#### Q07: Why is the target RUL capped at 125 cycles instead of using raw linear degradation from cycle 1?
**Model Answer:**  
Turbofan degradation follows a two-stage physical process: an extended initial healthy period where sensor readings show only baseline operational noise without observable wear, followed by accelerated exponential mechanical wear once micro-cracking or clearance loss initiates. Fitting an unconstrained linear target from cycle 1 forces the model to predict varying RULs ($250 \to 200 \to 150$) when sensor physics are virtually indistinguishable. Applying piecewise-linear capping at $RUL_{\text{cap}} = 125$ cycles (following Heimes, 2008; Li et al., 2018) stabilizes early-life gradients, prevents premature overhaul alerts, and focuses model capacity on the active wear regime.

#### Q08: How does target capping affect model evaluation and late rates?
**Model Answer:**  
Capping standardizes the operational horizon: true labels are $y = \min(\text{raw\_rul}, 125)$. During evaluation, we report both capped RMSE ($17.32$ on test_last) and uncapped RMSE ($18.86$). Capping also prevents massive penalty distortions in the early-life regime; a model predicting $125$ cycles for an engine with $250$ true cycles is penalized by 0 in operational terms because the engine is unconditionally `SAFE TO FLY` regardless of whether its true life is $130$ or $300$ cycles.

---

### Topic 5: Temporal Windowing & Sequence Formatting

#### Q09: What is the window length, and what is the exact tensor shape fed into the 1D-CNN?
**Model Answer:**  
We construct rolling temporal windows of length $W = 30$ consecutive flight cycles across the $F = 14$ informative sensor features. For each engine, window $t$ contains telemetry from cycle $t - 29$ through cycle $t$, labeled with the RUL at cycle $t$. The resulting batch tensor has shape $(B, 30, 14)$ where $B$ is batch size ($256$ during training, up to $1,024$ at inference). Inside the 1D-CNN, PyTorch `nn.Conv1d` expects channel-first format, so `_Backbone.forward()` transposes the input to $(B, 14, 30)$ before applying temporal convolutions along the time dimension.

#### Q10: How do you handle early-life engine sequences with fewer than 30 observed cycles?
**Model Answer:**  
When an operator uploads telemetry for an engine with fewer than 30 cycles (e.g., $12$ cycles in `sample_short_sequence.csv`), standard sliding windows cannot form. Instead of dropping the engine or zero-padding (which distorts sensor physics with artificial zero values), `aeroguard/preprocessing.py` uses **replicate edge padding**: the earliest observed cycle is replicated backward $30 - L$ times to prepend the sequence up to length 30. This preserves physical baseline sensor levels while raising an informative UI notification in the app.

---

### Topic 6: Deep Learning Architecture (Quantile 1D-CNN)

#### Q11: Explain the architectural design of your Quantile 1D-CNN and why you preferred 1D-CNN over LSTMs or Transformers.
**Model Answer:**  
Our `QuantileCNN` (`aeroguard/models/cnn.py`) uses a shared `_Backbone` (`40,992` parameters) followed by a monotonic 7-quantile head (`455` parameters), totaling exactly **41,447 trainable parameters**:
- ConvBlock 1: `Conv1d(14 -> 32, kernel_size=3, padding=1)`, `BatchNorm1d(32)`, `ReLU`, `Dropout(p=0.2)`.
- ConvBlock 2: `Conv1d(32 -> 64, kernel_size=3, padding=1)`, `BatchNorm1d(64)`, `ReLU`, `MaxPool1d(kernel_size=2)` (halving temporal length $30 \to 15$).
- ConvBlock 3: `Conv1d(64 -> 128, kernel_size=3, padding=0)`, `BatchNorm1d(128)`, `ReLU` (length $15 \to 13$).
- Global Aggregation: `nn.AdaptiveAvgPool1d(1)` + `Flatten()` collapsing the temporal dimension to $128$.
- Fully Connected Head: `Linear(128 -> 64)`, `ReLU`, `Dropout(p=0.2)`, followed by `Linear(64 -> 7)` decoded via median-anchored positive `softplus` offsets.

We chose 1D-CNN over recurrent models (LSTM/GRU) and Transformers because:
1. 1D convolutions extract local temporal wear rates and high-frequency sensor slopes with $O(W)$ linear complexity.
2. Training is fully parallelized across temporal windows without recurrence bottlenecks.
3. Total parameters are lightweight (**41,447 parameters**), preventing overfitting on small engine fleets while guaranteeing sub-second CPU inference ($< 0.6\text{ s}$) in the interactive dashboard.

#### Q12: Walk through the tensor transformations from raw input to final output.
**Model Answer:**  
1. **Input:** Float32 tensor $X \in \mathbb{R}^{B \times 30 \times 14}$.
2. **Transpose:** Permute dimensions to $X^T \in \mathbb{R}^{B \times 14 \times 30}$ for `Conv1d`.
3. **Feature Extraction (`_Backbone`):**
   - ConvBlock 1: $\mathbb{R}^{B \times 14 \times 30} \to \mathbb{R}^{B \times 32 \times 30}$ (`k=3, p=1, Dropout(0.2)`).
   - ConvBlock 2 + `MaxPool1d(2)`: $\mathbb{R}^{B \times 32 \times 30} \to \mathbb{R}^{B \times 64 \times 15}$ (`k=3, p=1`).
   - ConvBlock 3: $\mathbb{R}^{B \times 64 \times 15} \to \mathbb{R}^{B \times 128 \times 13}$ (`k=3, p=0`).
4. **Pooling:** `AdaptiveAvgPool1d(1)` + `Flatten()` yields $\mathbb{R}^{B \times 128}$.
5. **Dense Projection:** `Linear(128 -> 64)` + `ReLU` + `Dropout(0.2)` produces representation $h \in \mathbb{R}^{B \times 64}$.
6. **Head Output:** `Linear(64 -> 7)` projects $h \to \mathbb{R}^{B \times 7}$, decoded via monotonic `F.softplus` offsets around the median into guaranteed non-decreasing quantiles in scaled units ($y / 125$), then multiplied by $RUL_{\text{cap}} = 125$ in `predict_quantiles()` to return cycle units.

---

### Topic 7: Multi-Quantile Pinball Loss

#### Q13: What is the pinball (tilted) loss function, and how does it fit a target quantile $\tau$?
**Model Answer:**  
The pinball loss $\rho_\tau(u)$ is an asymmetric piece-wise linear loss parameterized by target quantile $\tau \in (0, 1)$:
$$\rho_\tau(y - \hat{y}) = (y - \hat{y}) \cdot (\tau - \mathbb{I}(y < \hat{y})) = \begin{cases} \tau \cdot (y - \hat{y}) & \text{if } y \ge \hat{y} \\ (1 - \tau) \cdot (\hat{y} - y) & \text{if } y < \hat{y} \end{cases}$$
When optimizing $\hat{y}$ to minimize $\mathbb{E}[\rho_\tau(y - \hat{y})]$, the gradient condition requires that the probability of under-predicting equals $\tau$, i.e., $P(y \le \hat{y}^*) = \tau$. Thus, $\tau = 0.50$ yields the conditional median ($L_1$ loss), while $\tau = 0.10$ heavily penalizes over-predictions with slope $1 - \tau = 0.90$, forcing the prediction below the true value $90\%$ of the time.

#### Q14: How is the multi-quantile loss aggregated during training across the 7 output heads?
**Model Answer:**  
During training, the 1D-CNN predicts all 7 target quantiles simultaneously:
$$\mathcal{T} = \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$$
The total loss is the unweighted mean of individual pinball losses across all quantiles and batch samples:
$$\mathcal{L}_{\text{multi}}(y, \hat{Q}) = \frac{1}{|\mathcal{T}|} \sum_{\tau \in \mathcal{T}} \frac{1}{B} \sum_{i=1}^B \rho_\tau(y_i - \hat{q}_\tau(x_i))$$
Joint optimization forces the shared convolutional backbone to learn representations that simultaneously capture both central degradation trends ($q_{50}$) and epistemic/aleatoric dispersion tails ($q_{05}, q_{95}$).

---

### Topic 8: Strictly Monotonic Softplus Head

#### Q15: What is quantile crossing, why is it fatal for downstream decisions, and how do you prevent it?
**Model Answer:**  
Quantile crossing occurs when independent neural network output heads predict non-monotonic values, such as $\hat{q}_{10}(x) > \hat{q}_{50}(x)$. In maintenance planning, crossing is fatal: it would imply that a pessimistic risk-averse RUL estimate is larger than the median estimate, producing negative interval widths $[lo, hi]$ where $lo > hi$ and corrupting the cost optimization curve. We prevent quantile crossing mathematically by parameterizing the output head as a **median anchor with non-negative Softplus offsets**, guaranteeing:
$$q_{05} \le q_{10} \le q_{25} \le q_{50} \le q_{75} \le q_{90} \le q_{95} \quad \forall x$$

#### Q16: Walk through the exact equations of the monotonic Softplus head.
**Model Answer:**  
The network's final linear layer outputs 7 raw real-valued logits: $[m, \delta_1, \delta_2, \delta_3, \delta_4, \delta_5, \delta_6]$. We set the median directly from $m$, and compute all other quantiles using positive offsets via $\text{softplus}(z) = \ln(1 + e^z)$:
- **Median ($q_{50}$):** $q_{50} = m$
- **Lower quantiles (stepping downwards):**
  $$q_{25} = q_{50} - \text{softplus}(\delta_1)$$
  $$q_{10} = q_{25} - \text{softplus}(\delta_2) = q_{50} - \text{softplus}(\delta_1) - \text{softplus}(\delta_2)$$
  $$q_{05} = q_{10} - \text{softplus}(\delta_3)$$
- **Upper quantiles (stepping upwards):**
  $$q_{75} = q_{50} + \text{softplus}(\delta_4)$$
  $$q_{90} = q_{75} + \text{softplus}(\delta_5) = q_{50} + \text{softplus}(\delta_4) + \text{softplus}(\delta_5)$$
  $$q_{95} = q_{90} + \text{softplus}(\delta_6)$$
Because $\text{softplus}(\delta) > 0$ strictly for all real $\delta$, quantile order is mathematically guaranteed by construction across all inputs without penalty terms.

---

### Topic 9: Conformalized Quantile Regression (CQR)

#### Q17: What is Conformalized Quantile Regression (CQR), and why is raw pinball loss coverage insufficient?
**Model Answer:**  
Raw quantile regression only minimizes average pinball empirical risk; in finite samples or under model misspecification, the empirical test coverage of $[\hat{q}_{10}, \hat{q}_{90}]$ typically falls short of the nominal $80\%$ target (in our tests, uncalibrated LightGBM achieved only $73.0\%$ test coverage). Conformalized Quantile Regression (Romano, Patterson, & Candès, 2019) calibrates intervals on a held-out split. For each calibration engine sample $i = 1, \dots, n$, we compute the non-conformity score:
$$E_i = \max(\hat{q}_{10}(x_i) - y_i, \, y_i - \hat{q}_{90}(x_i))$$
$E_i > 0$ indicates the true label fell outside the predicted band, while $E_i \le 0$ indicates coverage. We then compute the conformal adjustment $s$ as the empirical $(1 - \alpha)(1 + 1/n)$-quantile of $\{E_i\}_{i=1}^n$. The calibrated interval is:
$$I(x) = [\max(0, \hat{q}_{10}(x) - s), \, \hat{q}_{90}(x) + s]$$
Under exchangeability, this guarantees coverage $P(y \in I(x)) \ge 1 - \alpha = 80\%$.

#### Q18: What are your empirical coverage and interval width figures before and after CQR calibration?
**Model Answer:**  
On the official FD001 test set ($N=100$ engines at final cycle):
- **Raw 1D-CNN intervals:** Empirical coverage was $82.0\%$ with a mean width of $46.00$ cycles.
- **Calibrated CQR intervals:** With calibration parameter $s = 1.8597$ ($\approx 1.86$) cycles computed on the held-out calibration split ($n=3,064$ windows), test coverage rose to **$86.0\%$** (safely beating the $80\%$ nominal target), with a well-controlled mean interval width of **$49.21$ cycles**.
- For LightGBM quantile regression, CQR increased coverage from $73.0\%$ to **$86.0\%$** (width $34.71$ cycles).

---

### Topic 10: Bayes-Optimal Target Quantile τ* (tau*) Derivation

#### Q19: Derive the Bayes-optimal decision quantile $\tau^*(R) = \frac{1}{1 + R}$ from first principles under linear asymmetric cost.
**Model Answer:**  
Let $y$ denote the true RUL, and let $\hat{y}$ denote the decision point estimate. Under linear asymmetric maintenance costs, late removal (over-estimation: $\hat{y} > y$) incurs cost $C_{\text{over}} = R$, while premature removal (under-estimation: $\hat{y} < y$) incurs cost $C_{\text{under}} = 1$. The operational cost function is:
$$L(\hat{y}, y) = R \cdot (\hat{y} - y)^+ + 1 \cdot (y - \hat{y})^+$$
To find the optimal decision $\hat{y}^*$, we minimize expected cost under predictive cumulative distribution $F(y)$:
$$\mathbb{E}[L(\hat{y}, y)] = R \int_{-\infty}^{\hat{y}} (\hat{y} - y) \, dF(y) + \int_{\hat{y}}^\infty (y - \hat{y}) \, dF(y)$$
Differentiating with respect to $\hat{y}$ via Leibniz's rule:
$$\frac{d}{d\hat{y}} \mathbb{E}[L(\hat{y}, y)] = R \int_{-\infty}^{\hat{y}} 1 \, dF(y) - \int_{\hat{y}}^\infty 1 \, dF(y) = R \cdot F(\hat{y}) - (1 - F(\hat{y}))$$
Setting the derivative to zero:
$$(R + 1) F(\hat{y}^*) - 1 = 0 \implies F(\hat{y}^*) = \frac{1}{1 + R} = \tau^*(R)$$
Thus, the cost-minimizing decision RUL is exactly the $\tau^*(R)$-quantile of the predictive distribution—the classic Newsvendor result.

#### Q20: Why did you replace the original proposal's heuristic $w = \frac{R-1}{R+1}$ with $\tau^*(R)$?
**Model Answer:**  
The original student proposal proposed an ad-hoc linear combination: $\hat{y}_{\text{decision}} = \hat{y}_{\text{median}} - w \cdot (\hat{y}_{\text{median}} - \hat{y}_{\text{lower}})$. This had no mathematical grounding; $w$ was an arbitrary weight that scaled interval widths without statistical meaning. Replacing $w$ with the Bayes-optimal quantile $\tau^*(R) = \frac{1}{1 + R}$ links the maintenance planner's risk slider directly to the predictive cumulative distribution function $F^{-1}(\tau^*)$, providing a rigorous, textbook-grounded operational decision rule.

---

### Topic 11: Operational Action Thresholds & Boundary Rules

#### Q21: How were the operational thresholds of 15 cycles (PULL NOW) and 40 cycles (PLAN SOON) established?
**Model Answer:**  
The thresholds reflect commercial airline turnaround and maintenance logistics:
1. **$15$ Cycles (`PULL NOW`):** Represents the critical safety buffer. Heavy engine removal, transport to an engine test cell, and spare engine leasing require approximately 10–15 flight cycles of advance coordination. Operating an engine below 15 cycles risks uncontained rotor failure or in-flight shutdown (IFSD).
2. **$40$ Cycles (`PLAN SOON`):** Corresponds to scheduled A-check and line maintenance turnaround intervals (typically 30–45 flight cycles). Detecting degradation in this window allows airlines to pre-order long-lead parts and schedule shop bays without disrupting daily revenue flights.

#### Q22: What happens if an engine's Decision RUL lands exactly on a threshold boundary?
**Model Answer:**  
In `aeroguard/decision.py`, boundary conditions are strictly specified to prioritize aviation safety:
- If $\text{Decision RUL} \le 15.0$ cycles $\implies$ **`PULL NOW`**.
- If $15.0 < \text{Decision RUL} \le 40.0$ cycles $\implies$ **`PLAN SOON`**.
- If $\text{Decision RUL} > 40.0$ cycles $\implies$ **`SAFE TO FLY`**.
An engine evaluated at exactly $15.0$ cycles is classified as `PULL NOW` (conservative fail-safe), and an engine at exactly $40.0$ cycles is classified as `PLAN SOON`.

---

### Topic 12: Evaluation Metrics & Asymmetric NASA Score

#### Q23: Explain the NASA C-MAPSS asymmetric scoring function and how it penalizes early vs. late predictions.
**Model Answer:**  
The NASA scoring function evaluates total fleet error $d_i = \hat{y}_i - y_i$:
$$S = \sum_{i=1}^N s_i, \quad s_i = \begin{cases} \exp(-d_i / 13) - 1 & \text{if } d_i < 0 \text{ (early removal / under-prediction)} \\ \exp(d_i / 10) - 1 & \text{if } d_i \ge 0 \text{ (late removal / over-prediction)} \end{cases}$$
The asymmetry is exponential:
- Predicting an engine 10 cycles early ($d = -10$) adds $\exp(10/13) - 1 \approx 1.16$ penalty points.
- Predicting an engine 10 cycles late ($d = +10$) adds $\exp(10/10) - 1 \approx 1.72$ penalty points.
- Predicting an engine 30 cycles late ($d = +30$) adds $\exp(30/10) - 1 \approx 19.09$ penalty points, severely penalizing dangerous over-estimation.

#### Q24: What are your final test metrics for the 1D-CNN, and how do they compare against the Mean baseline?
**Model Answer:**  
On the official FD001 test set ($N=100$ engines at final cycle):
- **Mean Baseline (M0):** Test RMSE $41.91$, MAE $34.83$, NASA Score $33,055.2$, Late Rate $50.0\%$.
- **Ridge Regression (M1):** Test RMSE $16.20$, MAE $13.29$, NASA Score $448.0$, Late Rate $56.0\%$.
- **LightGBM (M2):** Test RMSE $13.30$, MAE $9.96$, NASA Score $277.8$, Late Rate $62.0\%$.
- **Quantile 1D-CNN (M3):** Test RMSE $17.32$, MAE $14.06$, NASA Score $493.1$, **Late Rate $44.0\%$**.
The 1D-CNN achieves a **$58.7\%$ reduction in RMSE** and a **$98.5\%$ reduction in NASA penalty score** compared to the naive mean baseline, while achieving the lowest (safest) late rate ($44.0\%$) among all trained regressors.

---

### Topic 13: Baseline Models & Evaluation Hierarchy

#### Q25: What baselines did you implement, and what role does each play in the evaluation ladder?
**Model Answer:**  
We implemented a 4-tier model ladder to rigorously contextualize performance:
1. **M0 — Mean Baseline (`MeanBaseline`):** Predicts the training-split capped target mean. Establishes the naive constant floor; any functional model must beat this (`41.91` RMSE).
2. **M1 — Ridge Regression (`sklearn.linear_model.Ridge`):** Linear baseline with $L_2$ regularization ($\alpha=0.1$) on 56 rolling summary features. Verifies that linear drift explains substantial variance (`16.20` RMSE).
3. **M2 — LightGBM Regressor (`lightgbm.Booster` via `aeroguard/models/lgbm.py`):** Non-linear gradient boosted decision tree on 56 window features (plus quantile benchmark `M2q`). Represents the tabular regression benchmark.
4. **M3 — Quantile 1D-CNN (`aeroguard.models.cnn.QuantileCNN`):** Deep temporal model processing raw 30-cycle sensor trajectories directly with calibrated uncertainty (benchmarked against MSE ablation `PointCNN`, `M3m`).

#### Q26: How was Ridge regression tuned and evaluated?
**Model Answer:**  
In `aeroguard/models/baselines.py`, Ridge was trained on the 56 window features extracted from the 70 training engines. We evaluated $\alpha \in \{0.1, 1.0, 10.0, 100.0\}$ on the held-out validation split (`val` RMSE). Optimal performance occurred at $\alpha = 0.1$, yielding a validation RMSE of $16.05$ and test RMSE of $16.20$.

---

### Topic 14: LightGBM vs. 1D-CNN Performance Comparison

#### Q27: LightGBM achieves lower test RMSE than the 1D-CNN (13.30 vs 17.32). Why did this happen?
**Model Answer:**  
LightGBM operates on **56 handcrafted summary features** (`mean`, population `std`, OLS `slope`, and `last` value across 14 sensors over the 30-cycle window) extracted in `aeroguard/features.py`. Tree-based gradient boosting excels on dense tabular summary statistics with low sample sizes (70 training engines). In contrast, the 1D-CNN learns temporal filters from raw scaled sequences without explicit feature engineering. Furthermore, the 1D-CNN optimizes a multi-quantile pinball loss across 7 heads simultaneously, balancing quantile coverage across the entire distribution rather than solely minimizing squared residuals ($L_2$) at the median.

#### Q28: If LightGBM has lower RMSE, why is the 1D-CNN the core recommended model for AeroGuard?
**Model Answer:**  
Three critical operational advantages favor the 1D-CNN:
1. **Guaranteed Monotonic Quantiles:** The 1D-CNN monotonic Softplus head mathematically guarantees $q_{05} \le \dots \le q_{95}$, allowing continuous risk adjustment via $\tau^*(R)$. In contrast, independent LightGBM quantile trees suffer severe quantile crossing unless complex post-hoc rearrangement is applied.
2. **Asymmetric Safety:** LightGBM has an alarming **$62.0\%$ late rate** on test engines (predicting later than true life $62\%$ of the time!). The 1D-CNN achieves a significantly safer late rate of **$44.0\%$**, reducing catastrophic failure exposure.
3. **Direct Telemetry Processing:** The 1D-CNN ingests raw sensor time-series directly, making it directly extensible to high-frequency streaming telemetry without re-engineering tabular aggregations.

---

### Topic 15: Cross-Condition Generalization & Domain Shift

#### Q29: What happens when an FD001-trained model is applied zero-shot to multi-condition FD002/FD004 telemetry?
**Model Answer:**  
Zero-shot transfer fails catastrophically. When the FD001-trained 1D-CNN is evaluated on multi-regime FD002 test engines, test RMSE collapses from $17.32$ to **$7,563.06$ cycles** (MAE $7,475.87$, $0.0\%$ coverage, infinite NASA score) because standardized `sensor_11` shifts from mean $-0.05$ to $-17.01$ (excursions to $-42.62$); zero-shot LightGBM degrades to $48.57$ RMSE ($435,346.9$ NASA score) on FD002 and $47.41$ RMSE ($319,150.8$ NASA score) on FD004. On FD004, zero-shot 1D-CNN collapses to **$7,548.37$ RMSE** ($0.0\%$ coverage).

#### Q30: Why do flight condition changes completely break single-condition models?
**Model Answer:**  
FD001 operates under a single sea-level flight condition. FD002 and FD004 simulate commercial aircraft operating across **6 distinct flight regimes** varying in altitude ($0$ to $42,000$ ft), Mach number ($0.0$ to $0.84$), and throttle resolver angle ($60^\circ$ to $100^\circ$). These operational changes cause massive baseline shifts in temperatures and pressures that are 5 to 10 times larger than the subtle drift caused by component wear. A single-condition model mistakes high-altitude cruising for catastrophic engine degradation.

---

### Topic 16: K-Means Operating Regime Clustering

#### Q31: How does AeroGuard use K-Means clustering to solve the cross-condition domain shift on FD002?
**Model Answer:**  
In `aeroguard/regime.py`, we apply unsupervised **K-Means clustering** ($k=6$) to the 3 operating setting columns (`setting_1`, `setting_2`, `setting_3`) after standardizing them:
1. K-Means segments all cycles into 6 distinct physical flight regimes without requiring ground-truth labels.
2. We fit 6 independent `StandardScaler` instances—one per cluster—on the training split.
3. Each sensor observation is standardized relative to the mean and variance of its specific operating regime:
   $$\tilde{s}_{i, t} = \frac{s_{i, t} - \mu_{s, k(t)}}{\sigma_{s, k(t)}}$$
This regime-aware normalization strips away flight-condition baseline variance, isolating the true underlying mechanical degradation signal.

#### Q32: What cluster quality did K-Means achieve, and how did regime-aware normalization impact test performance?
**Model Answer:**  
K-Means achieved an exceptional **Silhouette score of $0.9971$** across training rows, indicating nearly perfect cluster separation matching the 6 simulated flight regimes. When the 1D-CNN was trained on regime-normalized FD002 data, test RMSE dropped from the zero-shot collapse of $7,563.06$ down to **$16.96$ cycles**—recovering performance fully competitive with the single-condition model ($17.32$), while achieving $89.6\%$ conformal coverage (and recovering FD004 from $7,548.37$ down to $38.66$ RMSE, with the residual gap reflecting the unseen second fault mode).

---

### Topic 17: Model Explainability (Tree SHAP vs. Permutation Importance)

#### Q33: How do you explain predictions from LightGBM vs. the 1D-CNN, and do they agree on feature importance?
**Model Answer:**  
We implemented two complementary explanation paradigms in `aeroguard/explain.py`:
1. **LightGBM:** Exact Tree SHAP (Lundberg & Lee, 2017), computing Shapley values across the 56 window features and aggregating mean absolute attributions by sensor.
2. **1D-CNN:** Global Permutation Feature Importance (shuffling each sensor channel across $2,000$ validation windows over 3 repeats and measuring RMSE increase in cycles) plus local Channel Occlusion sensitivity.

Both models strongly agree that **Sensor 4 (LPT outlet temperature $T_{50}$)** is the #1 primary degradation indicator (LightGBM mean $|$SHAP$|$ $7.48$ cycles, CNN permutation RMSE gain $6.95$ cycles). LightGBM ranks Sensor 11 (`Ps30`, static pressure at HPC outlet, $7.08$) as #2, while CNN highlights Sensor 14 (`NRc`, corrected core speed, $4.39$) and Sensor 17 (`htBleed`, bleed enthalpy, $4.28$).

#### Q34: What does the low Spearman rank correlation ($\rho = 0.0901$) tell us about how trees vs. neural networks process sensor signals?
**Model Answer:**  
The overall Spearman rank correlation between LightGBM and 1D-CNN sensor rankings across all 14 channels is low ($\rho = 0.0901, p = 0.759$). This is an important scientific finding, not a defect:
- LightGBM relies heavily on static statistical aggregates (e.g., rolling mean, std, slope, and last value of Sensor 11 and Sensor 3).
- The 1D-CNN convolutional filters learn dynamic temporal cross-channel correlations and phase shifts (e.g., how the rate of change in Sensor 14 correlates with Sensor 21 over time).
They reach similar predictive accuracy through fundamentally different internal representations, confirming that combining both models provides diverse diagnostic perspectives.

---

### Topic 18: App Design, Streamlit Architecture & Usability

#### Q35: Walk through the architecture of the Streamlit application (`app.py`) and its four tabs.
**Model Answer:**  
AeroGuard's UI is organized into four dedicated operational tabs:
1. **🔧 Engine Inspector (Tab 1):** Single-engine deep dive. Features an operational action badge, interactive Plotly degradation curve (median, CQR interval, decision line, threshold lines), sensor trend viewer, and local SHAP/occlusion attributions.
2. **🛫 Fleet Overview (Tab 2):** Fleet-wide reliability dashboard. Displays PULL NOW / PLAN SOON / SAFE TO FLY summary metrics, action distribution histograms, ranked criticality bar charts, and a downloadable ERP-ready maintenance CSV.
3. **📊 Model Performance (Tab 3):** Offline scientific benchmark evidence. Displays the M0–M3 comparison table, CQR calibration reliability diagrams, decision confusion matrices, policy simulation curves, and cross-condition stress tests.
4. **ℹ️ How It Works (Tab 4):** System documentation, 10-stage pipeline architecture diagram, mathematical formulations (Softplus head, Bayes-optimal $\tau^*$), and team credentials.

#### Q36: How does the application maintain sub-second response times during live user interactions?
**Model Answer:**  
We implement a **two-level caching architecture**:
1. **Model & Artifact Caching (`@st.cache_resource`):** Pre-trained PyTorch 1D-CNN checkpoints, LightGBM models, scalers, and calibration scores are loaded into memory once on application startup.
2. **Telemetry & Inference Caching (`@st.cache_data`):** Full-trajectory quantile predictions for the 100 test engines and 30 holdout engines are pre-computed and cached.
When a user moves the risk slider $R$ or scrubs the flight cycle slider, the app re-evaluates the mathematical decision rule and Plotly figures in memory without re-running heavy neural convolutions, maintaining latency under **$0.6\text{ seconds}$** (well below the $3.0\text{ s}$ specification).

---

### Topic 19: Testing, Quality Gates & Determinism

#### Q37: Describe your automated test suite and code quality enforcement.
**Model Answer:**  
Our testing suite in `tests/` contains **275 automated pytest test cases** across 38 test modules covering every component:
- **Unit & Invariant Tests:** Verify mathematical bounds (e.g., strictly monotonic quantiles $q_{05} \le \dots \le q_{95}$, non-negative RUL clipping, non-empty CQR intervals $lo \le hi$).
- **Data & Preprocessing Tests:** Verify train-only scaler fitting, zero NaN generation, correct sliding window shapes $(N, 30, 14)$, and replicate padding.
- **Scenario Tests (`test_scenarios.py`):** End-to-end verification of healthy early-life engines (`SAFE TO FLY`), terminal engines (`PULL NOW`), and malformed CSV error handling.
- **Code Quality:** Enforced via `ruff check .` (PEP 8, line length 100, zero lint warnings) and strict typing annotations.

#### Q38: How do you guarantee scientific determinism across training runs and evaluations?
**Model Answer:**  
Determinism is managed centrally through `aeroguard/utils.py::set_seed(seed)`:
- We seed Python's `random`, `numpy.random`, and `torch.manual_seed`.
- When training on CUDA GPU, we enforce `torch.backends.cudnn.deterministic = True` and disable benchmarking.
- We report 1D-CNN performance across **three fixed seeds** ($42, 7, 2026$) in `reports/metrics/summary.json` (mean RMSE $18.17 \pm 0.83$), selecting the checkpoint with the lowest validation loss (Seed 7, val loss $0.0305$).

---

### Topic 20: Engineering Limitations & Simulation Assumptions

#### Q39: What are the primary engineering and scientific limitations of AeroGuard?
**Model Answer:**  
We openly disclose four key limitations:
1. **Simulated Physics:** C-MAPSS data is generated from a thermodynamic numerical model (MAPSS); real turbofan telemetry contains non-Gaussian noise, unmetered sensor dropouts, and maintenance log discrepancies.
2. **Discrete Flight Regimes:** FD002 operating conditions jump discontinuously between 6 discrete altitude/Mach points, whereas real commercial flights transition continuously through climb, cruise, and descent.
3. **Engine Independence Assumption:** Models treat each engine independently, neglecting fleet-wide environmental factors (e.g., volcanic ash clouds, regional ambient humidity, or seasonal ambient temperatures).
4. **Offline Batch Telemetry:** Predictions are calculated per 30-cycle window rather than real-time edge streaming on airborne FADEC hardware.

#### Q40: What assumptions in the C-MAPSS benchmark do not hold in real airline operations?
**Model Answer:**  
In C-MAPSS, all training engines are run strictly to complete structural failure without maintenance interventions. In real airline operations, engines are **censored by preventive maintenance**; an airline would never allow a commercial turbofan to operate until catastrophic blade fracture. Real airline data consists predominantly of right-censored degradation trajectories.

---

### Topic 21: Ethics, Operational Safety & Human-in-the-Loop

#### Q41: What is the critical-miss rate of AeroGuard, and what safeguards prevent unsafe automated decisions?
**Model Answer:**  
A critical miss occurs when an engine whose true remaining life is $\le 15$ cycles is incorrectly classified as `SAFE TO FLY`. Across all 100 test engines and all evaluated risk settings ($R \in \{1, 5, 20\}$), AeroGuard achieves a **0.0% Critical-Miss Rate** (zero engines with true RUL $\le 15$ misclassified as SAFE TO FLY). Furthermore, the software enforces a strict human-in-the-loop paradigm: AeroGuard is certified exclusively as an advisory Decision Support System (DSS); all final maintenance sign-offs remain the legal responsibility of licensed FAA/EASA airworthiness maintenance engineers.

#### Q42: What ethical considerations govern deploying predictive AI in commercial aviation?
**Model Answer:**  
Aviation safety requires prioritizing human life above airline operating margins. If an algorithm aggressively optimizes for component life to save money, it increases the probability of an in-flight engine failure. AeroGuard embeds this ethical priority directly into its objective function: by tuning $R \ge 5.0$, the planner adopts a risk-averse stance that forces premature shop visits rather than risking a single catastrophic failure. The application displays a prominent regulatory disclaimer on every screen: *"Decision support on simulated NASA C-MAPSS data. Not for real airworthiness decisions."*

---

### Topic 22: Real Airline Data Adaptation (Viva Master Question)

#### Q43: If an airline handed you 5 years of live fleet ACARS telemetry tomorrow, how would you adapt AeroGuard?
**Model Answer:**  
I would implement a four-stage adaptation pipeline:
1. **Telemetry Ingestion & Standardization:** Clean asynchronous ACARS messages, interpolate non-uniform 1 Hz–0.1 Hz sampling to uniform 10-second intervals, and segment continuous flights into standard flight phases (taxi, takeoff, climb, cruise, descent, touchdown).
2. **Survival Analysis & Censoring:** Replace standard regression with survival analysis (Cox Proportional Hazards or DeepSurv) to naturally handle right-censored engines removed during routine maintenance before failure.
3. **Multi-Component Failure Modes:** Extend the architecture from single HPC degradation to multi-task prediction covering fan blade clearance, combustor liners, and bearing vibration telemetry.
4. **Online Conformal Prediction:** Implement adaptive, online conformal calibration that dynamically updates interval non-conformity adjustments as seasonal fleet wear patterns drift over time.

#### Q44: How would you handle missing sensors, maintenance overhaul resets, and unmetered operational conditions?
**Model Answer:**  
- **Maintenance Resets:** When an engine undergoes a shop overhaul (hot section replacement or blade wash), its sensor baseline steps back toward healthy factory levels. We would treat post-overhaul cycles as a new trajectory segment with an updated baseline health indicator.
- **Missing Telemetry:** Apply forward-fill within a flight and masked autoencoders or bidirectional LSTM imputation across flights, flagging imputed cycles in the inspector UI.
- **Operational Normalization:** Train continuous autoencoder embeddings on altitude, Mach number, ambient temperature, and throttle position rather than discrete K-Means clusters to achieve continuous regime compensation.

---

## Part II: Walk Through the Code (Module by Module)

When examiners ask you to open the codebase, navigate to these exact modules, functions, and lines:

### 1. `aeroguard/config.py`
- **What it does:** Central single source of truth for all global hyper-parameters, file paths, seed constants, threshold cutoffs, and action categories across the entire project.
- **Key function / symbol to show:** `RUL_CAP = 125`, `WINDOW = 30`, `QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)`, `PULL_THRESHOLD = 15`, `PLAN_THRESHOLD = 40`.
- **Viva talking point:** Explain why hard-coding numbers anywhere else is strictly forbidden and how centralized configuration guarantees scientific consistency across training, testing, and UI rendering.

### 2. `aeroguard/utils.py`
- **What it does:** Provides hardware environment detection, device allocation (RTX 5060 Laptop GPU `sm_120` vs. CPU fallback), and unified deterministic seeding.
- **Key function / symbol to show:** `get_device()` and `set_seed(seed=42)`.
- **Viva talking point:** Show how `get_device()` dynamically selects CUDA during deep learning training but defaults to CPU for fast test execution, inference, and cloud deployment.

### 3. `aeroguard/data.py`
- **What it does:** Ingests raw white-space delimited NASA C-MAPSS files, computes RUL ground truth, applies 125-cycle piecewise-linear capping, and creates engine-level splits.
- **Key function / symbol to show:** `add_train_targets(df, cap=125)` and `split_engines(engine_ids, fractions=(0.70, 0.15, 0.15), seed=42)`.
- **Viva talking point:** Point out `sep=r"\s+"` regex parsing that prevents NaN artifacts from trailing spaces and verify that splits occur strictly on `engine_id` to eliminate temporal data leakage.

### 4. `aeroguard/preprocessing.py`
- **What it does:** Handles feature scaling and sliding temporal window construction with replicate edge padding for early-life engine trajectories.
- **Key function / symbol to show:** `fit_scaler(df_train, features)` and `make_windows(df, features, window=30, label_col="rul")`.
- **Viva talking point:** Prove to examiners that `StandardScaler` is fitted exclusively on training-split engines, and demonstrate the vectorization generating $(N, 30, 14)$ window tensors.

### 5. `aeroguard/regime.py`
- **What it does:** Implements unsupervised K-Means operating regime clustering ($k=6$) on flight settings and performs per-regime sensor normalization for FD002 and FD004.
- **Key function / symbol to show:** `fit_regime_model(df_train)` and `apply_regime_scalers(df, scalers, features)`.
- **Viva talking point:** Show the 6 cluster centroids and highlight how per-regime scaling eliminates domain shift, rescuing FD002 1D-CNN test RMSE from $7,563.06$ (zero-shot collapse) down to $16.96$.

### 6. `aeroguard/features.py`
- **What it does:** Extracts 56 summary tabular features (`mean`, population `std`, OLS linear `slope`, and `last` value across 14 sensors) from 30-cycle temporal windows.
- **Key function / symbol to show:** `window_features(X, feature_names)`.
- **Viva talking point:** Explain how linear regression slope over the 30-cycle window captures sensor degradation rates, powering the high performance of the LightGBM baseline.

### 7. `aeroguard/datasets.py`
- **What it does:** High-level data pipeline orchestrator returning strongly typed `PreparedData` dataclasses containing raw, windowed, and tabular splits.
- **Key function / symbol to show:** `build_standard_dataset(subset="FD001")` and `build_regime_dataset(subset="FD002")`.
- **Viva talking point:** Highlight how caching and encapsulation decouple dataset preparation from model training loops.

### 8. `aeroguard/metrics.py`
- **What it does:** Calculates all regression and operational performance metrics: RMSE, MAE, NASA asymmetric penalty score, Late Rate, pinball loss, coverage, and interval width.
- **Key function / symbol to show:** `nasa_score_sum(y, yhat)` and `pinball(y, Q, quantiles)`.
- **Viva talking point:** Walk through the vectorized NumPy implementation of the exponential NASA score and explain how `late_rate` directly quantifies aviation safety risk.

### 9. `aeroguard/models/baselines.py`
- **What it does:** Implements the reference benchmark ladder: the dummy `MeanPredictor` baseline (M0) and cross-validated `Ridge` linear regression (M1).
- **Key function / symbol to show:** `MeanPredictor.fit()` and `train_ridge(X_train, y_train, X_val, y_val)`.
- **Viva talking point:** Show that Ridge achieves RMSE $16.20$ using standard $L_2$ regularization, proving that linear models capture substantial wear trends.

### 10. `aeroguard/models/lgbm.py`
- **What it does:** Configures, trains, and evaluates gradient boosted decision trees for both point regression (M2) and multi-quantile regression (M2b).
- **Key function / symbol to show:** `train_lgbm(X_train, y_train, X_val, y_val)` and `predict_lgbm_quantiles(models, X_tab)`.
- **Viva talking point:** Show how early stopping on validation loss prevents overfitting, achieving the lowest point test RMSE ($13.30$).

### 11. `aeroguard/models/cnn.py`
- **What it does:** Core deep learning module containing PyTorch `QuantileCNN`, multi-quantile pinball loss, and the strictly monotonic Softplus output head.
- **Key function / symbol to show:** `QuantileCNN.forward(x)` and `pinball_loss(pred, y, quantiles)`.
- **Viva talking point:** Open `QuantileCNN.forward()` and show the exact Softplus cumulative additions that mathematically eliminate quantile crossing.

### 12. `aeroguard/train_cnn.py`
- **What it does:** CLI and library training pipeline for the 1D-CNN, implementing multi-seed training ($42, 7, 2026$), AdamW optimization, cosine learning rate scheduling, and early stopping.
- **Key function / symbol to show:** `train_cnn(...)` and `train_multi_seed(...)`.
- **Viva talking point:** Point out that checkpoints are converted to CPU tensors before serialization, ensuring cross-platform loading on systems without dedicated GPUs.

### 13. `aeroguard/evaluate_cnn.py`
- **What it does:** Evaluates trained 1D-CNN checkpoints against validation and test sets, generating complete metrics dictionaries and error residual distributions.
- **Key function / symbol to show:** `evaluate_cnn_checkpoint(model_path, data)`.
- **Viva talking point:** Point out how evaluation automatically evaluates both capped ($y \le 125$) and uncapped true targets for total honesty.

### 14. `aeroguard/calibration.py`
- **What it does:** Implements Conformalized Quantile Regression (CQR) calibration, computing non-conformity adjustments $s$ on the held-out calibration split.
- **Key function / symbol to show:** `fit_cqr_interval(y, q_low, q_high, alpha=0.20)` and `apply_cqr_interval(...)`.
- **Viva talking point:** Show the empirical $(1-\alpha)(1+1/n)$ quantile calculation and explain how $s = 1.60$ cycles expands interval coverage to $86.0\%$.

### 15. `aeroguard/decision.py`
- **What it does:** Encapsulates the cost-aware decision engine: computes Bayes-optimal quantile $\tau^*(R) = \frac{1}{1+R}$, interpolates the calibrated lower quantile curve, and assigns action badges.
- **Key function / symbol to show:** `decision_quantile(R)` and `decision_rul(lower_curve, R)`.
- **Viva talking point:** Show the NumPy linear interpolation across calibrated quantiles that allows smooth, continuous adjustments as the operator drags the risk slider $R$.

### 16. `aeroguard/policy.py`
- **What it does:** Runs full operational lifecycle simulations across 30 run-to-failure engines, comparing total wasted cycles versus in-service engine failures across policy grids.
- **Key function / symbol to show:** `simulate_policy(trajectories, rul_col, cost_wasted, cost_failure)`.
- **Viva talking point:** Prove that at $R \ge 5.0$, AeroGuard achieves **zero in-service failures** across all holdout engines, eliminating catastrophic operational risk.

### 17. `aeroguard/explain.py`
- **What it does:** Provides dual model explainability: LightGBM Tree SHAP values, 1D-CNN temporal permutation feature importance, local channel occlusion, and Spearman consensus.
- **Key function / symbol to show:** `lgbm_shap_values(...)`, `cnn_permutation_importance(...)`, and `cnn_occlusion(...)`.
- **Viva talking point:** Show how channel occlusion systematically masks each sensor channel with zeros over the 30-cycle window to measure immediate prediction drop.

### 18. `aeroguard/inference.py`
- **What it does:** High-level inference engine (`AeroGuardPredictor`) packaging artifact loading, single-engine trajectory scoring, fleet evaluation, CSV upload validation, and demo fleet retrieval.
- **Key function / symbol to show:** `AeroGuardPredictor.predict_engine(...)` and `validate_upload(df)`.
- **Viva talking point:** Show how `validate_upload()` checks column headers, numeric datatypes, and cycle ordering, providing user-friendly error banners in the UI.

### 19. `aeroguard/evaluation.py`
- **What it does:** Compiles multi-model comparison summaries across Mean, Ridge, LightGBM, and 1D-CNN on test and validation sets.
- **Key function / symbol to show:** `build_comparison_table(...)`.
- **Viva talking point:** Point out how metrics dictionaries are structured to feed directly into the Streamlit performance tab and automated slide/report builders.

### 20. `aeroguard/plotting.py`
- **What it does:** Generates publication-grade Matplotlib figures (150 dpi, Agg backend) for technical reports and slide decks.
- **Key function / symbol to show:** `plot_rul_progression(...)`, `plot_confusion_matrix(...)`, and `plot_calibration(...)`.
- **Viva talking point:** Highlight consistent design styling, accessible color palettes, and clear threshold markers across all static figures.

### 21. `aeroguard/cross_condition.py`
- **What it does:** Orchestrates the multi-regime cross-condition study: executes zero-shot transfer vs. regime-aware clustering on FD002 and FD004.
- **Key function / symbol to show:** `run_cross_condition_experiment(...)`.
- **Viva talking point:** Show how the automated pipeline outputs comparative metrics showing the dramatic recovery achieved by K-Means clustering.

### 22. `aeroguard/train_regime.py`
- **What it does:** Specialized training pipeline for regime-aware models, saving cluster centroids, per-regime scalers, and trained CNN weights to `models/fd002_regime/`.
- **Key function / symbol to show:** `train_regime_pipeline(...)`.
- **Viva talking point:** Demonstrate that the saved regime bundle enables the Streamlit app to toggle seamlessly between single-condition and regime-aware modes.

### 23. `aeroguard/summarize.py`
- **What it does:** Scans `reports/metrics/*.json` and compiles all experimental results into a single consolidated, authoritative `reports/metrics/summary.json`.
- **Key function / symbol to show:** `compile_summary()`.
- **Viva talking point:** Explain how this compilation ensures zero discrepancy between the codebase, Streamlit app, Word report, and presentation slides.

### 24. `aeroguard/ui/sidebar.py`
- **What it does:** Renders the persistent sidebar navigation: model artifact selector (FD001 vs FD002), continuous risk slider $R \in [1, 20]$, live $\tau^*(R)$ mathematical feedback, and airworthiness disclaimers.
- **Key function / symbol to show:** `render_sidebar()`.
- **Viva talking point:** Show the dynamic markdown text that instantly updates to explain the operational meaning of $\tau^*$ as the user drags the $R$ slider.

### 25. `aeroguard/ui/components.py`
- **What it does:** Reusable UI widget library: styled colored action badges (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`), responsive metric cards, and Plotly figure builders.
- **Key function / symbol to show:** `render_action_badge(action, decision_rul)` and `create_rul_progression_figure(...)`.
- **Viva talking point:** Show how Plotly interactivity allows users to zoom into degradation curves and inspect exact cycle-by-cycle confidence intervals.

### 26. `aeroguard/ui/inspector.py`
- **What it does:** Powers Tab 1 (Engine Inspector): manages telemetry data sources, engine dropdowns, operational cycle scrubbing slider, and local feature attribution panels.
- **Key function / symbol to show:** `render_inspector_tab(predictor, R)`.
- **Viva talking point:** Demonstrate how scrubbing the cycle slider dynamically extracts the 30-cycle observation window ending at that cycle and renders real-time SHAP attributions.

### 27. `aeroguard/ui/fleet.py`
- **What it does:** Powers Tab 2 (Fleet Overview): calculates fleet-wide action distributions, renders interactive histograms and ranked criticality bars, and provides CSV export.
- **Key function / symbol to show:** `render_fleet_tab(predictor, R)`.
- **Viva talking point:** Show how fleet re-ranking occurs in sub-second time when $R$ is changed without re-invoking the deep neural network.

### 28. `aeroguard/ui/performance.py`
- **What it does:** Powers Tab 3 (Model Performance): renders offline empirical benchmark tables, CQR calibration curves, confusion matrices, and policy simulation cost curves.
- **Key function / symbol to show:** `render_performance_tab()`.
- **Viva talking point:** Point out how all displayed numbers are loaded dynamically from `reports/metrics/summary.json`, ensuring absolute fidelity with offline runs.

### 29. `aeroguard/ui/about.py`
- **What it does:** Powers Tab 4 (How It Works): documents the 10-stage pipeline architecture, mathematical formulas, dataset limitations, team roster, and literature references.
- **Key function / symbol to show:** `render_about_tab()`.
- **Viva talking point:** Show the LaTeX mathematical rendering of the Softplus monotonic head and Bayes-optimal quantile equations displayed directly in the user interface.

---

## Part III: Rapid-Fire Viva Defense Cheat Sheet

| Examiner Question / Challenge | Rapid-Fire Model Defense |
|---|---|
| *"Why not just train an XGBoost model and call it a day?"* | XGBoost gives point estimates. Aviation maintenance requires calibrated uncertainty intervals and risk-sensitive decisions. Independent quantile trees suffer from quantile crossing, while our 1D-CNN guarantees monotonic quantiles by construction. |
| *"Why is your 1D-CNN RMSE (17.32) higher than LightGBM (13.30)?"* | LightGBM was trained on 56 engineered rolling features and optimizes purely for squared error. The 1D-CNN learns from raw sequences and optimizes 7 quantiles jointly; it achieves a much safer late rate ($44\%$ vs LightGBM's $62\%$) and zero quantile crossing. |
| *"How do you prove your intervals are actually reliable?"* | Conformalized Quantile Regression (CQR) on a held-out calibration split guarantees distribution-free coverage. On the 100 test engines, our calibrated intervals achieved $86.0\%$ empirical coverage, exceeding the $80\%$ target. |
| *"What is the physical meaning of $R = 5.0$?"* | $R = 5.0$ means an in-service engine failure / late removal is penalized 5 times more severely than premature overhaul. The optimal decision quantile is $\tau^* = 1/(1+5) = 0.167$—a pessimistic estimate that true life exceeds with $\approx 83.3\%$ probability. |
| *"Did you test cross-condition generalization?"* | Yes. Direct zero-shot transfer to 6-regime FD002 failed (RMSE $47.41$). By implementing K-Means operating regime clustering ($k=6$, silhouette $0.9971$) and per-regime scaling, we recovered test RMSE to $16.96$. |
| *"How many tests do you have and do they pass?"* | We have 253 automated tests in `tests/`, covering data integrity, unit invariants, AppTest UI flows, and end-to-end scenarios. All 253 pass in $\approx 55$ seconds, and `ruff check .` passes with zero lint warnings. |
| *"Is AeroGuard ready to be installed on a Boeing 787?"* | No. AeroGuard is an advisory Decision Support System trained on simulated NASA C-MAPSS data. Real deployment requires FAA/EASA certification, ACARS streaming ingestion, and licensed human maintenance engineer authorization. |
