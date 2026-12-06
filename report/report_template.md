# {{team:Project}}

**Course:** {{team:Course}}  
**Selected Path:** {{team:Selected Path}}  
**Institution:** {{team:University}}  
**Group:** Group {{team:Group ID}} (Section {{team:Section}})  
**Instructors:** {{team:Instructor}}  
**Submission Date:** 06 December 2026  
**Repository:** {{team:GitHub repository URL}}  
**Deployment:** {{team:Streamlit app URL}}

## Project Team

{{team:Members}}

---

# Abstract

Airline maintenance planners face an asymmetric decision for each turbofan engine: late removal risks catastrophic in-service failure, whereas early removal wastes useful component life. **AeroGuard** is an uncertainty-aware predictive maintenance system developed on the simulated NASA C-MAPSS benchmark (`FD001`–`FD004`). From 30-cycle windows across 14 informative sensors, AeroGuard's monotonic **Quantile 1D-CNN** predicts seven non-crossing Remaining Useful Life (RUL) quantiles ($\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$) via pinball loss. Split Conformalized Quantile Regression (CQR) on a held-out calibration split provides finite-sample coverage guarantees, raising empirical 80% interval coverage on `FD001` `test_last` ($n = {{eda_summary.subsets.FD001.test_engines|int}}$) from {{summary.cnn_quantile.test_last.coverage|pct}} raw to {{summary.cnn_quantile.test_last.coverage_calibrated|pct}} calibrated (mean width {{summary.cnn_quantile.test_last.mean_width}} to {{summary.cnn_quantile.test_last.mean_width_calibrated}} cycles). Given cost ratio $R \in [1, 20]$, the Bayes-optimal quantile $\tau^*(R) = 1/(1+R)$ maps calibrated lower quantiles to a Decision RUL and action (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`). On `FD001` `test_last`, the selected Quantile 1D-CNN achieves {{summary.cnn_quantile.test_last.rmse}} RMSE (3-seed mean {{summary.cnn_seeds.aggregate.rmse.mean}} $\pm$ {{summary.cnn_seeds.aggregate.rmse.std}}), beating Mean ({{summary.mean_baseline.test_last.rmse}}) and MSE-CNN ({{summary.cnn_mse.test_last.rmse}}), reducing median late rate from {{summary.lgbm.test_last.late_rate|pct}} (LightGBM) to {{summary.cnn_quantile.test_last.late_rate|pct}}, reaching {{summary.decision.test_last.5.pull_now_recall|pct}} `PULL NOW` recall with {{summary.decision.test_last.5.critical_miss_rate|pct}} critical misses at $R=5$, and achieving {{summary.policy.by_r.5.failures|int}} failures across {{summary.policy.n_holdout_engines|int}} holdout engines. K-Means clustering ($k={{regime_fd002.clustering.n_clusters|int}}$, silhouette {{regime_fd002.clustering.silhouette_score|f3}}) prevents cross-condition collapse in an interactive Streamlit app.

---

# 1. Introduction & Problem Statement

## 1.1 Operational Context of Turbofan Maintenance

Commercial aviation propulsion systems operate under strict airworthiness rules where unscheduled engine removals and shop overhauls drive major operating costs and dispatch disruptions. During every flight cycle (takeoff, cruise, and landing), high-pressure compressors, turbines, and bearings accumulate mechanical and thermal degradation until performance drops below safe limits. Maintenance planners must continuously assign every engine in the fleet to one of three actions: remove immediately for shop overhaul (`PULL NOW`), schedule an upcoming shop visit (`PLAN SOON`), or continue normal service (`SAFE TO FLY`).

Translating raw telemetry into timely removals is difficult because identical engine models degrade at different rates depending on initial manufacturing tolerances, ambient conditions, and mission profiles. In the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) `FD001` dataset of {{eda_summary.subsets.FD001.train_engines|int}} run-to-failure engines [1], [2], service lifetimes vary nearly threefold from {{eda_summary.fd001_lifetimes.min|int}} to {{eda_summary.fd001_lifetimes.max|int}} flight cycles (mean {{eda_summary.fd001_lifetimes.mean}}, standard deviation {{eda_summary.fd001_lifetimes.std}} cycles). Neither fixed cycle intervals nor single-point forecasts address both safety and lifecycle economics.

## 1.2 Limitations of Symmetric Point Prediction

Standard prognostic models treat Remaining Useful Life (RUL) estimation as symmetric point regression under Mean Squared Error (MSE) or Mean Absolute Error (MAE). A symmetric point predictor treats over-estimating and under-estimating remaining life equally, ignoring their severe operational asymmetry:

1. **Late Removal (Over-Estimation, $\hat{y} > y$):** Suppose an engine has 10 true cycles remaining, but a point model predicts 25 cycles. Keeping that engine on-wing risks in-flight shutdown, emergency diversion, aircraft-on-ground (AOG) downtime, and secondary hardware damage.
2. **Early Removal (Under-Estimation, $\hat{y} < y$):** Conversely, predicting 12 cycles when 27 remain triggers premature removal, wasting 15 productive flight cycles and inflating maintenance budgets without compromising safety.

Without calibrated uncertainty bounds, planners cannot tune this trade-off. Indeed, on `FD001` `test_last`, the most accurate point regressor in our benchmark (LightGBM, RMSE {{summary.lgbm.test_last.rmse}} cycles) exhibits an uncalibrated late-prediction rate of {{summary.lgbm.test_last.late_rate|pct}}, over-estimating remaining life on more than half of the test fleet.

## 1.3 AeroGuard Problem Statement

**AeroGuard** follows **Path A: Software-Based** (a pure software AI/ML application with an interactive Streamlit interface and zero Path B hardware components) and reframes turbofan prognostics from deterministic point regression to **calibrated, cost-aware sequential decision support**. From sliding 30-cycle windows of 14 informative sensors (plus three operating settings in multi-condition fleets), the system solves three coupled tasks:

1. **Probabilistic Sequence Regression:** Predict seven strictly monotonic RUL quantiles ($\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$) using a Monotonic Quantile 1D-CNN trained under pinball loss.
2. **Conformal Uncertainty Calibration:** Apply split Conformalized Quantile Regression (CQR) [7] on held-out calibration engines to obtain distribution-free calibrated 80% intervals and lower decision quantiles.
3. **Bayes-Optimal Maintenance Decisions:** Convert the planner's asymmetric cost ratio $R \in [1, 20]$ into the optimal quantile $\tau^*(R) = 1 / (1 + R)$, interpolate calibrated lower quantiles into a continuous **Decision RUL**, and output `PULL NOW` ($\le 15$ cycles), `PLAN SOON` ($15$–$40$ cycles), or `SAFE TO FLY` ($> 40$ cycles).

All experiments use the **simulated** NASA C-MAPSS benchmark [1], [2]; AeroGuard is an academic research prototype and is not certified for operational airworthiness decisions.

---

# 2. Real-World Justification

## 2.1 Aviation Maintenance Stakeholders

An engine maintenance recommendation supports four operational groups whose competing constraints must remain transparent:

- **Airline Maintenance / Fleet Reliability Planner (Primary User):** Reviews fleet-wide Decision RUL rankings, adjusts conservatism ratio $R$ according to operational policy, inspects sensor anomalies, and issues removal work orders.
- **Operations Control (Dispatch):** Coordinates aircraft routing and spare-engine positioning; relies on the `PLAN SOON` window ($15 < \text{Decision RUL} \le 40$ cycles) to swap aircraft at primary maintenance bases rather than remote outstations.
- **MRO Workshop:** Schedules hangar bays, tooling, and replacement modules using calibrated 80% uncertainty bounds ($[l, u]$).
- **Safety and Airworthiness Office:** Audits removal policies for zero safety-critical misses (true `PULL NOW` engines flagged as `SAFE TO FLY`) and requires physical sensor attributions explaining every alert.

## 2.2 Operational and Economic Asymmetry

In commercial aviation, late and early removal costs differ sharply. Pulling an engine one cycle prematurely loses one cycle of remaining component life (`POLICY_COST_WASTED_CYCLE = 1.0` cost unit). By contrast, an in-service failure causes emergency flight disruption, AOG recovery logistics, crew reassignment, and potential secondary engine damage—modeled at `POLICY_COST_FAILURE = 150.0` cost units per failure (with sensitivity evaluation across 50, 150, and 500 units).

Because risk tolerance differs across routes, seasons, and spare-engine availability (e.g., ETOPS overwater flights vs. domestic hub networks), fixed safety buffers are inflexible. Expressing policy directly via the cost ratio $R = C_{\text{over}} / C_{\text{under}} \in [1, 20]$ provides an explicit economic lever: at $R = 5$, $\tau^* = 1/(1+5) \approx {{summary.decision.test_last.5.tau}}$, meaning AeroGuard plans with a conservative RUL estimate that true life exceeds with roughly $83.3\%$ probability while quantifying any extra wasted cycles.

## 2.3 Why Machine Learning Over Fixed-Interval Maintenance

Fixed hard-time maintenance rules remove every engine at a uniform cycle limit derived from fleet-wide failure percentiles. This approach fails for two reasons verified in C-MAPSS telemetry:

1. **Wide Unit-to-Unit Lifetime Dispersion:** Within `FD001` alone, lifetimes span {{eda_summary.fd001_lifetimes.min|int}} to {{eda_summary.fd001_lifetimes.max|int}} cycles (median {{eda_summary.fd001_lifetimes.median}} cycles). Setting a fixed cutoff below {{eda_summary.fd001_lifetimes.min|int}} cycles to prevent early failures would prematurely retire healthy engines and sacrifice substantial remaining life on median- and long-lived units.
2. **Multivariate Temporal Signatures and Flight Regimes:** Deterioration emerges gradually across coupled temperatures, pressures, spool speeds, and fuel-flow ratios over multi-cycle windows rather than single-sensor threshold breaches. Furthermore, changing flight altitudes and Mach numbers (`FD002`/`FD004`) shift raw sensor values far more than physical wear. Coupling K-Means regime clustering with normalized temporal convolutions isolates genuine component degradation from ambient flight conditions.

---

# 3. Objectives

Aligned with `AI_Project_Statement.md` and `docs/SPEC.md` §1, AeroGuard defines five measurable objectives:

1. **Sequential Prognostic Accuracy (`FD001` Ladder):** Train Mean, Ridge, LightGBM (point and quantile), MSE 1D-CNN ablation, and 3-seed Quantile 1D-CNN models on 30-cycle, 14-sensor windows. Quantile 1D-CNN median RMSE on `FD001` `test_last` must beat Mean and Ridge baselines and remain competitive with LightGBM, reporting 3-seed mean $\pm$ std honestly.
2. **Calibrated Predictive Intervals:** Guarantee valid uncertainty bounds via a monotonic seven-quantile head plus split CQR on disjoint calibration engines, targeting $75\%$–$85\%$ empirical coverage for the calibrated 80% interval ($[q_{0.10}, q_{0.90}]$) on `FD001` `test_last`.
3. **Asymmetric Cost-Aware Decision Control:** Implement $\tau^*(R) = 1/(1+R)$ and prove via confusion metrics ($R \in \{1, 5, 20\}$) and run-to-failure policy simulation on held-out trajectories that increasing $R$ never increases in-service failures, failures at $R \ge 5$ do not exceed $R = 1$, and safety-critical misses remain minimal.
4. **Cross-Condition Generalization via Regime Clustering:** Measure zero-shot degradation of `FD001` models on `FD002`–`FD004`, then recover multi-regime stability on `FD002` and `FD004` via K-Means ($k = 6$) regime clustering and per-regime standardization fitted strictly on `FD002` training engines.
5. **Explainable CPU-Ready Streamlit Application:** Combine global/local explanations (LightGBM TreeSHAP, CNN permutation importance, local channel occlusion) inside a Streamlit app supporting fleet sorting, engine inspection, CSV uploads, and plan exports under 3 seconds per interaction on CPU.

---

# 4. Problem Definition

Table 1 specifies AeroGuard's users, inputs, algorithms, outputs, and impact prior to implementation, fulfilling the course problem-definition mandate.

| Element | Specification |
|---|---|
| **Problem** | Airline planners must classify each engine as `PULL NOW`, `PLAN SOON`, or `SAFE TO FLY` under asymmetric penalties where late failures far outweigh premature removals. |
| **Users** | **Primary:** Airline maintenance / fleet reliability planner. **Secondary:** Operations control, MRO workshop planners, and airworthiness/safety engineers. |
| **Inputs** | Last 30 flight cycles ($W = 30$) of 14 degradation sensors (`FEATURES_14`) for `FD001`, plus 3 operating settings (`SETTINGS`) for multi-regime `FD002`/`FD004`, and cost ratio $R \in [1, 20]$. |
| **Processing** | Engine-disjoint `70/15/15` split; train-only standardization (or K-Means $k=6$ per-regime scaling); Monotonic Quantile 1D-CNN trained with pinball loss (benchmarked vs. Mean, Ridge, LightGBM, MSE-CNN); split CQR calibration; Bayes-optimal decision interpolation at $\tau^*(R)=1/(1+R)$; SHAP and occlusion attribution. |
| **Outputs** | Median RUL ($\hat{q}_{0.50}$), calibrated 80% interval ($[l, u]$), Decision RUL, color-coded action (`PULL NOW` $\le 15$, `PLAN SOON` $15$–$40$, `SAFE TO FLY` $> 40$), top sensor drivers, and CSV maintenance plan. |
| **Impact** | Minimizes late removals and critical misses with transparent, planner-tuned wasted-life trade-offs and robust cross-condition transfer. |

Formally, at cycle $t$ for engine $i$, AeroGuard maps the normalized telemetry sequence $\mathbf{X}_{i,t} \in \mathbb{R}^{30 \times 14}$ (selected via train-split standardization or per-regime K-Means scaling) and planner cost ratio $R \in [1, 20]$ to a calibrated predictive distribution summary $\{\tilde{q}_\tau\}$. Interpolating the calibrated lower-quantile curve at the Bayes-optimal level $\tau^*(R) = \text{clip}(1/(1+R), 0.05, 0.50)$ produces a conservative Decision RUL $\hat{y}_{\text{dec}}(R)$, which is deterministically discretized via operational safety thresholds into `PULL NOW`, `PLAN SOON`, or `SAFE TO FLY`. Thus, the ML regressor, conformal calibration layer, and cost policy operate as a single cohesive decision pipeline rather than isolated predictors.

---

# 5. Background & Related Work

## 5.1 Gas-Turbine Prognostics and NASA C-MAPSS

Physics-based simulators underpin aerospace Prognostics and Health Management (PHM) benchmarking because real airlines rarely release run-to-failure telemetry. Saxena et al. [1], [2] developed the C-MAPSS turbofan simulation suite (`FD001`–`FD004`) modeling progressive efficiency and flow degradation in HPC and Fan modules across single and six-regime flight envelopes. Heimes [3] introduced piecewise-linear RUL capping (125–130 cycles) so models concentrate capacity on observable wear rather than flat early-life noise. Saxena et al. [1] also defined the asymmetric PHM scoring metric penalizing late errors ($\exp(d/10)-1$) more harshly than early errors ($\exp(-d/13)-1$).

## 5.2 Deep Sequence Convolutions vs. Tabular Ensembles

Babu et al. [4] first applied 1D convolutional neural networks to C-MAPSS multivariate sensor windows, extracting local degradation dynamics directly across time. Li et al. [5] showed that multi-layer 1D-CNNs over 30-cycle windows with RUL capping achieve strong temporal accuracy without handcrafted lag features; AeroGuard builds its CNN backbone in PyTorch [13]. Conversely, tree ensembles—notably LightGBM [8] and Random Forests [10]—alongside regularized Ridge regression in scikit-learn [12] remain highly competitive when supplied with engineered window statistics (mean, standard deviation, linear slope, last value), particularly on compact datasets like `FD001`. AeroGuard compares both paradigms directly rather than relying on an unverified deep-learning assumption.

## 5.3 Quantile Regression, Conformal Calibration, and Decision Theory

Standard point estimators obscure predictive uncertainty. Koenker and Bassett [6] formulated quantile regression using the asymmetric pinball loss to estimate conditional distribution tails directly. Because neural quantile predictions can exhibit quantile crossing or miscalibration out of sample, AeroGuard enforces structural monotonicity via positive `softplus` offsets and applies split Conformalized Quantile Regression (CQR) [7] on disjoint calibration engines for distribution-free finite-sample interval coverage. Minimizing expected linear asymmetric loss $\mathbb{E}[R(\hat{y}-y)^+ + (y-\hat{y})^+]$ recovers the Bayes-optimal quantile $\tau^* = 1/(1+R)$, linking pinball training directly to cost-aware dispatch.

## 5.4 Operating-Regime Clustering and Explainability

Across variable altitudes and Mach regimes (`FD002`, `FD004`), ambient operating shifts dwarf degradation signals. Lloyd's $k$-means clustering [11] in scikit-learn [12] partitions operational settings into discrete flight clusters for per-regime normalization [1], [5]. To audit predictions, AeroGuard pairs exact TreeSHAP [9] for LightGBM with global channel permutation importance and local channel occlusion for the 1D-CNN.

---

# 6. Dataset

## 6.1 Source and Simulation Nature

AeroGuard uses the **NASA C-MAPSS** Turbofan Engine Degradation Simulation Data Set (`FD001`–`FD004`) from NASA Ames Research Center [1], [2]. The 12 verified whitespace-delimited files in `data/raw/` (`train_FD00k.txt`, `test_FD00k.txt`, `RUL_FD00k.txt` for $k=1\dots 4$) are documented in `data/raw/DATA_SOURCE.md`.

> **Simulation Notice:** C-MAPSS consists strictly of **simulated turbofan data**, not operational airline telemetry. Training engines run to failure, whereas test engines stop at arbitrary pre-failure cycles.

## 6.2 Subsets and Fleet Summary Statistics

The dataset combines single vs. six flight conditions and HPC vs. HPC+Fan faults. Table 2 reports exact dimensions and test RUL statistics directly from `reports/metrics/eda_summary.json`.

| Subset | Train Rows | Test Rows | Train Eng. | Test Eng. | Test RUL Min / Mean / Median / Max (cyc) | Regimes | Faults |
|---|---:|---:|---:|---:|---|---:|---|
| `FD001` | {{eda_summary.subsets.FD001.train_rows|int}} | {{eda_summary.subsets.FD001.test_rows|int}} | {{eda_summary.subsets.FD001.train_engines|int}} | {{eda_summary.subsets.FD001.test_engines|int}} | {{eda_summary.test_rul_stats.FD001.min|int}} / {{eda_summary.test_rul_stats.FD001.mean}} / {{eda_summary.test_rul_stats.FD001.median}} / {{eda_summary.test_rul_stats.FD001.max|int}} | 1 | HPC |
| `FD002` | {{eda_summary.subsets.FD002.train_rows|int}} | {{eda_summary.subsets.FD002.test_rows|int}} | {{eda_summary.subsets.FD002.train_engines|int}} | {{eda_summary.subsets.FD002.test_engines|int}} | {{eda_summary.test_rul_stats.FD002.min|int}} / {{eda_summary.test_rul_stats.FD002.mean}} / {{eda_summary.test_rul_stats.FD002.median}} / {{eda_summary.test_rul_stats.FD002.max|int}} | 6 | HPC |
| `FD003` | {{eda_summary.subsets.FD003.train_rows|int}} | {{eda_summary.subsets.FD003.test_rows|int}} | {{eda_summary.subsets.FD003.train_engines|int}} | {{eda_summary.subsets.FD003.test_engines|int}} | {{eda_summary.test_rul_stats.FD003.min|int}} / {{eda_summary.test_rul_stats.FD003.mean}} / {{eda_summary.test_rul_stats.FD003.median}} / {{eda_summary.test_rul_stats.FD003.max|int}} | 1 | HPC+Fan |
| `FD004` | {{eda_summary.subsets.FD004.train_rows|int}} | {{eda_summary.subsets.FD004.test_rows|int}} | {{eda_summary.subsets.FD004.train_engines|int}} | {{eda_summary.subsets.FD004.test_engines|int}} | {{eda_summary.test_rul_stats.FD004.min|int}} / {{eda_summary.test_rul_stats.FD004.mean}} / {{eda_summary.test_rul_stats.FD004.median}} / {{eda_summary.test_rul_stats.FD004.max|int}} | 6 | HPC+Fan |

Across `FD001`'s {{eda_summary.fd001_lifetimes.n_engines|int}} training engines (Figure 1), lifetimes range from {{eda_summary.fd001_lifetimes.min|int}} to {{eda_summary.fd001_lifetimes.max|int}} cycles (mean {{eda_summary.fd001_lifetimes.mean}}, median {{eda_summary.fd001_lifetimes.median}}, std {{eda_summary.fd001_lifetimes.std}}; `train` split only: min {{eda_summary.fd001_lifetimes.train_split.min|int}}, mean {{eda_summary.fd001_lifetimes.train_split.mean}}, median {{eda_summary.fd001_lifetimes.train_split.median}}, max {{eda_summary.fd001_lifetimes.train_split.max|int}}, std {{eda_summary.fd001_lifetimes.train_split.std}}). Conversely, official test series terminate prior to failure: `FD001` test RULs exhibit a median of {{eda_summary.test_rul_stats.FD001.median}} cycles (standard deviation {{eda_summary.test_rul_stats.FD001.std}}), while `FD002`–`FD004` span medians from {{eda_summary.test_rul_stats.FD003.median}} (`FD003`) to {{eda_summary.test_rul_stats.FD004.median}} cycles (`FD004`). Because most truncated test units never enter the `PULL NOW` region ($\le 15$ cycles), run-to-failure policy simulations and live threshold demonstrations require complete holdout trajectories alongside `test_last` evaluation. Figure 2 contrasts `FD001`'s single sea-level cluster near `(0, 0)` against `FD002`'s six discrete operating clusters across altitude (`setting_1`) and Mach (`setting_2`).

![Distribution of FD001 Training Engine Lifetimes](reports/figures/eda_lifetimes_fd001.png)

![Operating Condition Comparison Between FD001 and FD002](reports/figures/eda_settings_fd001_vs_fd002.png)

## 6.3 Column Schema and Physical Sensor Dictionary

Each headerless file contains 26 columns: `engine_id`, `cycle`, three operational settings (`setting_1` altitude, `setting_2` Mach, `setting_3` throttle resolver angle), and 21 sensor channels [2]. Operational settings are excluded from `FD001` models and reserved for `FD002`/`FD004` regime clustering. Table 3 lists all 21 channels and their `FD001` train-split standard deviations.

| Column | Symbol | Description | Unit | `FD001` Train Std | `FD001` |
|---|---|---|---|---:|---|
| `sensor_1` | `T2` | Total temperature at fan inlet | °R | {{eda_summary.fd001_sensor_std_train_split.sensor_1|f3}} | Drop |
| `sensor_2` | `T24` | Total temperature at LPC outlet | °R | {{eda_summary.fd001_sensor_std_train_split.sensor_2|f3}} | Keep |
| `sensor_3` | `T30` | Total temperature at HPC outlet | °R | {{eda_summary.fd001_sensor_std_train_split.sensor_3|f3}} | Keep |
| `sensor_4` | `T50` | Total temperature at LPT outlet | °R | {{eda_summary.fd001_sensor_std_train_split.sensor_4|f3}} | Keep |
| `sensor_5` | `P2` | Pressure at fan inlet | psia | {{eda_summary.fd001_sensor_std_train_split.sensor_5|f3}} | Drop |
| `sensor_6` | `P15` | Total pressure in bypass duct | psia | {{eda_summary.fd001_sensor_std_train_split.sensor_6|f3}} | Drop |
| `sensor_7` | `P30` | Total pressure at HPC outlet | psia | {{eda_summary.fd001_sensor_std_train_split.sensor_7|f3}} | Keep |
| `sensor_8` | `Nf` | Physical fan speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_8|f3}} | Keep |
| `sensor_9` | `Nc` | Physical core speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_9|f3}} | Keep |
| `sensor_10` | `epr` | Engine pressure ratio (`P50/P2`) | – | {{eda_summary.fd001_sensor_std_train_split.sensor_10|f3}} | Drop |
| `sensor_11` | `Ps30` | Static pressure at HPC outlet | psia | {{eda_summary.fd001_sensor_std_train_split.sensor_11|f3}} | Keep |
| `sensor_12` | `phi` | Ratio of fuel flow to `Ps30` | pps/psi | {{eda_summary.fd001_sensor_std_train_split.sensor_12|f3}} | Keep |
| `sensor_13` | `NRf` | Corrected fan speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_13|f3}} | Keep |
| `sensor_14` | `NRc` | Corrected core speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_14|f3}} | Keep |
| `sensor_15` | `BPR` | Bypass ratio | – | {{eda_summary.fd001_sensor_std_train_split.sensor_15|f3}} | Keep |
| `sensor_16` | `farB` | Burner fuel-air ratio | – | {{eda_summary.fd001_sensor_std_train_split.sensor_16|f3}} | Drop |
| `sensor_17` | `htBleed` | Bleed enthalpy | – | {{eda_summary.fd001_sensor_std_train_split.sensor_17|f3}} | Keep |
| `sensor_18` | `Nf_dmd` | Demanded fan speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_18|f3}} | Drop |
| `sensor_19` | `PCNfR_dmd` | Demanded corrected fan speed | rpm | {{eda_summary.fd001_sensor_std_train_split.sensor_19|f3}} | Drop |
| `sensor_20` | `W31` | HPT coolant bleed | lbm/s | {{eda_summary.fd001_sensor_std_train_split.sensor_20|f3}} | Keep |
| `sensor_21` | `W32` | LPT coolant bleed | lbm/s | {{eda_summary.fd001_sensor_std_train_split.sensor_21|f3}} | Keep |

## 6.4 Target Formulation and Capping Rationale

Training/holdout targets follow $y_{\text{raw}}(t) = T_{\max} - t$. Test targets back-compute from `RUL_FD00k.txt` row $i$ (final-cycle RUL $r_i$) via $y_{\text{raw}}(t) = r_i + (T_{\text{last},i} - t)$. Following C-MAPSS literature [3], [4], [5], targets are piecewise-linearly capped at $y = \min(y_{\text{raw}}, \text{RUL\_CAP})$ with $\text{RUL\_CAP} = 125$ cycles (Figure 3). Early healthy cycles show minimal sensor drift, so capping concentrates model capacity on active degradation near the maintenance thresholds ($15$ and $40$ cycles). Primary metrics evaluate capped RUL, with uncapped test RMSE also reported.

![Raw versus Piecewise-Linear Capped RUL Target](reports/figures/eda_rul_target.png)

## 6.5 Train-Only Variance Screening and Degradation Correlations

Evaluated strictly on the `FD001` `train` split ({{eda_summary.splits.FD001.train.engines|int}} engines, {{eda_summary.splits.FD001.train.rows|int}} rows), seven channels have `std < {{eda_summary.std_threshold}}` (Figure 4): sensors 1, 5, 10, 16, 18, and 19 are constant (`0.000`), while `sensor_6` (`P15`, std {{eda_summary.fd001_sensor_std_train_split.sensor_6|f3}}) toggles minimally—justifying `0.01` over `1e-5`. The lowest-variance kept sensor (`sensor_15`) has std {{eda_summary.fd001_sensor_std_train_split.sensor_15|f3}}. These 14 channels (`FEATURES_14`) remain fixed across all subsets.

![FD001 Sensor Standard Deviation on the Train Split](reports/figures/eda_sensor_std_fd001.png)

Figure 5 confirms accelerating late-life sensor drift below 125 cycles, while Figure 6 reports `train`-split Pearson correlations with capped RUL: rising degradation channels `sensor_11` ($r={{eda_summary.fd001_rul_correlations_train_split.sensor_11|f3}}$), `sensor_4` (${{eda_summary.fd001_rul_correlations_train_split.sensor_4|f3}}$), `sensor_15` (${{eda_summary.fd001_rul_correlations_train_split.sensor_15|f3}}$), `sensor_17` (${{eda_summary.fd001_rul_correlations_train_split.sensor_17|f3}}$), `sensor_2` (${{eda_summary.fd001_rul_correlations_train_split.sensor_2|f3}}$), `sensor_3` (${{eda_summary.fd001_rul_correlations_train_split.sensor_3|f3}}$), `sensor_8` (${{eda_summary.fd001_rul_correlations_train_split.sensor_8|f3}}$), `sensor_13` (${{eda_summary.fd001_rul_correlations_train_split.sensor_13|f3}}$), `sensor_9` (${{eda_summary.fd001_rul_correlations_train_split.sensor_9|f3}}$), and `sensor_14` (${{eda_summary.fd001_rul_correlations_train_split.sensor_14|f3}}$); and falling pressure/bleed channels `sensor_12` (${{eda_summary.fd001_rul_correlations_train_split.sensor_12|f3}}$), `sensor_7` (${{eda_summary.fd001_rul_correlations_train_split.sensor_7|f3}}$), `sensor_21` (${{eda_summary.fd001_rul_correlations_train_split.sensor_21|f3}}$), and `sensor_20` (${{eda_summary.fd001_rul_correlations_train_split.sensor_20|f3}}$).

![Raw Sensor Degradation Trajectories Across 14 Retained Channels](reports/figures/eda_sensor_trends_fd001.png)

![Pearson Correlation of Retained Sensors with Capped RUL](reports/figures/eda_rul_correlation_fd001.png)

## 6.6 Engine-Level Splitting and Leakage Controls

To prevent overlapping-window leakage across consecutive cycles, data are partitioned **by `engine_id` only** (`70/15/15`):

- **`FD001` (`splits_fd001.json`):** `train` {{eda_summary.splits.FD001.train.engines|int}} engines ({{eda_summary.splits.FD001.train.rows|int}} rows), `val` {{eda_summary.splits.FD001.val.engines|int}} ({{eda_summary.splits.FD001.val.rows|int}}), `calib` {{eda_summary.splits.FD001.calib.engines|int}} ({{eda_summary.splits.FD001.calib.rows|int}}).
- **`FD002` (`splits_fd002.json`):** `train` {{eda_summary.splits.FD002.train.engines|int}} engines ({{eda_summary.splits.FD002.train.rows|int}} rows), `val` {{eda_summary.splits.FD002.val.engines|int}} ({{eda_summary.splits.FD002.val.rows|int}}), `calib` {{eda_summary.splits.FD002.calib.engines|int}} ({{eda_summary.splits.FD002.calib.rows|int}}).

`train` fits scalers, K-Means clusters, and weights; `val` governs model selection; `calib` fits conformal shifts; `holdout` (`val` $\cup$ `calib`) runs policy simulations; and official `test` sets are reserved strictly for final evaluation.

## 6.7 Known Dataset Limitations

Seven limitations govern result interpretation:

1. **Simulated Physics:** Lacks sensor faults, missing telemetry, and maintenance history.
2. **Small Fleet Size:** `FD001` and `FD003` contain only {{eda_summary.subsets.FD001.train_engines|int}} and {{eda_summary.subsets.FD003.train_engines|int}} training engines respectively.
3. **Unknown Initial Wear:** Engines begin with unobserved manufacturing and wear variations.
4. **Truncated Test Series:** `FD001` test engines stop early (min {{eda_summary.test_rul_stats.FD001.min|int}}, median {{eda_summary.test_rul_stats.FD001.median}} cycles remaining), rarely reaching `PULL NOW`.
5. **Fixed Failure Definition:** Simulator health limits differ from airline removal criteria.
6. **Last-Cycle Test Truth:** `RUL_FD00k.txt` labels only final cycles; earlier cycles are back-computed.
7. **Serial Window Correlation:** Overlapping within-engine windows weaken strict CQR exchangeability across all-cycle evaluations.

---

# 7. Methodology

## 7.1 End-to-End Pipeline Overview

AeroGuard separates **offline model development and verification** from **online operational decision support** so weights, scaling statistics, cluster centroids, and conformal calibration scalars remain frozen and auditable during fleet screening (**Figure 7**). Offline, NASA C-MAPSS ASCII logs [2] flow through engine-disjoint splitting, train-only preprocessing, replicate-left-padded 30-cycle sliding windows, comparative baseline and 1D-CNN training, split Conformalized Quantile Regression (CQR) [7], multi-regime K-Means normalization (`FD002`) [11], and post-hoc explainability (`TreeSHAP`, global channel permutation, and local occlusion) [9], [10].

![Figure 7: End-to-end AeroGuard predictive maintenance pipeline separating offline model training and CQR calibration from online Streamlit fleet decision support.](reports/figures/pipeline_diagram.png)

Online, an engineer selects a fleet engine or uploads validated CSV telemetry in Streamlit (`app.py`). `AeroGuardPredictor` checks numeric integrity, scales the 14 retained sensors with the stored scaler, evaluates seven predictive quantiles via `QuantileCNN`, applies stored CQR shifts, and outputs a cost-aware dispatch decision (`PULL NOW`, `PLAN SOON`, or `SAFE TO FLY`) parameterized by cost ratio $R$.

## 7.2 Engine-Level Splitting and Leakage Controls

Consecutive `30`-cycle windows within an engine share `29` identical rows and belong to the same physical degradation arc. Random row-level or window-level splitting therefore leaks near-duplicate fleet states across splits and underestimates generalization error.

`split_engines` and `get_splits` (`aeroguard/data.py`) enforce **engine-disjoint partitioning** using `SPLIT_FRACTIONS = (0.70, 0.15, 0.15)` seeded with `SEED = 42` (`splits_fd001.json`, `splits_fd002.json`):

- **`FD001`:** `train` `{{eda_summary.splits.FD001.train.engines|int}}` engines (`{{eda_summary.splits.FD001.train.rows|int}}` rows), `val` `{{eda_summary.splits.FD001.val.engines|int}}` (`{{eda_summary.splits.FD001.val.rows|int}}`), and `calib` `{{eda_summary.splits.FD001.calib.engines|int}}` (`{{eda_summary.splits.FD001.calib.rows|int}}`).
- **`FD002`:** `train` `{{eda_summary.splits.FD002.train.engines|int}}` engines (`{{eda_summary.splits.FD002.train.rows|int}}` rows), `val` `{{eda_summary.splits.FD002.val.engines|int}}` (`{{eda_summary.splits.FD002.val.rows|int}}`), and `calib` `{{eda_summary.splits.FD002.calib.engines|int}}` (`{{eda_summary.splits.FD002.calib.rows|int}}`).

Split isolation is strict: `train` fits scalers, K-Means centroids, and model parameters; `val` controls Ridge regularization, tree early stopping, CNN LR scheduling, and global feature ranking; `calib` fits finite-sample CQR shifts [7]; `holdout` (`val` $\cup$ `calib`) runs policy simulations; and official `test` files are touched strictly once for final metric reporting.

## 7.3 Preprocessing: Feature Screening, Target Capping, and Normalization Tracks

Physical telemetry requires domain screening and capped targets before sequence learning [1], [3]:

- **Feature Screening (`FEATURES_14`):** Following C-MAPSS prognostic sensor selection [4], [5] and the variance/monotonicity audit in Section 6.5 (`eda_summary.json`), the three operational settings (`setting_1`, `setting_2`, `setting_3`) and seven constant, discrete, or non-monotonic sensors (`s1`, `s5`, `s6`, `s10`, `s16`, `s18`, `s19`) are excluded, leaving `14` prognostic channels (`s2`, `s3`, `s4`, `s7`, `s8`, `s9`, `s11`, `s12`, `s13`, `s14`, `s15`, `s17`, `s20`, `s21`).
- **Piecewise-Linear RUL Capping (`RUL_CAP = 125`):** Targets are defined as $y = \min(T_{\max,i} - t, 125)$ [3], [5], treating early service as steady healthy operation so model capacity focuses on actionable wear below `125` cycles.
- **Standard Track (`FD001`):** `fit_scaler` (`aeroguard/preprocessing.py`) fits a zero-mean, unit-variance `StandardScaler` [12] on **`train`-split rows only** (`models/fd001/scaler.joblib`) and transforms `val`, `calib`, and `test_FD001`.
- **Regime Track (`FD002`):** Because six altitude/Mach/TRA envelopes mask component wear under global scaling, `FD002` clusters standardized `SETTINGS` via train-fit K-Means (`N_REGIMES = 6`) and applies per-regime `StandardScaler` normalization on `FEATURES_14` (`aeroguard/regime.py`).

## 7.4 Sequence Windowing and Tabular Feature Engineering

Dataset builders `build_standard_dataset`, `build_regime_dataset`, and `build_regime_test_dataset` (`aeroguard/datasets.py`) invoke `make_windows` (`aeroguard/preprocessing.py`) to slice fixed `WINDOW = 30`-cycle trajectories **strictly per `engine_id`**. Short trajectories or truncated test runs ($L < 30$) receive **replicate-left padding**, repeating earliest cycle $x_1$ a total of $30 - L$ times before $x_{1:L}$ to avoid synthetic zero-step shocks. Every window target is the capped RUL at its **last** cycle. Each window feeds dual model interfaces (**Table 4**):

- **Sequence Tensor `(N, 30, 14)`:** Temporal input for `QuantileCNN` and `PointCNN`, preserving curvature and multi-sensor lags.
- **Tabular Summary Matrix `(N, 56)`:** Extracted per window by `window_features` (`aeroguard/features.py`) for Ridge and LightGBM—computing `mean` (level), population `std` (`ddof=0`, jitter), closed-form OLS `slope` over cycle index (drift velocity), and `last` value across all `14` sensors ($14 \times 4 = 56$).

| Representation | Split Track | `train` Engines (Rows) | `val` Engines (Rows) | `calib` Engines (Rows) | Target |
|---|---|---|---|---|---|
| `FD001` Rows | `70/15/15` engine split | `{{eda_summary.splits.FD001.train.engines|int}}` (`{{eda_summary.splits.FD001.train.rows|int}}`) | `{{eda_summary.splits.FD001.val.engines|int}}` (`{{eda_summary.splits.FD001.val.rows|int}}`) | `{{eda_summary.splits.FD001.calib.engines|int}}` (`{{eda_summary.splits.FD001.calib.rows|int}}`) | Last-cycle RUL $\le 125$ |
| `FD002` Rows | `70/15/15` engine split | `{{eda_summary.splits.FD002.train.engines|int}}` (`{{eda_summary.splits.FD002.train.rows|int}}`) | `{{eda_summary.splits.FD002.val.engines|int}}` (`{{eda_summary.splits.FD002.val.rows|int}}`) | `{{eda_summary.splits.FD002.calib.engines|int}}` (`{{eda_summary.splits.FD002.calib.rows|int}}`) | Last-cycle RUL $\le 125$ |
| Sequence Tensor | Replicate-padded 30 cycles | `(N_train, 30, 14)` | `(N_val, 30, 14)` | `(N_calib, 30, 14)` | Last-cycle RUL |
| Tabular Matrix | `mean, std, slope, last` | `(N_train, 56)` | `(N_val, 56)` | `(N_calib, 56)` | Last-cycle RUL |

*Table 4: Engine-level data splits and paired sequence/tabular tensor interfaces.*

---

# 8. Algorithms

Each component is specified by its **Input**, **Output**, and **Aviation Maintenance Role** (**Table 5**).

## 8.1 Tabular Baseline Ladder (`M0`, `M1`, `M2`, `M2q`)

- **Mean Baseline (`M0`, `MeanBaseline`):** *Input:* train capped RUL $y$. *Output:* constant $\bar{y}_{\text{train}}$. *Role:* naive fleet-average floor proving learned telemetry reduces maintenance risk.
- **Ridge Regression (`M1`, `fit_ridge`):** *Input:* tabular vector $x \in \mathbb{R}^{56}$. *Output:* unclipped linear forecast $\hat{y} = w^\top x + b$ with `alpha in {0.1, 1.0, 10.0, 100.0}` selecting `alpha = {{baselines_fd001.best_alpha}}` on `val` RMSE [12]. *Role:* transparent linear drift benchmark.
- **LightGBM Point (`M2`, `grid_search_lgbm` / `fit_lgbm_point`):** *Input:* $x \in \mathbb{R}^{56}$. *Output:* unclipped gradient-boosted tree forecast $\hat{y} \in \mathbb{R}$ [8] (non-negativity clipping is applied only downstream during CQR calibration). *Role:* `grid_search_lgbm` searches `num_leaves in {15, 31}` and `min_child_samples in {20, 50}` via `fit_lgbm_point` with 100-round `val` early stopping, selecting `({{lgbm_fd001.best_params.num_leaves|int}}, {{lgbm_fd001.best_params.min_child_samples|int}})` at `{{lgbm_fd001.best_iteration|int}}` trees to capture sensor threshold interactions and back `TreeSHAP` [9].
- **LightGBM Quantile (`M2q`, `fit_lgbm_quantiles` / `predict_lgbm_quantiles`):** *Input:* $x \in \mathbb{R}^{56}$. *Output:* three quantile regressors trained via pinball loss (`val` early stopping at `{{lgbm_fd001.quantile_best_iterations.q10|int}}`, `{{lgbm_fd001.quantile_best_iterations.q50|int}}`, `{{lgbm_fd001.quantile_best_iterations.q90|int}}` trees) [6], [8], sorted row-wise into $(\hat{q}_{0.10}, \hat{q}_{0.50}, \hat{q}_{0.90})$ at inference by `predict_lgbm_quantiles` (`np.sort(..., axis=1)`). *Role:* tabular `80%` CQR interval benchmark.

## 8.2 Core Model (`M3`): Quantile 1D-CNN (`QuantileCNN`) & `PointCNN` (`M3m`)

- **Input:** Tensor $X \in \mathbb{R}^{B \times 30 \times 14}$, transposed inside `forward` to `(B, 14, 30)` for temporal convolutions.
- **Output:** Seven monotonic quantiles $(\hat{q}_{0.05}, \hat{q}_{0.10}, \hat{q}_{0.25}, \hat{q}_{0.50}, \hat{q}_{0.75}, \hat{q}_{0.90}, \hat{q}_{0.95})$ rescaled to cycles via $\times 125$ (`41,447` trainable parameters: `40,992` backbone + `455` head). Ablation `PointCNN` (`M3m`, `41,057` parameters) keeps the same backbone with a `Linear(64 -> 1)` MSE head.
- **Role:** 1D convolutions capture multi-cycle degradation curvature directly from ordered sensor windows [4], [5], while seven joint quantiles enable continuous cost-ratio adjustment at inference without retraining [6], [13] (**Figure 8**).

![Figure 8: Quantile 1D-CNN (M3) architecture detailing Conv1d feature extraction blocks, pooling, and the softplus monotonic 7-quantile head.](reports/figures/cnn_architecture.png)

The shared `_Backbone` (`40,992` parameters) applies `Conv1d(14->32, k=3, p=1) + BatchNorm1d + ReLU + Dropout(0.2)` $\rightarrow$ `Conv1d(32->64, k=3, p=1) + BatchNorm1d + ReLU + MaxPool1d(2)` $\rightarrow$ `Conv1d(64->128, k=3, p=0) + BatchNorm1d + ReLU + AdaptiveAvgPool1d(1) + Flatten` $\rightarrow$ `Linear(128->64) + ReLU + Dropout(0.2)` to produce a 64-dimensional embedding; `QuantileCNN.head` (`455` parameters) then applies `Linear(64->7)` before cumulative `softplus` offsets enforce quantile monotonicity.

Training scales targets by $y_s = y / 125$ and minimizes mean pinball loss [6] over $\mathcal{T} = \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}$:

$$
L_\tau(y_s, \hat{q}_\tau) = \max\left(\tau (y_s - \hat{q}_\tau),\; (\tau - 1)(y_s - \hat{q}_\tau)\right), \qquad \mathcal{L}(y_s, \hat{q}) = \frac{1}{7}\sum_{\tau \in \mathcal{T}} L_\tau(y_s, \hat{q}_\tau)
$$

To eliminate quantile crossing by construction, raw logits $(m, d_1, \dots, d_6)$ pass through strictly positive offsets $\sigma_+(z) = \ln(1 + e^z)$ (`F.softplus`):

$$
\hat{q}_{0.50} = m, \quad \hat{q}_{0.25} = \hat{q}_{0.50} - \sigma_+(d_1), \quad \hat{q}_{0.10} = \hat{q}_{0.25} - \sigma_+(d_2), \quad \hat{q}_{0.05} = \hat{q}_{0.10} - \sigma_+(d_3)
$$

$$
\hat{q}_{0.75} = \hat{q}_{0.50} + \sigma_+(d_4), \quad \hat{q}_{0.90} = \hat{q}_{0.75} + \sigma_+(d_5), \quad \hat{q}_{0.95} = \hat{q}_{0.90} + \sigma_+(d_6)
$$

This enforces $\hat{q}_{0.05} \le \dots \le \hat{q}_{0.95}$ strictly on every forward pass.

## 8.3 Split Conformalized Quantile Regression (CQR)

- **Input:** Frozen `calib`-split quantiles (`n_calib = {{calibration_fd001.cnn_calibration.n_calib|int}}` windows on `FD001`) and ground-truth capped RUL $y_i$.
- **Output:** Calibrated `80%` interval $[L(x), U(x)]$ plus calibrated lower-tail quantiles $(\tilde{q}_{0.05}, \tilde{q}_{0.10}, \tilde{q}_{0.25})$.
- **Role:** Raw neural quantiles lack finite-sample coverage guarantees; split CQR [7] adds distribution-free safety margins (`CQR_ALPHA = 0.20`) without altering CNN weights:

1. **Two-Sided Interval (`fit_cqr_interval` / `apply_cqr_interval`):** Using $E_i = \max(\hat{q}_{0.10,i} - y_i,\; y_i - \hat{q}_{0.90,i})$ and the `"higher"` order statistic at finite-sample level $p = \min(1, \lceil (n_{\text{calib}} + 1)(1 - \alpha) \rceil / n_{\text{calib}})$, AeroGuard computes $s = \text{Quantile}_p(E_{1:n})$ (`s_interval = {{calibration_fd001.cnn_calibration.s_interval}}` cycles for `QuantileCNN` vs. `{{calibration_fd001.lgbm_calibration.s_interval}}` for `M2q`). Inference via `apply_cqr_interval` returns $L(x) = \max(0, \min(\hat{q}_{0.10} - s, \hat{q}_{0.50}))$ and $U(x) = \max(0, \max(\hat{q}_{0.90} + s, \hat{q}_{0.50}))$.
2. **One-Sided Lower Shifts (`fit_lower_quantile_shifts` / `apply_lower_quantile_shifts`):** For $\tau \in \{0.05, 0.10, 0.25\}$, let $D_i = \hat{q}_{\tau,i} - y_i$ and $s_\tau = \text{Quantile}_{p_\tau}(D_{1:n})$ at $p_\tau = \min(1, \lceil (n_{\text{calib}} + 1)(1 - \tau) \rceil / n_{\text{calib}})$. In `apply_lower_quantile_shifts`, shifted predictions $\tilde{q}_\tau = \hat{q}_\tau - s_\tau$ are clamped downward against $\hat{q}_{0.50}$ ($\tilde{q}_{0.25} \le \hat{q}_{0.50}$, $\tilde{q}_{0.10} \le \tilde{q}_{0.25}$, $\tilde{q}_{0.05} \le \tilde{q}_{0.10}$) and clipped at `0` (`clip_zero=True`, covering all four returned lower-decision curves including $\hat{q}_{0.50}$), preserving $\mathbb{P}(Y < \tilde{q}_\tau) \le \tau$ on the safety boundary.

## 8.4 Bayes-Optimal Cost-Aware Decision Rule (`aeroguard/decision.py`)

- **Input:** Calibrated lower profile $(\tilde{q}_{0.05}, \tilde{q}_{0.10}, \tilde{q}_{0.25}, \hat{q}_{0.50})$ and cost asymmetry ratio $R = C_{\text{late}} / C_{\text{early}} \in [1, 20]$ (default `R = 5.0`).
- **Output:** Optimal decision quantile $\tau^*(R)$, decision RUL $\hat{r}_{\text{dec}}$, and action (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`).
- **Role (Newsvendor Derivation):** Over-predicting RUL by $\hat{r} - Y > 0$ incurs late-failure/AOG cost $R$, while early removal wastes $Y - \hat{r} > 0$ cycles at unit cost $1$. Expected cost is:

$$
\mathcal{J}(\hat{r}) = \mathbb{E}\left[R(\hat{r} - Y)^+ + (Y - \hat{r})^+\right] = R \int_{-\infty}^{\hat{r}} (\hat{r} - y)\,dF_Y(y) + \int_{\hat{r}}^{\infty} (y - \hat{r})\,dF_Y(y)
$$

Differentiating via Leibniz's rule yields:

$$
\mathcal{J}'(\hat{r}) = R\,F_Y(\hat{r}) - \left(1 - F_Y(\hat{r})\right) = (1 + R)\,F_Y(\hat{r}) - 1 = 0 \Rightarrow F_Y(\hat{r}^*) = \frac{1}{1 + R}
$$

Because $\mathcal{J}''(\hat{r}) = (1 + R)f_Y(\hat{r}) \ge 0$, cost is uniquely minimized at $\tau^*(R) = 1 / (1 + R)$, clamped by `decision_quantile` to `[0.05, 0.50]` (`0.167` at `R = 5.0`). `decision_rul` evaluates $\hat{r}_{\text{dec}}$ via ascending `np.interp` over `([0.05, 0.10, 0.25, 0.50], [q05, q10, q25, q50])` and maps thresholds via `action_from_rul` (`aeroguard/decision.py`):

- **`PULL NOW` ($\hat{r}_{\text{dec}} \le 15$ cycles):** Immediate removal / borescope before dispatch.
- **`PLAN SOON` ($15 < \hat{r}_{\text{dec}} \le 40$ cycles):** Schedule shop slot within upcoming checks.
- **`SAFE TO FLY` ($\hat{r}_{\text{dec}} > 40$ cycles):** Healthy margin; routine line monitoring.

| Stage | Method | Input | Output | Aviation Maintenance Role |
|---|---|---|---|---|
| `M0` | `MeanBaseline` | Train $y$ | Constant $\bar{y}_{\text{train}}$ | Naive fleet-average floor |
| `M1` | Ridge (`alpha = {{baselines_fd001.best_alpha}}`) | $(N, 56)$ | Point $\hat{y}$ | Linear drift & level baseline |
| `M2` | LightGBM Point | $(N, 56)$ | Point $\hat{y}$ | Non-linear tree benchmark + `TreeSHAP` |
| `M2q` | LightGBM Quantile | $(N, 56)$ | $(\hat{q}_{0.10}, \hat{q}_{0.50}, \hat{q}_{0.90})$ | Tree CQR benchmark |
| `M3m` | `PointCNN` (MSE) | $(N, 30, 14)$ | Point $\hat{y}$ | Point ablation of quantile head |
| `M3` | `QuantileCNN` | $(N, 30, 14)$ | 7 monotonic quantiles | **Core model:** sequence RUL distribution |
| CQR | Split CQR | `calib` quantiles + $y$ | $[L, U]$ + lower $(\tilde{q}_{0.05}, \tilde{q}_{0.10}, \tilde{q}_{0.25})$ | Finite-sample `80%` coverage + safety tail |
| Regime | K-Means (`k = 6`) | Scaled `SETTINGS` | Cluster `0..5` + per-regime norm | Removes `FD002` flight-envelope shift |
| Decision | Bayes Newsvendor | Lower profile + $R$ | Action class | Minimum expected maintenance cost |

*Table 5: Summary of modeling, calibration, regime clustering, and decision components.*

## 8.5 Multi-Regime Clustering and Normalization (`aeroguard/regime.py`)

- **Input:** `FD002` train-split `SETTINGS` (`{{regime_fd002.clustering.n_train_rows|int}}` rows across `{{regime_fd002.clustering.n_train_engines|int}}` engines).
- **Output:** Deterministic cluster index `0..5` (`N_REGIMES = 6`) and regime-standardized 14-sensor tensors.
- **Role:** `FD002` spans six altitude/Mach/TRA regimes [1], [2]. `fit_regime_model` fits `KMeans(n_clusters=6, n_init=10, random_state=42)` [11], [12] on train-scaled `SETTINGS` (silhouette score `{{regime_fd002.clustering.silhouette_score|f3}}`) and sorts centroids deterministically via `np.lexsort` (`setting_1`, `setting_3`), while `fit_regime_scalers` fits an independent `StandardScaler` per regime on `FEATURES_14`, isolating mechanical wear from flight-condition variance.

## 8.6 Global and Local Explainability (`aeroguard/explain.py`, `aeroguard/explain_report.py`)

- **Input:** `{{explain_fd001.val_samples|int}}` seeded `val` windows for global ranking, plus single-engine windows locally.
- **Output:** Sensor-level `TreeSHAP` importance [9], CNN permutation importance (RMSE gain in cycles over 3 repeats) [10], Spearman correlation ($\rho = {{explain_fd001.spearman_rho|f3}}$, $p = {{explain_fd001.spearman_p|f3}}$), and signed local occlusion deltas $\Delta_j = \hat{q}_{0.50}(X) - \hat{q}_{0.50}(X_{\setminus j})$.
- **Role:** Maintenance engineers require physical attribution before grounding aircraft. `TreeSHAP` sums `mean(|SHAP|)` over each sensor's 4 summary statistics, global permutation shuffles each CNN channel across `val` windows, and local `cnn_occlusion` zeroes standardized channel $j$ (`0.0`, train mean) so negative $\Delta_j < 0$ identifies sensors dragging predicted life **downward** (masking the sensor raises predicted RUL; e.g., HPC outlet static pressure `s11`, LPT outlet temperature `s4`, bypass ratio `s15`).

---

# 9. System Architecture & Workflow

## 9.1 Package Structure and Separation of Concerns

As catalogued in `docs/CODE_MAP.md`, AeroGuard separates configuration, algorithms, CLI drivers, and presentation:

- **Core Library (`aeroguard/`):** `config.py`, `utils.py`, `data.py`, `preprocessing.py`, `features.py`, `regime.py`, `datasets.py`, `metrics.py`, `calibration.py`, `decision.py`, `policy.py`, `explain.py`, `inference.py`, `evaluation.py`, `plotting.py`, and `aeroguard/models/{baselines,lgbm,cnn}.py`—strictly free of `streamlit` imports and network calls.
- **CLI Orchestration (`aeroguard/*.py`, `scripts/*.py`):** Deterministic training/evaluation modules (`train_*.py`, `calibrate.py`, `evaluate_*.py`, `run_policy.py`, `cross_condition.py`, `train_regime.py`, `explain_report.py`, `summarize.py`) orchestrated end-to-end by `scripts/run_all.py`.
- **Presentation (`app.py`, `aeroguard/ui/`):** Modular tabs (`inspector.py`, `fleet.py`, `performance.py`, `about.py`, `sidebar.py`, `components.py`) reading artifacts only.

## 9.2 Offline Training vs. Online Inference Contract

Offline scripts persist exact versioned artifacts under `models/fd001/` (`cnn.pt`, `cnn_mse.pt`, native LightGBM boosters `lgbm_point.txt`, `lgbm_q10.txt`, `lgbm_q50.txt`, `lgbm_q90.txt`, `ridge.joblib`, `scaler.joblib`, `calibration.json`, `lgbm_calibration.json`, `metadata.json`; `MeanBaseline` is evaluated in-memory without serialization) and `models/fd002_regime/` (`cnn.pt`, `lgbm_point.txt`, `settings_scaler.joblib`, `kmeans.joblib`, `regime_scalers.joblib`, `calibration.json`, `metadata.json`). All PyTorch checkpoints convert tensors to CPU before saving.

Online execution runs solely through `AeroGuardPredictor.from_artifacts(...)` (`aeroguard/inference.py`), loading internal checkpoints (`weights_only=False`), enforcing finite inputs (`np.isfinite` in model, calibration, and decision guards) alongside monotonic `QuantileCNN` outputs, applying CQR interval and lower-tail shifts (`apply_cqr_interval`, `apply_lower_quantile_shifts`), and recalculating `decision_rul` and dispatch urgency live whenever cost ratio $R$ changes (**Figure 9**).

![Figure 9: Operational AeroGuard decision flow translating calibrated predictive quantiles and airline cost ratio R into PULL NOW, PLAN SOON, and SAFE TO FLY actions.](reports/figures/decision_flow.png)

## 9.3 Streamlit Application Workflow and Caching

`app.py` renders four operational views backed by rerun-safe caching:

1. **Engine Inspector (`ui/inspector.py`):** Evaluates curated holdout engines or validated CSV uploads (`validate_upload` enforces a 5 MB memory cap, delimiter and 26-column `RAW_COLUMNS` schema checks, numeric coercion with `NaN` rejection, positive strictly increasing cycles, a 500-engine cap, and `< 30`-cycle padding warnings, while downstream inference guards `np.isfinite`), visualizes normalized trajectories and calibrated `[L, U]` RUL bands, surfaces top `cnn_occlusion` drivers, and updates the maintenance badge live with $R \in [1, 20]$.
2. **Fleet Overview (`ui/fleet.py`):** Screens fleet units in batch, ranking aircraft by urgency (`PULL NOW` $\rightarrow$ `PLAN SOON` $\rightarrow$ `SAFE TO FLY`) and decision RUL.
3. **Model Performance (`ui/performance.py`):** Displays pre-verified benchmark JSONs, calibration plots, policy curves, and `FD002` results from `reports/metrics/`.
4. **About & Methodology (`ui/about.py`):** Documents cost derivation, limitations, and artifact provenance.

Because Streamlit reruns top-to-bottom per widget event, `@st.cache_resource` caches `AeroGuardPredictor` across interactions while `@st.cache_data` caches demo fleets (`load_demo_fleet`), per-engine and fleet predictions, local explanations, and `reports/metrics/*.json` tables, keeping slider updates instantaneous on CPU.

---

# 10. Implementation Details

## 10.1 Software Stack and Dependency Pinning

Runtime dependencies are strictly pinned in `requirements.txt` (**Table 6**) alongside `packages.txt` (`libgomp1` OpenMP system library required by LightGBM on Linux/Streamlit Cloud). The verified runtime and cloud-deployment target is **Python 3.12** using CPU PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`, `torch==2.11.0+cpu`), while local GPU training runs on Windows 11 x64 using PyTorch CUDA wheels (`torch==2.11.0+cu128` on an NVIDIA GeForce RTX 5060 Laptop GPU, `8151 MiB` VRAM, driver `592.01`, compute capability `sm_120`) so Streamlit Cloud and test environments execute identically without GPU hardware.

| Package | Pinned Version | Role in AeroGuard Pipeline |
|---|---|---|
| `torch` | `2.11.0` (`+cu128` local) | `QuantileCNN` / `PointCNN` training, pinball loss, CPU inference [13] |
| `numpy` | `2.5.4` | Array windowing, `slope` computation, CQR `higher` quantiles, `np.interp` |
| `pandas` | `3.1.1` | C-MAPSS ingestion (`sep=r"\s+"`), CSV upload validation, summary tables |
| `scipy` | `1.18.1` | Spearman rank correlation (`explain_report.py`) and significance tests |
| `scikit-learn` | `1.9.1` | `StandardScaler`, `Ridge`, `KMeans`, silhouette evaluation [12] |
| `lightgbm` | `4.7.0` | `M2` point & `M2q` quantile baselines, serialized natively as `.txt` boosters via `booster.save_model(...)` [8] |
| `shap` | `0.54.1` | `TreeExplainer` global feature attribution on LightGBM [9] |
| `matplotlib` | `3.11.2` | Publication figures saved headless (`Agg` backend, 150 dpi) |
| `plotly` | `7.1.0` | Interactive Streamlit trajectory, interval, and driver charts |
| `streamlit` | `1.67.0` | Four-tab operational maintenance web interface (`app.py`) |
| `joblib` | `1.6.0` | Persisting `StandardScaler`, K-Means clusterer, and `Ridge` artifacts |
| Dev / QA Tools | `pytest==9.2.0`, `ruff==0.17.4` | Unit/integration/AppTest/browser QA (`pytest-cov==7.1.0`, `playwright==1.65.1`), linting, report/slide build (`pypandoc_binary==1.17`, `python-pptx==1.0.2`) |

*Table 6: Verified runtime dependencies (`requirements.txt`) and development verification stack (`docs/ENVIRONMENT.md`).*

## 10.2 Training and Calibration Hyperparameters

All hyperparameters (**Table 7**) are anchored in `aeroguard/config.py`, model modules, and persisted `metadata.json` files rather than ad-hoc CLI overrides:

| Component | Exact Settings / Search Space | Selection / Stopping Criterion (`val` / `calib`) |
|---|---|---|
| `QuantileCNN` (`M3`) | Adam (`lr = 1e-3`, `weight_decay = 1e-4`), `batch_size = 256`, `max_epochs = 80`, `ReduceLROnPlateau(factor = 0.5, patience = 5)`, `Dropout(0.2)` | Early stop `patience = 12` on `val` pinball loss across `CNN_SEEDS = (42, 7, 2026)`; `FD001` selected seed `{{cnn_fd001.seed|int}}` (`best_epoch = {{cnn_fd001.best_epoch|int}}`, `val_loss = {{cnn_fd001.val_loss}}`) |
| `PointCNN` (`M3m`) | Identical optimizer, LR scheduler, and backbone; MSE on `y / 125`; `SEED = {{cnn_mse_fd001.seed|int}}` | Early stop `patience = 12` on `val` MSE (`best_epoch = {{cnn_mse_fd001.best_epoch|int}}`, `val_loss = {{cnn_mse_fd001.val_loss}}`) |
| `LightGBM` (`M2`, `M2q`) | `lr = 0.05`, `n_estimators = 3000`, `subsample = 0.8` (`freq = 1`), `colsample = 0.8`, `SEED = 42`; grid `{15, 31} x {20, 50}` | 100-round `val` stop; `FD001` selected `({{lgbm_fd001.best_params.num_leaves|int}}, {{lgbm_fd001.best_params.min_child_samples|int}})` at `{{lgbm_fd001.best_iteration|int}}` trees; `M2q` `{{lgbm_fd001.quantile_best_iterations.q10|int}}/{{lgbm_fd001.quantile_best_iterations.q50|int}}/{{lgbm_fd001.quantile_best_iterations.q90|int}}` |
| `Ridge` (`M1`) | Grid `alpha in {0.1, 1.0, 10.0, 100.0}`, `random_state = 42` | Lowest `val` RMSE (`alpha = {{baselines_fd001.best_alpha}}`) |
| `KMeans` (`FD002`) | `n_clusters = {{regime_fd002.clustering.n_clusters|int}}`, `n_init = 10`, `random_state = 42` on train `SETTINGS` | Lexicographic centroid sort (`setting_1`, `setting_3`), train silhouette `{{regime_fd002.clustering.silhouette_score|f3}}` |
| Split CQR | `CQR_ALPHA = 0.20`; lower quantiles `{0.05, 0.10, 0.25}`; `"higher"` quantile rule | Fitted on `calib` (`n_calib = {{calibration_fd001.cnn_calibration.n_calib|int}}`); CNN `s_interval = {{calibration_fd001.cnn_calibration.s_interval}}` vs. LightGBM `{{calibration_fd001.lgbm_calibration.s_interval}}` |

*Table 7: Complete hyperparameter, early stopping, and calibration configuration verified against persisted model metadata.*

## 10.3 Deterministic Reproducibility and Hardware Execution

`set_seed(seed)` (`aeroguard/utils.py`) fixes `PYTHONHASHSEED`, Python `random`, `numpy.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all`, enables `torch.backends.cudnn.deterministic = True`, and disables non-deterministic cuDNN benchmarking. `get_device()` automatically dispatches CNN training to CUDA when available and respects an explicit `AEROGUARD_DEVICE=cpu` environment override for CPU parity validation (`docs/ENVIRONMENT.md`).

Executing the full 17-step pipeline via `scripts/run_all.py` completes end-to-end in `114.68 s` on the RTX 5060 GPU and produces deterministic outputs across repeated clean executions (`0.000000%` maximum relative metric divergence across `250/250` checks spanning all 16 JSON files, with identical SHA-256 checkpoint hashes recorded in `docs/TEST_EVIDENCE.md`). Automated verification gates cover unit, invariance, and Streamlit `AppTest` checks at `89.02%` core package coverage (`88.99%` overall).

## 10.4 Execution Commands (Windows PowerShell)

Run environment check, full 17-step pipeline reproduction, test/lint gates, and local dashboard launch sequentially from the repository root inside `.venv`:

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe scripts\run_all.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m streamlit run app.py
```
---

# 11. Testing & Verification

## 11.1 Test Architecture, Coverage, and Quality Gates

AeroGuard implements an automated test suite of 39 modules and 296 test cases in `tests/` (including core unit/integration suites covering 232 cases in `docs/TEST_EVIDENCE.md` plus report, slide, PDF export, submission ZIP, and demo dry-run suites), verifying constants, ingestion, preprocessing, 56 engineered features, baseline and deep models, CQR calibration, decision policies, operating regimes, cross-condition transfer, explainability, and online inference parity ($< 0.01$ cycles offline divergence across 100 test engines in $< 3.0$ seconds).

Core package coverage (`aeroguard/` excluding UI) reaches **89.02%** (4,971 statements, 546 missed; $\ge 70\%$ threshold met); UI modules (`aeroguard/ui/`) achieve 88.82% (787 statements); overall coverage is 88.99% across 5,758 statements (`pytest-cov`). `ruff check .` reports zero lint violations, and all 79 files pass formatting verification (`ruff format --check .`).

## 11.2 Interactive Testing, Edge Cases, and Scenarios

Headless testing via `AppTest` (`tests/test_app.py`, 15 tests, 19.10s) verifies all 4 tabs, HTML badges, risk sliders ($R \in [1, 20]$), failure costs ($C_{\text{fail}} \in \{50, 150, 500\}$), and missing-file fallbacks with zero exceptions. Ingestion hardening (`tests/test_upload_cases.py`, 16 tests, 3.98s) enforces the 5 MB limit, 26-column schema, delimiter detection, non-numeric rejection, descending cycle checks, and $< 30$-cycle left padding.

Six operational scenarios from SPEC §15 evaluated in `docs/TEST_EVIDENCE.md` confirm reliability (Table 8):

| Scenario | Input | Expected | Observed Outcome | Status |
|---|---|---|---|---|
| 1. Early-life | Holdout 7 cycle 1 ($R=5$) | `SAFE TO FLY` | $\text{Decision RUL} = 124.55$ cyc ($\hat{q}_{0.50} = 135.07$, $[121.14, 154.33]$ cyc) | PASS |
| 2. Terminal | Holdout 7 cycle 259 ($R=5$) | `PULL NOW` | $0.00$ cyc ($\hat{q}_{0.50} = 3.54$, $[0.00, 23.42]$ cyc) | PASS |
| 3. Monotone $R$ | 100 test engines ($R \in [1, 20]$) | Monotone | Monotone across 100 engines (`PULL` $10 \rightarrow 24$, `SAFE` $76 \rightarrow 61$; 0 violations) | PASS |
| 4. Malformed CSV | Missing column / text in numeric | Rejection | Rejected: `Missing column: sensor_11` and `non-numeric: sensor_2` | PASS |
| 5. Fleet rank | 100 test engines ($R=5$) | Ascending sort | Sorted: $0.00$ to $108.51$ cyc (69 SAFE, 12 PLAN, 19 PULL) | PASS |
| 6. Regime FD004 | FD004 fleet (248 engines, $R=5$) | Finite sort | Finite and sorted (202 SAFE, 12 PLAN, 34 PULL) | PASS |

*Table 8: Scenario tests confirming system reliability under operational edge cases.*

Pipeline reproducibility via `scripts/run_all.py` (RTX 5060 GPU, 114.68s runtime, 17 steps) verified 250/250 metric matches ($0.000000\%$ relative divergence) and identical checkpoint hashes (`cnn.pt`, `cnn_mse.pt`, `models/fd002_regime/cnn.pt`).

---

# 12. Results & Performance Evaluation

## 12.1 Quantitative Model Benchmarks on NASA C-MAPSS FD001

AeroGuard evaluates five model families on the 100 NASA C-MAPSS FD001 test engines (`test_last`) using terminal 30-cycle windows: Mean Baseline ($M_0$), Ridge ($M_1$), LightGBM Point ($M_2$), LightGBM Multi-Quantile ($M_{2q}$), Quantile 1D-CNN ($M_3$), and MSE 1D-CNN ($M_{3m}$). Performance metrics are compiled in Table 9:

{{table:model_comparison_fd001}}

*Table 9: Performance benchmark across baseline, gradient boosted tree, and deep convolutional models on NASA C-MAPSS FD001 test_last engines.*

![Figure 10: Quantile 1D-CNN predicted vs. true RUL on FD001 test engines with calibrated 80% intervals.](reports/figures/cnn_pred_vs_true_fd001.png)

![Figure 11: LightGBM point model predicted vs. true RUL on FD001 test engines.](reports/figures/lgbm_pred_vs_true_fd001.png)

![Figure 12: Residual error distribution for Quantile 1D-CNN on FD001 test engines (44.0% late rate).](reports/figures/cnn_error_hist_fd001.png)

LightGBM ($M_2$) achieves lowest point RMSE (`{{summary.lgbm.test_last.rmse}}` cyc) and MAE (`{{summary.lgbm.test_last.mae}}` cyc) vs. Ridge (`{{summary.ridge.test_last.rmse}}` cyc) and Quantile 1D-CNN (`{{summary.cnn_quantile.test_last.rmse}}` cyc). On asymmetric NASA scoring, LightGBM scores `{{summary.lgbm.test_last.nasa_score_sum}}`, Ridge scores `{{summary.ridge.test_last.nasa_score_sum}}`, and Quantile 1D-CNN scores `{{summary.cnn_quantile.test_last.nasa_score_sum}}` (Table 9).

Multi-quantile training ($M_3$) outperforms MSE training ($M_{3m}$): test RMSE is `{{summary.cnn_quantile.test_last.rmse}}` vs. `{{summary.cnn_mse.test_last.rmse}}` cycles with 6.4x lower NASA penalty (`{{summary.cnn_quantile.test_last.nasa_score_sum}}` vs. `{{summary.cnn_mse.test_last.nasa_score_sum}}`). Quantile 1D-CNN exhibits a test late rate of `{{summary.cnn_quantile.test_last.late_rate|pct}}` vs. `{{summary.lgbm.test_last.late_rate|pct}}` for LightGBM and `{{summary.cnn_mse.test_last.late_rate|pct}}` for MSE CNN. Across seeds 42, 7, 2026 (Table 10), Quantile 1D-CNN achieves mean RMSE `{{summary.cnn_seeds.aggregate.rmse.mean}}` cyc ($\sigma = {{summary.cnn_seeds.aggregate.rmse.std}}$); seed 7 was deployed (`{{summary.cnn_quantile.test_last.rmse}}` RMSE, `{{summary.cnn_quantile.test_last.nasa_score_sum}}` NASA penalty; Figure 13).

{{table:cnn_seeds_fd001}}

*Table 10: Multi-seed training stability of the Quantile 1D-CNN across seeds 42, 7, and 2026.*

![Figure 13: Training and validation loss trajectories across 20 epochs for Quantile 1D-CNN on FD001.](reports/figures/cnn_training_curves_fd001.png)

## 12.2 Conformal Uncertainty Calibration (CQR)

Table 11 evaluates raw versus calibrated 80% prediction intervals across validation, test-last, and test-all splits:

{{table:interval_comparison_fd001}}

*Table 11: Prediction interval coverage and mean width before and after Conformalized Quantile Regression (CQR).*

![Figure 14: Empirical prediction interval coverage and width before and after CQR calibration.](reports/figures/calibration_coverage_fd001.png)

![Figure 15: Quantile reliability curves evaluating nominal vs. empirical quantile coverage on FD001.](reports/figures/quantile_reliability_fd001.png)

Split CQR guarantees finite-sample coverage across both models: for Quantile 1D-CNN, raw 80% coverage on `test_last` was `{{summary.cnn_quantile.test_last.coverage|pct}}` (width `{{summary.cnn_quantile.test_last.mean_width}}` cycles), and CQR ($s_{\text{interval}} = 1.8597$) raises empirical coverage to `{{summary.cnn_quantile.test_last.coverage_calibrated|pct}}` (`{{summary.cnn_quantile.test_last.mean_width_calibrated}}` cycles width). For LightGBM, raw intervals suffered from severe under-coverage (`{{summary.lgbm_quantile.test_last.coverage|pct}}` on `test_last`, 64.7% on val, 62.0% on test_all); CQR ($s_{\text{interval}} = 2.2063$) corrects this under-coverage to `{{summary.lgbm_quantile.test_last.coverage_calibrated|pct}}` (`{{summary.lgbm_quantile.test_last.mean_width_calibrated}}` cycles width).

## 12.3 Cost-Aware Maintenance Decisions

Table 12 evaluates maintenance classification on test-last engines and full holdout engine trajectories across cost ratios $R \in \{1, 5, 20\}$:

{{table:decision_fd001}}

*Table 12: Decision classification metrics across cost ratios R on test-last and holdout engines.*

![Figure 16: Confusion matrices for maintenance action classification across cost ratios R in {1, 5, 20}.](reports/figures/decision_confusion_fd001.png)

![Figure 17: Operational action shares and decision RUL late rate as a function of cost ratio R.](reports/figures/decision_vs_R_fd001.png)

Increasing $R$ from 1 to 5 to 20 lowers $\tau^*(R) = 1/(1+R)$ from $0.50$ to $0.1667$ to $0.05$, suppressing test late rate from `{{summary.decision.test_last.1.late_rate|pct}}` ($R=1$) to `{{summary.decision.test_last.5.late_rate|pct}}` ($R=5$) and `{{summary.decision.test_last.20.late_rate|pct}}` ($R=20$). Concurrently, `PULL NOW` recall rises from `{{summary.decision.test_last.1.pull_now_recall|pct}}` to `{{summary.decision.test_last.5.pull_now_recall|pct}}` and `{{summary.decision.test_last.20.pull_now_recall|pct}}`, exceeding LightGBM point (`{{summary.decision.test_last.lgbm.pull_now_recall|pct}}`). Critical miss rate is `{{summary.decision.test_last.1.critical_miss_rate|pct}}` across all $R$.

## 12.4 Operational Run-to-Failure Policy Simulation

Table 13 reports run-to-failure policy simulation across 30 holdout engines walked from cycle 1 to terminal failure cycle $T$:

{{table:policy_fd001}}

*Table 13: Operational run-to-failure maintenance simulation across 30 holdout engines.*

![Figure 18: Total maintenance policy cost vs. cost ratio R across failure penalty levels CF.](reports/figures/policy_cost_fd001.png)

![Figure 19: Trade-off between mean wasted cycles per engine and in-service failure risk.](reports/figures/policy_tradeoff_fd001.png)

![Figure 20: Full run-to-failure RUL trajectories, calibrated intervals, and removal points for holdout engines.](reports/figures/cnn_engine_trajectories_fd001.png)

Across 30 holdout engines, Quantile 1D-CNN triggered removals with 0 failures (`{{summary.policy.by_r.1.failures|int}}` at $R \in \{1, 5, 20\}$), matching Oracle and LightGBM point (0 failures). Conservatism trades off wasted life: mean wasted cycles rise from `{{summary.policy.by_r.1.mean_wasted_cycles}}` ($R=1$) to `{{summary.policy.by_r.5.mean_wasted_cycles}}` ($R=5$) and `{{summary.policy.by_r.20.mean_wasted_cycles}}` ($R=20$). At $R=1$, the policy achieves near-oracle efficiency: `{{summary.policy.by_r.1.mean_wasted_cycles}}` cycles vs. `{{summary.policy.comparators.oracle.mean_wasted_cycles}}` Oracle. Total policy cost is minimized at $R^*=1$ (`{{summary.policy.by_r.1.total_cost|int}}` vs. `{{summary.policy.by_r.5.total_cost|int}}` at $R=5$).

## 12.5 Cross-Condition Transfer Experiments (X1 & X2)

![Figure 21: Cross-condition zero-shot transfer (X1) RMSE and NASA score across FD001-FD004.](reports/figures/cross_condition_zero_shot.png)

![Figure 22: Severe distribution shift of standardized sensor 11 (Ps30) applying FD001 scaler to FD002.](reports/figures/domain_shift_sensor11.png)

![Figure 23: K-Means operating regime clustering on FD002 flight settings identifying 6 flight envelopes.](reports/figures/regime_clusters_fd002.png)

![Figure 24: Performance recovery under regime-aware transfer (X2) vs. zero-shot collapse.](reports/figures/cross_condition_comparison.png)

Zero-shot transfer (X1) collapses on multi-regime engines: on FD002 (6 regimes), LightGBM RMSE rises to 48.5692 cycles, while Quantile 1D-CNN breaks (7563.0602 cycles RMSE, 0.0% coverage, infinite NASA score), caused by standardized `sensor_11` (Ps30) shifting from mean -0.0487 to -17.0093 (excursions to -42.62; Figure 22).

Regime-aware transfer (X2) via K-Means ($K = {{regime_fd002.clustering.n_clusters|int}}$, silhouette `{{regime_fd002.clustering.silhouette_score|f3}}`) and per-regime scaling resolves this collapse: Quantile 1D-CNN test RMSE drops to 16.9555 cycles on FD002 (89.58% coverage), and LightGBM recovers to 14.2331 cycles. On FD004, Quantile 1D-CNN achieves 38.6602 cycles RMSE (vs. 7548.3704 zero-shot) with 65.73% coverage; the residual gap reflects the unseen HPC fault absent from FD002.

## 12.6 Model Interpretability & Explainability

![Figure 25: SHAP beeswarm summary plot for LightGBM on FD001 validation windows.](reports/figures/shap_summary_fd001.png)

![Figure 26: Aggregated SHAP feature importance per sensor channel for LightGBM.](reports/figures/shap_sensor_importance_fd001.png)

![Figure 27: Quantile 1D-CNN channel-permutation feature importance on FD001 validation windows.](reports/figures/cnn_permutation_importance_fd001.png)

![Figure 28: Sensor importance ranking comparison between LightGBM SHAP and CNN permutation.](reports/figures/importance_comparison_fd001.png)

Both LightGBM (Tree SHAP) and Quantile 1D-CNN (permutation importance) identify `sensor_4` (T50) as the top degradation indicator: `sensor_4` contributes `{{explain_fd001.lgbm_sensor_importance.sensor_4}}` mean $|SHAP|$ cycles in LightGBM and causes a `{{explain_fd001.cnn_sensor_importance.sensor_4}}` cycle RMSE increase under CNN permutation. LightGBM highlights `sensor_11` (`{{explain_fd001.lgbm_sensor_importance.sensor_11}}` cyc), `sensor_3` (`{{explain_fd001.lgbm_sensor_importance.sensor_3}}` cyc), and `sensor_17` (`{{explain_fd001.lgbm_sensor_importance.sensor_17}}` cyc). Quantile 1D-CNN emphasizes `sensor_14` (`{{explain_fd001.cnn_sensor_importance.sensor_14}}` cyc), `sensor_17` (`{{explain_fd001.cnn_sensor_importance.sensor_17}}` cyc), and `sensor_21` (`{{explain_fd001.cnn_sensor_importance.sensor_21}}` cyc). Rank correlation $\rho = {{explain_fd001.spearman_rho|f3}}$ ($p = {{explain_fd001.spearman_p|f3}}$) shows divergence on secondary noise channels while converging on core thermodynamic degradation.

## 12.7 Qualitative System Evaluation & Streamlit Walkthrough

The AeroGuard Streamlit application provides an intuitive four-tab interface for fleet maintenance decision support (Figures 29–39):

![Figure 29: Engine Inspector showing SAFE TO FLY with calibrated intervals.](reports/screenshots/01_inspector_safe.png)

![Figure 30: Engine Inspector showing PLAN SOON maintenance advisory.](reports/screenshots/02_inspector_plan.png)

![Figure 31: Engine Inspector showing PULL NOW critical alert.](reports/screenshots/03_inspector_pull.png)

![Figure 32: Cost slider at R=1.0.](reports/screenshots/04_slider_R1.png)

![Figure 33: Cost slider at conservative R=20.0.](reports/screenshots/05_slider_R20.png)

![Figure 34: Fleet Overview tab with fleet ranking and action distribution.](reports/screenshots/06_fleet_overview.png)

![Figure 35: Model Performance tab with offline benchmarks and reliability curves.](reports/screenshots/07_model_performance.png)

![Figure 36: Policy Simulation tab with cost curves and trajectory plots.](reports/screenshots/08_policy_simulation.png)

![Figure 37: Sensor Data Upload confirming successful validation.](reports/screenshots/09_upload_success.png)

![Figure 38: Sensor Data Upload displaying input validation error message.](reports/screenshots/10_upload_error.png)

![Figure 39: How It Works tab documenting derivations and team details.](reports/screenshots/11_how_it_works.png)

Holdout Engine 7 illustrates operational progression: at cycle 1, predicted median RUL is $135.07$ cycles and decision RUL is $124.55$ cycles (`SAFE TO FLY`, Figure 29). At cycle 178, degradation drops decision RUL to $39.2$ cycles (`PLAN SOON`, Figure 30). At cycle 259, decision RUL reaches $0.00$ cycles, triggering `PULL NOW` (Figure 31).

---

# 13. Discussion: Comparative Model Evaluation

Evaluating whether the deep Quantile 1D-CNN adds value over LightGBM reveals complementary trade-offs:
1. **Point Precision:** LightGBM wins on engineered summary features (RMSE `{{summary.lgbm.test_last.rmse}}` vs. `{{summary.cnn_quantile.test_last.rmse}}` cyc; NASA penalty `{{summary.lgbm.test_last.nasa_score_sum}}` vs. `{{summary.cnn_quantile.test_last.nasa_score_sum}}`).
2. **Late Estimation Risk:** Quantile 1D-CNN achieves a lower uncalibrated late rate (`{{summary.cnn_quantile.test_last.late_rate|pct}}` vs. `{{summary.lgbm.test_last.late_rate|pct}}`), mitigating hazardous over-estimation.
3. **Monotonicity:** Quantile 1D-CNN natively outputs seven non-crossing quantiles via softplus monotonicity ($41,447$ parameters).
4. **Calibration:** Raw LightGBM quantiles under-covered (`{{summary.lgbm_quantile.test_last.coverage|pct}}`, $s = 2.2063$); CNN raw coverage was `{{summary.cnn_quantile.test_last.coverage|pct}}` ($s = 1.8597$).
5. **Decisions:** Under $\tau^*(R) = 1/(1+R)$, Quantile 1D-CNN achieves 100% `PULL NOW` recall at $R \ge 5$ with zero critical misses and near-oracle efficiency (16.17 vs. 15.00 cycles).
6. **Efficiency:** LightGBM trains in 6.05s on CPU; CNN trains in 22.46s on GPU. Both run in $< 1$ ms online.

**Conclusion:** LightGBM excels at tabular point accuracy; Quantile 1D-CNN excels in safety-critical properties and automated temporal representation learning. AeroGuard deploys both side-by-side.

---

# 14. Limitations & Threat Analysis

1. **Synthetic Data:** C-MAPSS simulation omits real-world phenomena (dust, volcanic ash, de-icing contamination, overhaul resets).
2. **Discrete Sampling:** 1-cycle sampling differs from 1–10 Hz continuous telemetry requiring dynamic windowing.
3. **Fixed Thresholds:** Piecewise-linear 125-cycle cap and 30-cycle window length [3] may not match varying real degradation onsets.
4. **Exchangeability in CQR:** Conformal coverage guarantees require exchangeability, which collapses under unmodeled operational shifts (Experiment X1).
5. **Simulation Assumptions:** Run-to-failure simulation reuses holdout trajectories (official test sets are truncated prior to failure) and assumes zero logistics lead time.

---

# 15. Conclusion & Future Directions

## 15.1 Summary of Contributions

AeroGuard delivers an end-to-end, cost-aware predictive maintenance system for turbofans, combining a multi-quantile 1D-CNN (44.0% late rate), Conformalized Quantile Regression (80% coverage), an asymmetric Newsvendor policy (`PULL NOW`, `PLAN SOON`, `SAFE TO FLY`), K-Means regime adaptation, and a production Streamlit dashboard verified with 89.02% core test coverage and deterministic reproducibility.

## 15.2 Future Work

Key directions include physics-informed neural networks (PINNs), high-frequency continuous telemetry streams, joint fleet-airframe maintenance scheduling, and online conformal tracking.

---

# References

1. A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," *Int. Conf. on Prognostics and Health Management (PHM)*, 2008.
2. A. Saxena, K. Goebel, "Turbofan Engine Degradation Simulation Data Set," NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA, 2008.
3. F. O. Heimes, "Recurrent neural networks for remaining useful life estimation," *Int. Conf. on Prognostics and Health Management (PHM)*, 2008.
4. G. S. Babu, P. Zhao, X.-L. Li, "Deep convolutional neural network based regression approach for estimation of remaining useful life," *DASFAA 2016*, LNCS 9642, pp. 214–228.
5. X. Li, Q. Ding, J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution neural networks," *Reliability Engineering & System Safety*, vol. 172, pp. 1–11, 2018.
6. R. Koenker, G. Bassett, "Regression quantiles," *Econometrica*, vol. 46, no. 1, pp. 33–50, 1978.
7. Y. Romano, E. Patterson, E. Candès, "Conformalized quantile regression," *NeurIPS*, 2019.
8. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 2017.
9. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
10. L. Breiman, "Random forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.
11. S. Lloyd, "Least squares quantization in PCM," *IEEE Trans. Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.
12. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
13. A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," *NeurIPS*, 2019.

---

# Appendix A: Course Statement Compliance Matrix

| Course Requirement | Where Satisfied | Evidence |
|---|---|---|
| 0. Selected Path (Path A: Software-Based) | Pure software AI/ML app with Streamlit UI (no Path B hardware) | Title Page, Section 1.3; `docs/TEAM.md` |
| 1. Core ML/NN dependency | Quantile 1D-CNN, LightGBM, Ridge, K-Means | Section 8; `aeroguard/models/` |
| 2. Use case justification | Asymmetric costs in commercial turbofan maintenance | Section 2; `docs/SPEC.md` §1 |
| 3. Dataset documented | C-MAPSS 4 subsets, 21 sensors, 14 features, capped RUL | Section 6; `docs/DATASET.md` |
| 4. Pipeline & metrics | 17-step pipeline; RMSE, NASA score, CQR, policy cost | Sections 7, 11, 12; `summary.json` |
| 5. Streamlit app | 4-tab app with Inspector, Fleet, Performance, About; deployed on Streamlit Community Cloud | Section 12.7, Figures 29–39; `test_app.py`; https://aeroguard-ai2002-group10.streamlit.app/ |
| 6. Measurable targets | RMSE $< 18$, late rate $< 50\%$, 80% coverage, 0 misses | Section 3; `docs/SPEC.md` §1 |
| 7. Tested with inputs | 6 operational scenarios (healthy, terminal, malformed) | Section 11.2, Table 8; `TEST_EVIDENCE.md` |
| 8. Code quality | Flat package, Google docstrings, type hints, PEP 8 | Section 9; `docs/CODE_MAP.md`; `ruff check` |
| 9. Technical report | Comprehensive report covering problem, methods, results | Sections 1–15, Appendices A–D |
| 10. Presentation slides | Slide deck covering all required course topics | `slides/build_slides.py` |
| 11. Evaluation evidence | 16 JSON metrics, 31 figures, 11 screenshots, tables; executed notebook that recomputes every headline metric and checks it against the saved values | `reports/metrics/`, `figures/`, `tables/`; `notebooks/AeroGuard_Evaluation.ipynb` |
| 12. Live demonstration | Interactive demo script with offline execution capability; two exhibition videos (promotional teaser and feature showcase) | `docs/DEMO_SCRIPT.md`; `app.py`; `video/` |

---

# Appendix B: Execution and Reproduction Guide

To reproduce all results, execute automated test suites, and launch the interactive dashboard on Windows 11 (PowerShell):

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe scripts\run_all.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

# Appendix C: Team Contributions

| Member | Roll Number | Role | Key Contributions |
|---|---|---|---|
| **Jaweria Abdul Hameed** | 24i-3025 | Data & Baselines | C-MAPSS ingestion, splits, 56 features, Mean/Ridge/LightGBM benchmarks, SHAP attributions. |
| **Mohsin Khan** | 24i-3135 | Deep Learning & Uncertainty | Quantile 1D-CNN, monotonic head, MSE ablation, CQR calibration, regime clustering, cross-condition transfer. |
| **Abdul Rafay Jamil** | 24i-3177 | App & Reporting | Streamlit app (4 tabs), AppTest suite, upload validation, scenarios, pipeline runner, report, slides. |

### Formal Contribution Statements

- **Jaweria Abdul Hameed** was responsible for data engineering and tabular benchmarks (LightGBM, SHAP).
- **Mohsin Khan** was responsible for deep learning and uncertainty (1D-CNN, calibration, stress tests).
- **Abdul Rafay Jamil** was responsible for the Streamlit app, report & slides.

---

# Appendix D: Statement on Tools and AI Coding Assistance

In accordance with academic integrity guidelines, the team discloses the following tools utilized:
1. **Software Libraries:** Python 3.12 with PyTorch (`2.11.0+cpu`/`+cu128`), LightGBM (`4.7.0`), scikit-learn (`1.9.1`), SHAP (`0.54.1`), pandas (`3.1.1`), matplotlib (`3.11.2`), Streamlit (`1.67.0`), pytest (`9.2.0`), and ruff (`0.17.4`).
2. **AI Assistance:** LLM assistants served under supervision as pair programmers for boilerplate and automation. Formulations ($\tau^*(R) = 1/(1+R)$, CQR), architectures, and evaluations were designed and verified by the authors (`AI_Project_Statement.md`, `docs/SPEC.md`).
