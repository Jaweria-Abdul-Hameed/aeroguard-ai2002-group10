# {{team:Project}}

**Course:** {{team:Course}}  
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

**AeroGuard** reframes turbofan prognostics from deterministic point regression to **calibrated, cost-aware sequential decision support**. From sliding 30-cycle windows of 14 informative sensors (plus three operating settings in multi-condition fleets), the system solves three coupled tasks:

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
