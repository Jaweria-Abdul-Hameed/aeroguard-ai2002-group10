# AeroGuard — Technical Specification (Single Source of Truth)

> **Authority.** This file is the binding technical specification for AeroGuard.
> `Our-idea-AeroGuard.md` is the original proposal and is kept for history only.
> Where the two differ, **this file wins**. Where this file and `AI_Project_Statement.md`
> (course rules) differ, **the course rules win**.
> Agents must not change this file unless a task explicitly says so. Any deviation an agent
> is forced to make must be recorded in `docs/DECISIONS.md`.

Version: 1.0 · Created: 11 Nov 2026 · Final submission: **06 Dec 2026** · Demo: 07–09 Dec 2026

---

## 1. Problem definition

| Item | Specification |
|---|---|
| Real-world problem | An airline maintenance planner must decide, for every engine in the fleet, whether to remove it for shop maintenance now, schedule removal soon, or keep it flying. Removing too late risks in-service failure (very expensive, safety-critical); removing too early wastes remaining component life (moderately expensive). |
| Primary user | Airline maintenance / fleet reliability planner |
| Secondary stakeholders | Airline operations control (aircraft availability), MRO workshop (shop-visit scheduling), safety/airworthiness office |
| Input | Last 30 flight cycles of telemetry for one engine: 14 informative sensor channels (FD001 track), plus the 3 operating settings (used only by the regime-aware track) |
| ML task | Supervised sequence regression of Remaining Useful Life (RUL, in flight cycles) with **quantile outputs** (probabilistic regression), plus **K-Means clustering** of operating regimes for the cross-condition track |
| Output | Median RUL estimate, calibrated 80 % prediction interval, cost-aware decision RUL, operational action |
| Decision supported | `PULL NOW` / `PLAN SOON` / `SAFE TO FLY` |
| Measurable success criteria | (a) CNN test RMSE on FD001 beats the mean baseline and Ridge, and is competitive with LightGBM; (b) calibrated 80 % interval reaches 75–85 % empirical coverage on the FD001 test set; (c) in the run-to-failure policy simulation, increasing the cost ratio R never increases the number of in-service failures, and at R ≥ 5 failures are ≤ the R = 1 policy; (d) the Streamlit app runs end-to-end with representative inputs. |
| Expected impact | Fewer late (unsafe) removals at a controlled, quantified cost in wasted engine life. |

Terminology: always say **"cycles"** (one cycle = one flight). The three actions are exactly
`PULL NOW`, `PLAN SOON`, `SAFE TO FLY` (the phrase "KEEP FLYING" from the old proposal is retired).

---

## 2. Changes vs. the original proposal (and why)

| # | Change | Reason |
|---|---|---|
| C1 | Timeline re-planned to start 11 Nov 2026 (see `tasklist.md`). | Original Oct milestones have passed. |
| C2 | CNN predicts **7 quantiles** τ ∈ {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95} through a **monotonic head** (no quantile crossing). | Three independent heads can cross (q10 > q50), which breaks the decision rule. More quantiles let the cost slider act smoothly over its full range. |
| C3 | Decision rule uses the **Bayes-optimal quantile** τ*(R) = 1 / (1 + R) instead of the heuristic w = (R−1)/(R+1). | Under linear asymmetric cost (each cycle of over-estimation costs R, each cycle of under-estimation costs 1), the cost-minimising point estimate is the τ*-quantile of the predictive distribution (the classic "newsvendor" result). This is a defensible, textbook justification for the viva. |
| C4 | Intervals calibrated with **Conformalized Quantile Regression (CQR)** on a dedicated calibration split (engine split 70/15/15). | The original "add s if coverage is low" was ad hoc and reused validation data. CQR gives a finite-sample coverage guarantee (under exchangeability). |
| C5 | Cross-condition study split into **X1 zero-shot** (FD001 model → FD002/FD003/FD004, expected to fail) and **X2 regime-aware** (K-Means regime clustering + per-regime normalisation, trained on FD002, tested on FD002 and FD004). | A model trained on single-condition FD001 cannot learn to normalise six regimes, so the original test only shows failure. X2 shows the failure *and* the fix, and adds a second ML technique (clustering). |
| C6 | "Cost-aware" is **measured**: action-level confusion matrices, critical-miss rate, and a **run-to-failure policy simulation** (failures vs. wasted cycles vs. R). | The original only asserted that the slider helps. The course demands measurable results. |
| C7 | Added **Ridge** baseline and **LightGBM quantile** models; CNN trained with **3 seeds** (mean ± std). | Fair ladder of baselines; fair interval comparison; robust reporting. |
| C8 | CNN explainability made concrete: **permutation importance** (global) and **channel occlusion** (local), compared with LightGBM **SHAP** via Spearman rank correlation. | "Verify NN attributions" was undefined. |
| C9 | Sensor removal uses the fixed literature list for FD001 (1, 5, 6, 10, 16, 18, 19), verified by a variance test (std < 0.01). | The proposal's rule (std < 1e-5) would keep sensor 6, which is effectively constant. |
| C10 | App gains: holdout run-to-failure engines for demo, ground-truth toggle, Model Performance tab, How-it-works tab, downloadable maintenance plan, sample CSVs. | Official test engines are truncated and rarely reach `PULL NOW`; the demo must show all three actions. |
| C11 | Report numbers are **auto-filled from metrics JSON**. | Prevents mismatches and invented numbers. |

---

## 3. Global constants (`aeroguard/config.py`)

All code must import these; never re-type the literal values elsewhere.

```python
SEED = 42
CNN_SEEDS = (42, 7, 2026)
WINDOW = 30                      # cycles per input window
RUL_CAP = 125                    # piecewise-linear target cap
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
MEDIAN_INDEX = 3                 # index of 0.50 in QUANTILES
INTERVAL_LOW_Q, INTERVAL_HIGH_Q = 0.10, 0.90   # 80 % display interval
TARGET_COVERAGE = 0.80
CQR_ALPHA = 0.20                 # 1 - TARGET_COVERAGE
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / val / calib, by engine id
PULL_THRESHOLD = 15              # decision RUL <= 15  -> PULL NOW
PLAN_THRESHOLD = 40              # 15 < decision RUL <= 40 -> PLAN SOON, else SAFE TO FLY
R_MIN, R_MAX, R_DEFAULT = 1.0, 20.0, 5.0
ACTIONS = ("PULL NOW", "PLAN SOON", "SAFE TO FLY")
ACTION_COLORS = {"PULL NOW": "#C62828", "PLAN SOON": "#F9A825", "SAFE TO FLY": "#2E7D32"}
FD001_DROP_SENSORS = (1, 5, 6, 10, 16, 18, 19)
FEATURES_14 = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8", "sensor_9",
               "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
               "sensor_17", "sensor_20", "sensor_21"]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
N_REGIMES = 6
POLICY_COST_WASTED_CYCLE = 1.0   # cost units per wasted cycle of life
POLICY_COST_FAILURE = 150.0      # cost units per in-service failure (sensitivity: 50, 150, 500)
POLICY_R_GRID = (1, 2, 3, 5, 8, 10, 15, 20)
```

Paths (all `pathlib.Path`, relative to the repository root computed from `config.py`'s location):
`ROOT`, `DATA_RAW = ROOT/"data"/"raw"`, `DATA_PROCESSED = ROOT/"data"/"processed"`,
`DATA_SAMPLE = ROOT/"data"/"sample"`, `MODELS_DIR = ROOT/"models"`,
`REPORTS_DIR = ROOT/"reports"`, `FIGURES_DIR = REPORTS_DIR/"figures"`,
`METRICS_DIR = REPORTS_DIR/"metrics"`, `TABLES_DIR = REPORTS_DIR/"tables"`,
`SCREENSHOTS_DIR = REPORTS_DIR/"screenshots"`.

---

## 4. Dataset

**Source.** NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set
(Saxena & Goebel, NASA Ames Prognostics Data Repository, 2008). Simulated, run-to-failure
trajectories; publicly available. This is **simulated** data, not airline data — state this
in the report, app and slides.

**Files** (in `data/raw/`): `train_FD00k.txt`, `test_FD00k.txt`, `RUL_FD00k.txt` for k = 1..4
(12 files). Whitespace-separated, no header, trailing spaces → read with
`pd.read_csv(path, sep=r"\s+", header=None)`.

**Columns (26):** `engine_id, cycle, setting_1, setting_2, setting_3, sensor_1 … sensor_21`.

**Expected sizes (verification):**

| Subset | train rows | test rows | train engines | test engines | RUL file rows | Conditions | Fault modes |
|---|---|---|---|---|---|---|---|
| FD001 | 20631 | 13096 | 100 | 100 | 100 | 1 | HPC |
| FD002 | 53759 | 33991 | 260 | 259 | 259 | 6 | HPC |
| FD003 | 24720 | 16596 | 100 | 100 | 100 | 1 | HPC + Fan |
| FD004 | 61249 | 41214 | 249 | 248 | 248 | 6 | HPC + Fan |

If a count differs, do **not** edit these numbers — stop, log it, and report.

**Sensor dictionary** (Saxena et al., 2008):

| Col | Symbol | Description | Unit |
|---|---|---|---|
| sensor_1 | T2 | Total temperature at fan inlet | °R |
| sensor_2 | T24 | Total temperature at LPC outlet | °R |
| sensor_3 | T30 | Total temperature at HPC outlet | °R |
| sensor_4 | T50 | Total temperature at LPT outlet | °R |
| sensor_5 | P2 | Pressure at fan inlet | psia |
| sensor_6 | P15 | Total pressure in bypass duct | psia |
| sensor_7 | P30 | Total pressure at HPC outlet | psia |
| sensor_8 | Nf | Physical fan speed | rpm |
| sensor_9 | Nc | Physical core speed | rpm |
| sensor_10 | epr | Engine pressure ratio (P50/P2) | – |
| sensor_11 | Ps30 | Static pressure at HPC outlet | psia |
| sensor_12 | phi | Ratio of fuel flow to Ps30 | pps/psi |
| sensor_13 | NRf | Corrected fan speed | rpm |
| sensor_14 | NRc | Corrected core speed | rpm |
| sensor_15 | BPR | Bypass ratio | – |
| sensor_16 | farB | Burner fuel-air ratio | – |
| sensor_17 | htBleed | Bleed enthalpy | – |
| sensor_18 | Nf_dmd | Demanded fan speed | rpm |
| sensor_19 | PCNfR_dmd | Demanded corrected fan speed | rpm |
| sensor_20 | W31 | HPT coolant bleed | lbm/s |
| sensor_21 | W32 | LPT coolant bleed | lbm/s |

Settings: `setting_1` altitude-related, `setting_2` Mach-related, `setting_3` throttle resolver angle (TRA).

**Known limitations (must appear in report):** simulated physics (no real sensor faults,
missing data or maintenance history); small number of engines (100 in FD001); engines start
with unknown, random initial wear; test trajectories are truncated at a random point;
fixed failure definition; ground truth only at the last test cycle (earlier cycles derived);
windows from the same engine are correlated (affects conformal exchangeability).

---

## 5. Targets

- **Train / holdout engines:** `rul_raw = max_cycle(engine) − cycle`; `rul = min(rul_raw, RUL_CAP)`.
- **Test engines:** `RUL_FD00k.txt` row *i* is the true RUL at the **last** cycle of test engine *i*
  (engine ids are 1..N in file order). For any test cycle: `rul_raw = rul_file + (last_cycle − cycle)`;
  `rul = min(rul_raw, RUL_CAP)`.
- **Primary evaluation** compares predictions to the **capped** truth (literature standard).
  Also report RMSE against the **uncapped** truth on the test set for transparency.

---

## 6. Splits and leakage rules

- Split **by engine id only**, using `numpy.random.default_rng(SEED)` to permute the sorted list of
  training engine ids, then cut by `SPLIT_FRACTIONS` (FD001: 70 / 15 / 15 engines;
  FD002: 182 / 39 / 39). Save to `data/processed/splits_fd001.json` (and `splits_fd002.json`) as
  `{"train": [...], "val": [...], "calib": [...]}` with sorted int ids.
- **train**: fit scalers, fit models. **val**: early stopping, hyper-parameter and model selection.
  **calib**: conformal calibration only. **holdout** = val ∪ calib: run-to-failure policy simulation
  and app demo engines (documented limitation: val was used for early stopping).
- The official **test** files are used **only for final evaluation**. Never for fitting, tuning,
  early stopping, calibration or feature selection.
- Scalers, K-Means and any statistic are fitted on **train-split rows only**.

---

## 7. Preprocessing

1. Load raw → add targets (§5).
2. Feature set: `FEATURES_14` (FD001 sensors minus `FD001_DROP_SENSORS`). The same 14 sensors are
   used for every subset so that models are comparable. Settings are **not** model inputs for FD001.
3. **Standard track (FD001):** `sklearn.preprocessing.StandardScaler` fitted on FD001 train-split rows
   of `FEATURES_14`; applied to all splits.
4. **Regime track (FD002):** standardise `SETTINGS` with a `StandardScaler` (train split) → `KMeans(n_clusters=6,
   n_init=10, random_state=SEED)` → regime label per row → per-regime `StandardScaler` on `FEATURES_14`
   (each fitted on train-split rows of that regime) → apply to every row according to its regime.
5. **Windowing:** for every engine and every cycle position t (1-based row index within the engine),
   the window is rows `max(1, t−29) … t`; if fewer than 30 rows exist, **left-pad by repeating the first
   row** (replicate padding). Label = `rul` at row t. Arrays: `X` float32 `(N, 30, F)` channels-last,
   `y` float32 `(N,)`, plus a `meta` DataFrame with `engine_id, cycle`.
   - `last_only=True` returns exactly one window per engine (ending at its last cycle) → used for the test set.
   - Training uses all cycles (one window per row), including padded early windows.
6. **Tabular window features** (for Ridge/LightGBM), computed from the same normalised window, per feature:
   `mean`, `std` (ddof=0), `slope` (least-squares slope against x = 0..29), `last`. Column names
   `"{feature}_{stat}"`, e.g. `sensor_11_slope` → 14 × 4 = 56 columns.

---

## 8. Models

| ID | Model | Input | Output | Purpose |
|---|---|---|---|---|
| M0 | Mean baseline | – | mean of train `y` | Performance floor |
| M1 | Ridge regression | 56 window features | point RUL | Linear baseline; alpha ∈ {0.1, 1, 10, 100} chosen on val RMSE |
| M2 | LightGBM regressor | 56 window features | point RUL | Strong tabular benchmark |
| M2q | LightGBM quantile ×3 | 56 window features | q10, q50, q90 | Interval benchmark (uncalibrated + CQR) |
| M3 | **Quantile 1D-CNN** | `(30, 14)` window | 7 quantiles | **Core model** |
| M3m | MSE 1D-CNN (ablation) | `(30, 14)` window | point RUL | Does quantile training cost point accuracy? |
| K | K-Means (k = 6) | 3 settings | regime id | Operating-regime clustering (regime track) |

**LightGBM (M2):** `objective="regression"`, `learning_rate=0.05`, `n_estimators=3000` with
early stopping (100 rounds) on val, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`,
`random_state=SEED`, `verbose=-1`; grid `num_leaves ∈ {15, 31}` × `min_child_samples ∈ {20, 50}`
selected by val RMSE. **M2q:** same best params with `objective="quantile"`, `alpha ∈ {0.1, 0.5, 0.9}`;
sort the three predictions per row to remove crossing.

**Quantile 1D-CNN (M3)** — PyTorch, input transposed to `(N, F, 30)`:

```
Conv1d(F→32, k=3, padding=1) → BatchNorm1d(32) → ReLU → Dropout(0.2)
Conv1d(32→64, k=3, padding=1) → BatchNorm1d(64) → ReLU → MaxPool1d(2)          # length 30 → 15
Conv1d(64→128, k=3, padding=0) → BatchNorm1d(128) → ReLU → AdaptiveAvgPool1d(1) # global average pooling
Flatten → Linear(128→64) → ReLU → Dropout(0.2) → Linear(64→7)   # raw = [m, d1..d6]
Monotonic head (all in scaled units, y/RUL_CAP):
  q50 = m
  q25 = q50 − softplus(d1);  q10 = q25 − softplus(d2);  q05 = q10 − softplus(d3)
  q75 = q50 + softplus(d4);  q90 = q75 + softplus(d5);  q95 = q90 + softplus(d6)
Output order = QUANTILES order; multiply by RUL_CAP to get cycles.
```

**Loss:** mean pinball loss over all samples and the 7 quantiles, computed on targets scaled by
`1/RUL_CAP`: `L_τ(y, ŷ) = max(τ(y−ŷ), (τ−1)(y−ŷ))`.

**Training:** Adam (lr 1e-3, weight_decay 1e-4), batch 256, shuffle each epoch, max 80 epochs,
`ReduceLROnPlateau(factor=0.5, patience=5)` on val loss, early stopping patience 12 restoring the best
weights; deterministic seeding of `random`, `numpy`, `torch` (cuDNN deterministic, benchmark off).
**Device:** training uses the local GPU (RTX 5060, CUDA build of torch) when available via `utils.get_device()`;
checkpoints are saved from CPU; inference, tests and the deployed app run on CPU. GPU vs CPU predictions may differ
by floating-point noise (< 0.01 cycles), which is accepted. Train with every seed in `CNN_SEEDS`;
report mean ± std of test metrics; the deployed model is the seed with the **lowest val loss**.
**M3m** uses the same backbone with `Linear(64→1)` and MSE loss, single seed `SEED`.

---

## 9. Calibration (CQR)

On calib-split windows (all cycles), with raw CNN quantiles in cycles:

- **Two-sided (display interval, 80 %):** scores `E_i = max(q10_i − y_i, y_i − q90_i)`; n = #calib windows;
  `s = quantile(E, min(1, ceil((n+1)(1−CQR_ALPHA))/n), method="higher")`.
  Calibrated interval `lo = q10 − s`, `hi = q90 + s`, then enforce `lo = clip(min(lo, q50), 0, None)`,
  `hi = max(hi, q50)`.
- **One-sided lower quantiles (decision curve)** for τ ∈ {0.05, 0.10, 0.25}: scores `D_i = q_τ,i − y_i`;
  `s_τ = quantile(D, min(1, ceil((n+1)(1−τ))/n), method="higher")`; calibrated `q̃_τ = q_τ − s_τ`.
  Then enforce monotonicity from the median downward: `q̃_0.25 = min(q̃_0.25, q50)`,
  `q̃_0.10 = min(q̃_0.10, q̃_0.25)`, `q̃_0.05 = min(q̃_0.05, q̃_0.10)`; clip all at 0.
- Store `{"s_interval": s, "s_lower": {"0.05": …, "0.10": …, "0.25": …}, "n_calib": n,
  "coverage_val_raw": …, "coverage_val_cal": …}` in `models/<tag>/calibration.json`.
- Report coverage and mean width before/after on val and test, and a reliability table
  (empirical P(y < q̃_τ) vs. τ).
- The same two-sided CQR is applied to LightGBM M2q for a fair interval comparison.

---

## 10. Cost-aware decision rule

1. Planner sets **R = cost of one cycle of over-estimation / cost of one cycle of under-estimation**, R ∈ [1, 20].
2. Decision quantile **τ\*(R) = 1 / (1 + R)**, clamped to [0.05, 0.50].
   (R = 1 → 0.50 median; R = 3 → 0.25; R = 9 → 0.10; R = 19–20 → 0.05.)
3. **Decision RUL** = `numpy.interp(τ*, [0.05, 0.10, 0.25, 0.50], [q̃_0.05, q̃_0.10, q̃_0.25, q50])`.
4. Action: decision RUL ≤ 15 → `PULL NOW`; 15 < decision RUL ≤ 40 → `PLAN SOON`; > 40 → `SAFE TO FLY`.
5. **True action** (for evaluation) = same thresholds applied to the true capped RUL.
6. Justification (viva): minimising expected linear asymmetric cost `E[R·(ŷ−y)⁺ + (y−ŷ)⁺]` gives
   the quantile τ = 1/(1+R) — identical in form to pinball loss, which is why the model is trained
   with pinball loss.
7. Interface wording in the app: "Late removal is R× as costly as early removal → AeroGuard plans with a
   pessimistic estimate that the true RUL exceeds with probability ≈ 1 − τ\*."

---

## 11. Evaluation protocol

**Point metrics** (on `y` = capped truth unless stated): RMSE, MAE, RMSE vs. uncapped truth (test only),
NASA score with `d = ŷ − y`: `s = exp(−d/13) − 1` if `d < 0`, else `exp(d/10) − 1`; report the **sum**
(`nasa_score_sum`, literature-comparable on FD001) and the **mean** (`nasa_score_mean`, comparable across
subsets); **late rate** = % of `d > 0`.

**Interval metrics:** coverage (PICP) of `[lo, hi]`, mean width (MPIW), mean pinball loss (CNN), quantile
reliability.

**Decision metrics** at R ∈ {1, 5, 20} on test-last windows and holdout all-cycle windows: 3×3 confusion
matrix (true vs. predicted action), accuracy, macro-F1, `PULL NOW` recall, **critical-miss rate** =
share of true `PULL NOW` cases predicted `SAFE TO FLY`, late rate of the decision RUL.

**Run-to-failure policy simulation** (holdout engines, full trajectories): for each engine with last
cycle T (failure after T), walk t = 1..T; pull at the first t whose action is `PULL NOW`.
If pulled: `wasted = T − t` (uncapped), no failure. If never pulled: failure, `wasted = 0`.
`cost = POLICY_COST_WASTED_CYCLE · Σwasted + POLICY_COST_FAILURE · failures`. Run for every R in
`POLICY_R_GRID` and for comparators: LightGBM point (pull when ŷ ≤ 15), CNN median (R = 1), and an
oracle (pull at the first t with true RUL ≤ 15). Sensitivity: `POLICY_COST_FAILURE ∈ {50, 150, 500}`.

**Evaluation sets:** `val_all` (all cycles of val engines), `calib_all`, `test_last` (one window per
official test engine — **primary**), `test_all` (all cycles of test engines, secondary).

**Sanity ranges for FD001 `test_last` (RMSE, capped truth).** Mean baseline ≈ 35–50; Ridge ≈ 17–26;
LightGBM ≈ 13–18; CNN ≈ 11.5–17; CNN NASA score sum ≈ 200–800. A value far outside these ranges
usually indicates a bug (leakage, label misalignment, wrong scaling). Investigate; **never** tune on the
test set or alter numbers to fit these ranges. Report the real results.

**Cross-condition study:**
- **X1 zero-shot:** FD001-trained M2 and M3 (FD001 scaler) evaluated on FD002, FD003, FD004 `test_last`.
- **X2 regime-aware:** regime pipeline (§7.4) + M3 (and M2) trained on FD002 train split, calibrated on
  FD002 calib, evaluated on FD002 `test_last` and FD004 `test_last` (FD004 = unseen second fault mode).
  Report K-Means silhouette score on a 20 000-row sample of FD002 train settings.

**Explainability:**
- LightGBM M2: `shap.TreeExplainer` on ≤ 2000 val windows → global mean |SHAP| per feature and aggregated per
  sensor (sum over its 4 statistics); summary (beeswarm) and bar figures; per-window top-5 in the app.
- CNN M3: global **permutation importance** per sensor channel on val windows (shuffle that channel across
  samples, 3 repeats, metric = increase in RMSE of q50); local **occlusion** for a single window (set a channel
  to 0 = the training mean after standardisation, report change in q50).
- Spearman rank correlation between the LightGBM sensor ranking and the CNN sensor ranking.

---

## 12. Artifacts and outputs (fixed names)

```
data/processed/splits_fd001.json, splits_fd002.json
models/fd001/        scaler.joblib, ridge.joblib, lgbm_point.txt, lgbm_q10.txt, lgbm_q50.txt,
                     lgbm_q90.txt, cnn.pt, cnn_mse.pt, calibration.json, lgbm_calibration.json,
                     metadata.json
models/fd002_regime/ settings_scaler.joblib, kmeans.joblib, regime_scalers.joblib, cnn.pt,
                     lgbm_point.txt, calibration.json, metadata.json
reports/metrics/     eda_summary.json, baselines_fd001.json, lgbm_fd001.json, cnn_seeds_fd001.json,
                     cnn_fd001.json, cnn_mse_fd001.json, calibration_fd001.json, decision_fd001.json,
                     policy_fd001.json, summary.json, cross_condition.json, regime_fd002.json,
                     explain_fd001.json
reports/figures/     *.png (150 dpi, names listed in tasks)
reports/tables/      *.md (Markdown tables generated from JSON)
```

`cnn.pt` = `torch.save({"state_dict": ..., "config": {"n_features": 14, "window": 30, "quantiles": [...],
"rul_cap": 125, "seed": ..., "best_epoch": ..., "val_loss": ...}}, path)`.
`metadata.json` = features, window, cap, split sizes, library versions, creation timestamp, training data subset.

**Metric record schema** (every metrics JSON stores records or nested dicts built from these keys):
`model, subset, split, n, rmse, mae, rmse_uncapped (test only), nasa_score_sum, nasa_score_mean,
late_rate, coverage, mean_width, pinball` (interval keys only where applicable). Floats rounded to 4 dp.
**Rates and coverages (`late_rate`, `coverage`, `critical_miss_rate`, accuracies) are stored as fractions in
[0, 1]**; they are formatted as percentages only when displayed.

`reports/metrics/summary.json` (built in T026) is nested `{model_id: {split: {metric: value}}}` with
model ids `mean_baseline, ridge, lgbm, lgbm_quantile, cnn_quantile, cnn_mse`, and is the main source for
report placeholders.

---

## 13. Code interfaces (contracts between tasks)

Signatures are binding; internals are free. All arrays numpy, all frames pandas.

```python
# aeroguard/data.py
load_raw(subset: str, split: str) -> pd.DataFrame            # subset "FD001".."FD004", split "train"|"test"
load_test_rul(subset: str) -> pd.Series                       # index engine_id, value true RUL at last cycle
add_train_targets(df, cap=RUL_CAP) -> pd.DataFrame            # adds rul_raw, rul
add_test_targets(df, rul_last: pd.Series, cap=RUL_CAP) -> pd.DataFrame
split_engines(engine_ids, fractions=SPLIT_FRACTIONS, seed=SEED) -> dict[str, list[int]]
save_splits(splits, path) / load_splits(path) -> dict[str, list[int]]
filter_engines(df, ids) -> pd.DataFrame

# aeroguard/preprocessing.py
fit_scaler(df, features) -> StandardScaler
apply_scaler(df, scaler, features) -> pd.DataFrame            # returns a copy
make_windows(df, features, window=WINDOW, label_col="rul", last_only=False)
    -> tuple[np.ndarray, np.ndarray, pd.DataFrame]            # X (N,W,F) float32, y (N,), meta[engine_id, cycle]

# aeroguard/regime.py
fit_regime_model(df_train) -> tuple[StandardScaler, KMeans]
assign_regimes(df, settings_scaler, kmeans) -> pd.DataFrame   # adds int column "regime"
fit_regime_scalers(df_train, features) -> dict[int, StandardScaler]
apply_regime_scalers(df, scalers, features) -> pd.DataFrame

# aeroguard/features.py
window_features(X: np.ndarray, feature_names: list[str]) -> pd.DataFrame   # 56 columns

# aeroguard/datasets.py
@dataclass PreparedData: subset, features, train/val/calib/test as dicts {"X","y","meta"}
    (+ "test_all"), tabular versions via features.window_features, scaler(s)
build_standard_dataset(subset="FD001", fit_on="FD001") -> PreparedData
build_regime_dataset(subset="FD002") -> PreparedData

# aeroguard/metrics.py
rmse, mae, nasa_score_sum, nasa_score_mean, late_rate(y, yhat) -> float
coverage(y, lo, hi) -> float;  mean_width(lo, hi) -> float
pinball(y, Q: np.ndarray (N,K), quantiles) -> float
point_metrics(y, yhat, y_uncapped=None) -> dict;  interval_metrics(y, lo, hi) -> dict

# aeroguard/models/cnn.py
class QuantileCNN(nn.Module)      # forward(x (B,W,F)) -> (B,7) scaled units, monotonic
class PointCNN(nn.Module)         # ablation, forward -> (B,)
pinball_loss(pred (B,K), y (B,), quantiles) -> torch.Tensor
train_cnn(X_train, y_train, X_val, y_val, seed, kind="quantile"|"mse", max_epochs=80, ...) -> (model, history: dict)
predict_quantiles(model, X, batch_size=1024) -> np.ndarray (N,7) in cycles
save_cnn(model, path, config) / load_cnn(path) -> (model, config)

# aeroguard/calibration.py
fit_cqr_interval(y, q_low, q_high, alpha=CQR_ALPHA) -> float
apply_cqr_interval(q_low, q_med, q_high, s) -> tuple[np.ndarray, np.ndarray]
fit_lower_quantile_shifts(y, Q, quantiles=QUANTILES) -> dict[float, float]
apply_lower_quantile_shifts(Q, shifts, quantiles=QUANTILES) -> dict[float, np.ndarray]   # keys 0.05,0.10,0.25,0.50

# aeroguard/decision.py
decision_quantile(R: float) -> float
decision_rul(lower_curve: dict[float, np.ndarray], R: float) -> np.ndarray
action_from_rul(rul) -> np.ndarray[str]         # vectorised, also accepts scalars
true_action(y_capped) -> np.ndarray[str]

# aeroguard/policy.py
simulate_policy(trajectories: pd.DataFrame, rul_col: str, cost_wasted=..., cost_failure=...) -> dict
    # trajectories: engine_id, cycle, last_cycle, <rul_col> (decision RUL per cycle)

# aeroguard/explain.py
lgbm_shap_values(model, X_tab: pd.DataFrame) -> np.ndarray
aggregate_by_sensor(values, feature_columns) -> pd.Series
cnn_permutation_importance(model, X, y, features, repeats=3, seed=SEED) -> pd.Series
cnn_occlusion(model, x_window (W,F), features) -> pd.Series

# aeroguard/inference.py
class AeroGuardPredictor:
    @classmethod from_artifacts(cls, tag="fd001") -> "AeroGuardPredictor"
    predict_engine(df_engine_raw: pd.DataFrame) -> pd.DataFrame
        # one row per cycle: cycle, q05..q95, lo, hi, cq05, cq10, cq25 (calibrated lower curve)
    decide(pred_df, R) -> pd.DataFrame          # adds tau, decision_rul, action
    predict_fleet(df_raw, R) -> pd.DataFrame    # last cycle of every engine, sorted by decision_rul ascending
    explain_window(df_engine_raw, cycle) -> dict  # {"shap_top5": [...], "occlusion": [...]}
validate_upload(df) -> tuple[pd.DataFrame | None, list[str]]   # cleaned df or None, list of human-readable errors
```

CLI entry points (each `python -m aeroguard.<module>` with `argparse`, `--help` works):
`aeroguard.train_baselines`, `aeroguard.train_lgbm`, `aeroguard.train_cnn`, `aeroguard.evaluate_cnn`,
`aeroguard.calibrate`, `aeroguard.regime --report`,
`aeroguard.evaluate_decisions`, `aeroguard.run_policy`, `aeroguard.summarize`, `aeroguard.cross_condition`,
`aeroguard.train_regime`, `aeroguard.explain_report`. `scripts/run_all.py` runs the whole pipeline in order.

---

## 14. Streamlit application (`app.py`)

- `streamlit run app.py` from the repository root; no network access at runtime; loads artifacts with
  `st.cache_resource`, data with `st.cache_data`.
- **Sidebar:** model selector (`FD001 – single condition (CNN)`; `FD002 – regime-aware (CNN)` shown only if
  artifacts exist); cost ratio slider R (1–20, default 5, step 0.5) with live text showing τ\*;
  short disclaimer: *"Decision support on simulated NASA C-MAPSS data. Not for real airworthiness decisions."*
- **Tab 1 – Engine Inspector:** source radio (`Official test fleet` / `Holdout run-to-failure engines` /
  `Upload CSV`); engine selector; cycle slider (window ends at selected cycle); large colored action badge;
  metric cards (median RUL, calibrated 80 % interval, decision RUL at current R, current cycle);
  Plotly chart of predicted RUL over cycles (median line, shaded calibrated interval, decision-RUL line,
  horizontal threshold lines at 15 and 40, vertical line at selected cycle, optional true RUL line via a
  "Show ground truth" toggle when known); sensor trend chart (multi-select, normalised values, last 30-cycle
  window highlighted); explanation panel (LightGBM SHAP top-5 for this window + CNN occlusion bar chart)
  with one sentence of plain-language interpretation.
- **Tab 2 – Fleet Overview:** every engine of the selected source at its last available cycle, sorted by decision
  RUL ascending; columns engine, cycle, median RUL, interval, decision RUL, action (row colored by action);
  counts per action as metric cards; bar/histogram of decision RUL; `st.download_button` for the plan as CSV.
- **Tab 3 – Model Performance:** model comparison table, calibration result, decision confusion matrix and
  critical-miss rate, policy-simulation cost curve (interactive from `policy_fd001.json`), cross-condition
  table, key figures from `reports/figures/`. All values read from `reports/metrics/*.json`.
- **Tab 4 – How it works:** problem, pipeline diagram image, model explanation, decision rule formula, data
  limitations, team (from `docs/TEAM.md` if filled).
- **Upload CSV schema:** header row with exactly the 26 column names of §4 (extra columns ignored, order free);
  one or more engines; numeric values; cycles strictly increasing per engine; ≥ 1 row. Fewer than 30 cycles
  → padded, with a visible warning. Errors are shown with `st.error` and never crash the app.
  Sample files live in `data/sample/`.
- Every interaction should complete in < 3 s on a laptop CPU.

---

## 15. Testing strategy

- **Unit tests** (`pytest`): config constants; loaders (shapes, counts); targets (hand-computed engine);
  split disjointness and coverage; scaler fitted on train only; windowing (shape, padding, label alignment,
  `last_only`); window features (known slope); metrics (hand-computed values, incl. NASA score); pinball loss;
  CNN monotonicity and output shape; tiny-batch overfit; CQR coverage on synthetic data; decision thresholds at
  boundaries (15 → PULL, 15.01 → PLAN, 40 → PLAN, 40.01 → SAFE) and monotonicity in R; policy simulation on
  a toy engine; regime clustering on synthetic clusters; upload validation; inference reproduces offline
  evaluation numbers.
- **App tests:** `streamlit.testing.v1.AppTest` smoke test per tab, slider interaction, upload of each sample file.
- **Scenario tests (representative inputs):** healthy early-life engine → `SAFE TO FLY`; holdout engine at its last
  cycle → `PULL NOW` at R = 5; increasing R never moves an action to a less conservative class; malformed CSV →
  readable error. Results compiled into `docs/TEST_EVIDENCE.md`.
- Global gates: `pytest -q` all green, `ruff check .` clean.

---

## 16. Compliance matrix (course statement → where satisfied)

| Course requirement | Where satisfied |
|---|---|
| Core functionality depends on ML/NN | Quantile 1D-CNN (M3) + LightGBM + K-Means; app predictions come from live model inference |
| Justified against a specific use case | §1, §10; report "Justification" chapter |
| Dataset documented (source, features, target, preprocessing, limitations) | §4–§7; `docs/DATASET.md`; report chapter |
| Pipeline implemented and evaluated with metrics, interpreted | §11; `reports/metrics`; report "Results" |
| Streamlit app with input → model execution → understandable output | §14; `app.py` |
| Problem specific, measurable, substantial | §1 success criteria |
| Tested with representative inputs + evidence | §15; `docs/TEST_EVIDENCE.md`; screenshots |
| Source code organised, commented | `aeroguard/` package, ruff, docstrings |
| Report with all required sections incl. pipeline diagram | `report/` (T047–T050) |
| Slides with required topics | `slides/` (T051) |
| Evidence of evaluation | `reports/metrics`, `reports/figures`, `reports/tables` |
| Live demo | `docs/DEMO_SCRIPT.md`, rehearsal (T056) |

---

## 17. References (only cite these unless a task adds one with a verified source)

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
