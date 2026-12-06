# AeroGuard Code Map

Quick reference for every Python module in AeroGuard (`aeroguard/`, `scripts/`, and `app.py`),
organised by pipeline layer for code review and viva walkthroughs. See `docs/SPEC.md` §13 for
exact function signatures and `docs/TEST_EVIDENCE.md` for the 32-file `tests/` inventory.

## 1. Application Entry Point

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit application entry point configuring page layout, caching `AeroGuardPredictor` and demo fleets, and routing the sidebar and four UI tabs. |

## 2. Core Data, Calibration, Decision & Inference (`aeroguard/`)

| Module | Responsibility |
|---|---|
| `aeroguard/__init__.py` | Package marker and version metadata (`__version__ = "1.0.0"`) for the `aeroguard` library. |
| `aeroguard/config.py` | Single source of truth for constants, quantile levels, decision thresholds, sensor metadata (`FEATURES_14`, `SENSOR_INFO`), and `pathlib.Path` directories. |
| `aeroguard/utils.py` | Shared utilities for deterministic RNG seeding (`set_seed`), CPU/CUDA device selection (`get_device`), directory creation, JSON I/O, and float rounding. |
| `aeroguard/data.py` | Raw NASA C-MAPSS whitespace-delimited loader (`load_raw`, `load_test_rul`), piecewise-linear RUL targeting, and engine-level `train`/`val`/`calib` splitting. |
| `aeroguard/preprocessing.py` | Train-only `StandardScaler` fitting/transforming and per-engine 30-cycle sliding-window builder (`make_windows`) with replicate-left padding for short sequences. |
| `aeroguard/features.py` | Extracts 56 tabular summary features (`last`, `mean`, `std`, `slope`) across the 14 sensor channels from `(N, W, F)` sequence windows. |
| `aeroguard/regime.py` | Operating-setting K-Means (`N_REGIMES = 6`) regime clustering, per-regime sensor normalisation, silhouette/elbow diagnostics, and `aeroguard.regime --report` CLI. |
| `aeroguard/datasets.py` | Leakage-free end-to-end dataset builder assembling `PreparedData` splits (`train`, `val`, `calib`, `holdout`, `test`, `test_all`) for single-condition and regime-aware tracks. |
| `aeroguard/metrics.py` | Point, probabilistic, and asymmetric evaluation metrics (`rmse`, `mae`, `nasa_score_sum`, `nasa_score_mean`, `late_rate`, `coverage`, `mean_width`, `pinball`). |
| `aeroguard/calibration.py` | Split Conformalized Quantile Regression (CQR) two-sided interval calibration and monotonic one-sided lower-quantile shift calibration (`fit_*`, `apply_*`). |
| `aeroguard/decision.py` | Newsvendor Bayes-optimal quantile rule `tau*(R) = 1 / (1 + R)`, piecewise-linear `decision_rul` interpolation, and `PULL NOW` / `PLAN SOON` / `SAFE TO FLY` mapping. |
| `aeroguard/policy.py` | Full run-to-failure engine maintenance trajectory simulator (`simulate_policy`) tracking in-service failures, wasted cycles, and total cost (`evaluate_policy_cost`). |
| `aeroguard/explain.py` | Local and global explainability helpers computing LightGBM `TreeExplainer` SHAP attributions (`lgbm_shap_values`), CNN permutation importance, and CNN channel occlusion. |
| `aeroguard/inference.py` | High-level CPU-safe `AeroGuardPredictor` API (`predict_engine`, `decide`, `predict_fleet`, `explain_window`), demo fleet loader, and `validate_upload` CSV schema validator. |
| `aeroguard/evaluation.py` | Standardised metric record builder (`make_record`), JSON metric persistence (`save_metrics`, `load_metrics`), and Markdown table formatters. |
| `aeroguard/plotting.py` | Reusable 150-dpi Matplotlib plotters (`savefig`, `plot_pred_vs_true`, `plot_error_hist`, `plot_engine_trajectory`) shared by offline evaluation modules. |

## 3. Model Architectures & Trainers (`aeroguard/models/`)

| Module | Responsibility |
|---|---|
| `aeroguard/models/__init__.py` | Subpackage marker grouping baseline, LightGBM, and 1D-CNN model implementations. |
| `aeroguard/models/baselines.py` | Constant `MeanBaseline` (`M0`) and validation-tuned L2-regularised Ridge regression (`M1`, `fit_ridge`) operating on tabular window features. |
| `aeroguard/models/lgbm.py` | LightGBM point (`M2`, `grid_search_lgbm`) and multi-quantile (`M2q`, `fit_lgbm_quantiles`) trainers, predictors, and text booster I/O. |
| `aeroguard/models/cnn.py` | `QuantileCNN` (`M3`, monotonic `softplus` quantile head), `PointCNN` (`M3m`), vectorised `pinball_loss`, `train_cnn`, CPU-safe checkpoint I/O, and batched inference. |

## 4. Offline Pipeline CLI Modules (`aeroguard/*.py`)

| Module | Responsibility |
|---|---|
| `aeroguard/train_baselines.py` | CLI pipeline (`python -m aeroguard.train_baselines`) fitting and evaluating Mean (`M0`) and Ridge (`M1`) baselines on FD001 into `baselines_fd001.json`. |
| `aeroguard/train_lgbm.py` | CLI pipeline (`python -m aeroguard.train_lgbm`) running validation grid search for LightGBM point/quantile models, saving boosters, metrics, and gain-importance plot. |
| `aeroguard/train_cnn.py` | CLI pipeline (`python -m aeroguard.train_cnn`) training 3-seed `QuantileCNN` (`M3`) or MSE `PointCNN` (`M3m`) on GPU/CPU, selecting best seed on `val`, and plotting learning curves. |
| `aeroguard/evaluate_cnn.py` | CLI pipeline (`python -m aeroguard.evaluate_cnn`) evaluating the selected `QuantileCNN` on `val`, `test_last`, and `test_all` and saving parity, error, and trajectory plots. |
| `aeroguard/calibrate.py` | CLI pipeline (`python -m aeroguard.calibrate`) fitting CQR interval and lower-curve shifts on `calib`, saving calibration JSONs, and plotting coverage and reliability figures. |
| `aeroguard/evaluate_decisions.py` | CLI pipeline (`python -m aeroguard.evaluate_decisions`) evaluating maintenance action accuracy, recall, and critical-miss rates across `R` with confusion and rate plots. |
| `aeroguard/run_policy.py` | CLI pipeline (`python -m aeroguard.run_policy`) sweeping `POLICY_R_GRID` on holdout trajectories against LightGBM and Oracle comparators across failure-cost sensitivities. |
| `aeroguard/summarize.py` | CLI pipeline (`python -m aeroguard.summarize`) aggregating all metric JSONs into `summary.json`, exporting Markdown tables, and writing cited `RESULTS_NOTES.md`. |
| `aeroguard/cross_condition.py` | CLI pipeline (`python -m aeroguard.cross_condition`) measuring FD001 zero-shot transfer degradation across `FD001`–`FD004` and plotting cross-condition domain shift. |
| `aeroguard/train_regime.py` | CLI pipeline (`python -m aeroguard.train_regime`) training regime-aware `QuantileCNN` + `LightGBM` (`models/fd002_regime/`), calibrating, and evaluating `FD001`–`FD004`. |
| `aeroguard/explain_report.py` | CLI pipeline (`python -m aeroguard.explain_report`) computing global LightGBM SHAP vs. CNN permutation importance consensus and generating explainability figures. |

## 5. Streamlit UI Modules (`aeroguard/ui/`)

| Module | Responsibility |
|---|---|
| `aeroguard/ui/__init__.py` | Subpackage marker exporting UI tab and widget modules (`about`, `components`, `fleet`, `inspector`, `performance`, `sidebar`). |
| `aeroguard/ui/model_gallery.py` | Tab 3 section 9: how the CNN, LightGBM and Ridge work, with a live CNN layer table, a drawn LightGBM tree, Ridge weights and an explanation for every model figure. |
| `aeroguard/ui/single.py` | Single prediction form in Tab 1: type one engine's latest readings; an example engine's last 30 flights are shifted to match (`inference.apply_latest_readings`) and both the CNN and LightGBM predict. |
| `aeroguard/ui/theme.py` | Shared stylesheet and HTML building blocks (hero banner, stat cards, explanation panels, step strip, threshold position bar) and chart styling. |
| `aeroguard/ui/sidebar.py` | Renders global sidebar controls: available model selector (`fd001` / `fd002_regime`), cost ratio slider `R` with live `tau*(R)`, and airworthiness disclaimer. |
| `aeroguard/ui/components.py` | Reusable UI presentation helpers rendering colour-coded HTML `action_badge` cards and formatted interval strings (`fmt_interval`). |
| `aeroguard/ui/inspector.py` | Tab 1 (`Engine Inspector`): selects test/holdout/uploaded engine and cycle, shows action badge, Plotly RUL progression & sensor charts, and local SHAP/occlusion plots. |
| `aeroguard/ui/fleet.py` | Tab 2 (`Fleet Overview`): ranks all engines ascending by `decision_rul`, displays action summary cards and histograms, and provides CSV plan download. |
| `aeroguard/ui/performance.py` | Tab 3 (`Model Performance`): dynamically loads `reports/metrics/*.json` to render model benchmarks, CQR calibration, decision matrices, interactive policy curves, and SHAP/regime evidence. |
| `aeroguard/ui/about.py` | Tab 4 (`How it works`): presents problem framing, pipeline/CNN/decision-flow diagrams, LaTeX math derivations, SPEC §4 limitations, team info (`docs/TEAM.md`), and references. |

## 6. Operational & Utility Scripts (`scripts/`)

| Module | Responsibility |
|---|---|
| `scripts/tasks.py` | Standard-library task-queue CLI (`next`, `show`, `status`, `done`, `block`, `reopen`) synchronizing `tasklist.md` markers, progress counts, and `docs/AGENT_LOG.md`. |
| `scripts/check_env.py` | Verifies installed package versions, PyTorch CPU/CUDA matmul execution, LightGBM fit, and SHAP/Streamlit imports inside `.venv`. |
| `scripts/download_data.py` | Downloads the 12 NASA C-MAPSS text files into `data/raw/` with path-traversal protection and validates shapes against `EXPECTED_ROWS`. |
| `scripts/eda.py` | Computes train-split exploratory statistics (never touching test features) and generates the 6 EDA figures and `eda_summary.json`. |
| `scripts/make_samples.py` | Generates 6 representative CSV files in `data/sample/` (healthy, degrading, near-failure, short sequence, 5-engine fleet, malformed) plus verified `data/sample/README.md`. |
| `scripts/make_notebook.py` | Builds and executes `notebooks/AeroGuard_Evaluation.ipynb`: data overview, live test metrics for the CNN, LightGBM and Ridge, calibrated coverage, decision confusion matrices, the 30-engine policy simulation and a single-engine example, each checked against `summary.json`. |
| `scripts/make_test_uploads.py` | Generates 17 upload test CSVs in `data/test_uploads/` (one engine per action, run-to-failure, 20- and 100-engine fleets, 3 accepted edge cases, 8 broken files) and a README of what the app does with each, computed with the real models. |
| `scripts/make_diagrams.py` | Renders the 3 publication-quality Matplotlib architecture/flow diagrams (`pipeline_diagram.png`, `cnn_architecture.png`, `decision_flow.png`) at 150 dpi. |
| `scripts/run_all.py` | Executes all 17 AeroGuard pipeline steps sequentially via `subprocess.run` with per-step timing, `--list`/`--from`/`--only` filtering, and fail-fast error handling. |
