# AeroGuard Sample Input Datasets

This directory contains representative C-MAPSS CSV sample files designed for testing
the application upload pipeline, offline batch inference, unit test assertions, and live
demonstrations of all three operational maintenance actions (`SAFE TO FLY`, `PLAN SOON`,
`PULL NOW`).

## C-MAPSS Raw CSV Schema

All uploaded CSV files must include a header row with the 26 standard C-MAPSS columns
in any order (canonicalized upon ingest):

| Index | Column Name | Type | Description | Units |
|---|---|---|---|---|
| 1 | `engine_id` | Integer | Unique engine identifier (>= 1) | — |
| 2 | `cycle` | Integer | Operational flight cycle count (>= 1) | Cycles |
| 3 | `setting_1` | Float | Operational condition setting 1 | Altitude (10k ft) |
| 4 | `setting_2` | Float | Operational condition setting 2 | Mach number |
| 5 | `setting_3` | Float | Operational condition setting 3 | Sea-level temp |
| 6 | `sensor_1` | Float | T2: Total temperature at fan inlet | °R |
| 7 | `sensor_2` | Float | T24: Total temperature at LPC outlet | °R |
| 8 | `sensor_3` | Float | T30: Total temperature at HPC outlet | °R |
| 9 | `sensor_4` | Float | T50: Total temperature at LPT outlet | °R |
| 10 | `sensor_5` | Float | P2: Pressure at fan inlet | psia |
| 11 | `sensor_6` | Float | P15: Total pressure in bypass duct | psia |
| 12 | `sensor_7` | Float | P30: Total pressure at HPC outlet | psia |
| 13 | `sensor_8` | Float | Nf: Physical fan speed | rpm |
| 14 | `sensor_9` | Float | Nc: Physical core speed | rpm |
| 15 | `sensor_10` | Float | epr: Engine pressure ratio (P50/P2) | – |
| 16 | `sensor_11` | Float | Ps30: Static pressure at HPC outlet | psia |
| 17 | `sensor_12` | Float | phi: Ratio of fuel flow to Ps30 | pps/psi |
| 18 | `sensor_13` | Float | NRf: Corrected fan speed | rpm |
| 19 | `sensor_14` | Float | NRc: Corrected core speed | rpm |
| 20 | `sensor_15` | Float | BPR: Bypass ratio | – |
| 21 | `sensor_16` | Float | farB: Burner fuel-air ratio | – |
| 22 | `sensor_17` | Float | htBleed: Bleed enthalpy | – |
| 23 | `sensor_18` | Float | Nf_dmd: Demanded fan speed | rpm |
| 24 | `sensor_19` | Float | PCNfR_dmd: Demanded corrected fan speed | rpm |
| 25 | `sensor_20` | Float | W31: HPT coolant bleed | lbm/s |
| 26 | `sensor_21` | Float | W32: LPT coolant bleed | lbm/s |

### Validation Constraints
- **Header Normalisation:** Column names stripped of whitespace and lowercase.
- **Required Columns:** All 26 columns must be present. Extra columns are ignored.
- **Numeric Values:** All data entries must be numeric; NaNs/strings rejected.
- **Strict Ordering:** Cycles must be strictly increasing per engine.
- **Fleet Limit:** Maximum 500 engines supported per single upload.
- **Sequence Length:** Engines with < 30 cycles are accepted with a warning and
  replicate-left-padded for 1D-CNN temporal convolution.

---

## Sample Files Inventory

Evaluated with model tag `fd001` at cost ratio \(R = 5.0\):

| Filename | Engines | Rows | Cols | Validation | Action @ R=5 | Outcome Summary |
|---|---|---|---|---|---|---|
| `sample_healthy_engine.csv` | 7 | 60 | 26 | PASS | `SAFE TO FLY` | Decision RUL: 97.5 cyc, Median: 112.2 cyc |
| `sample_degrading_engine.csv` | 40 | 133 | 26 | PASS | `PLAN SOON` | Decision RUL: 21.6 cyc, Median: 32.8 cyc |
| `sample_near_failure_engine.csv` | 12 | 170 | 26 | PASS | `PULL NOW` | Decision RUL: 0.0 cyc, Median: 3.3 cyc |
| `sample_short_sequence.csv` | 15 | 12 | 26 | PASS | `SAFE TO FLY` | Decision RUL: 108.9 cyc, Median: 121.2 cyc (replicate-padded) |
| `sample_fleet_5_engines.csv` | 1, 2, 3, 20, 40 | 523 | 26 | PASS | `Fleet mix: {'SAFE TO FLY': 3, 'PULL NOW': 1, 'PLAN SOON': 1}` | 5 engines processed |
| `sample_malformed.csv` | 1 | 31 | 25 | FAIL (Expected) | `N/A` | Errors: Missing required column(s): sensor_11. |

---

## Detailed File Descriptions & Actual Outcomes

### `sample_healthy_engine.csv`
- **Purpose:** Simulates an early-life healthy engine (first 60 cycles). Expected to validate cleanly and predict SAFE TO FLY.
- **Source:** Holdout engine 7 (FD001 val split)
- **Dimensions:** 60 rows, 26 columns
- **Validation Status:** `VALID`
- **Actual Model Predictions (FD001, R=5.0):**
  - **Predicted Action:** `SAFE TO FLY`
  - **Decision RUL:** `97.45` cycles
  - **Median RUL (q50):** `112.23` cycles
  - **Calibrated 80% Interval [lo, hi]:** `[92.03, 138.08]` cycles

### `sample_degrading_engine.csv`
- **Purpose:** Simulates an active degrading engine with true last RUL of 28 (inside 16–40). Expected to validate cleanly and predict PLAN SOON.
- **Source:** Test engine 40 (FD001 test fleet, true last RUL = 28)
- **Dimensions:** 133 rows, 26 columns
- **Validation Status:** `VALID`
- **Actual Model Predictions (FD001, R=5.0):**
  - **Predicted Action:** `PLAN SOON`
  - **Decision RUL:** `21.57` cycles
  - **Median RUL (q50):** `32.77` cycles
  - **Calibrated 80% Interval [lo, hi]:** `[19.70, 53.97]` cycles

### `sample_near_failure_engine.csv`
- **Purpose:** Simulates an engine operated to end-of-life (170 cycles). Expected to validate cleanly and predict PULL NOW.
- **Source:** Holdout engine 12 (FD001 val split, run-to-failure)
- **Dimensions:** 170 rows, 26 columns
- **Validation Status:** `VALID`
- **Actual Model Predictions (FD001, R=5.0):**
  - **Predicted Action:** `PULL NOW`
  - **Decision RUL:** `0.00` cycles
  - **Median RUL (q50):** `3.27` cycles
  - **Calibrated 80% Interval [lo, hi]:** `[0.00, 21.86]` cycles

### `sample_short_sequence.csv`
- **Purpose:** Simulates a freshly commissioned engine with only 12 cycles (< 30). Validates with a replicate-left-padding warning and predicts SAFE TO FLY.
- **Source:** Holdout engine 15 (FD001 calib split, first 12 cycles)
- **Dimensions:** 12 rows, 26 columns
- **Validation Status:** `VALID`
- **Warnings:**
  - `WARNING: Engine 15 has 12 cycles (< 30 cycles); sequence will be replicate-left-padded.`
- **Actual Model Predictions (FD001, R=5.0):**
  - **Predicted Action:** `SAFE TO FLY`
  - **Decision RUL:** `108.92` cycles
  - **Median RUL (q50):** `121.16` cycles
  - **Calibrated 80% Interval [lo, hi]:** `[104.62, 142.38]` cycles

### `sample_fleet_5_engines.csv`
- **Purpose:** Simulates a multi-engine airline fleet upload (5 engines, 523 cycles) spanning all three maintenance actions (SAFE TO FLY, PLAN SOON, PULL NOW).
- **Source:** Test engines [1, 2, 3, 20, 40] (FD001 test fleet)
- **Dimensions:** 523 rows, 26 columns
- **Validation Status:** `VALID`
- **Actual Model Predictions (FD001, R=5.0):**
  - **Fleet Breakdown:** `Fleet mix: {'SAFE TO FLY': 3, 'PULL NOW': 1, 'PLAN SOON': 1}`
  - **Per-Engine Prediction Summary:**
    | Engine ID | Last Cycle | Median RUL (q50) | Decision RUL | Action |
    |---|---|---|---|---|
    | 20 | 184 | 21.01 | 8.09 | `PULL NOW` |
    | 40 | 133 | 32.77 | 21.57 | `PLAN SOON` |
    | 3 | 126 | 60.57 | 43.13 | `SAFE TO FLY` |
    | 1 | 31 | 108.59 | 94.13 | `SAFE TO FLY` |
    | 2 | 49 | 120.58 | 107.11 | `SAFE TO FLY` |

### `sample_malformed.csv`
- **Purpose:** Negative test sample: missing sensor_11 column and non-numeric value in sensor_2. Expected to fail schema validation with descriptive error messages.
- **Source:** Corrupted test engine 1 (FD001 test fleet)
- **Dimensions:** 31 rows, 25 columns
- **Validation Status:** `INVALID (Errors Raised)`
- **Expected Errors:**
  - `Missing required column(s): sensor_11.`

