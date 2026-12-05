"""Central configuration constants, dataset metadata, and repository paths for AeroGuard.

All modules in ``aeroguard``, ``scripts``, ``tests``, and ``app.py`` import model
hyperparameters, decision thresholds, quantile grids, sensor definitions, and
filesystem paths from this single source of truth (matching ``docs/SPEC.md`` §3–§4).
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility & sequence / target settings (SPEC §3)
# ---------------------------------------------------------------------------
SEED: int = 42
CNN_SEEDS: tuple[int, ...] = (42, 7, 2026)
WINDOW: int = 30  # cycles per input window
RUL_CAP: int = 125  # piecewise-linear target cap

# ---------------------------------------------------------------------------
# Quantiles, conformal calibration, and splitting (SPEC §3)
# ---------------------------------------------------------------------------
QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
MEDIAN_INDEX: int = 3  # index of 0.50 in QUANTILES
INTERVAL_LOW_Q, INTERVAL_HIGH_Q = 0.10, 0.90  # 80 % display interval
TARGET_COVERAGE: float = 0.80
CQR_ALPHA: float = 0.20  # 1 - TARGET_COVERAGE
SPLIT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)  # train / val / calib

# ---------------------------------------------------------------------------
# Cost-aware maintenance decision rule (SPEC §3)
# ---------------------------------------------------------------------------
PULL_THRESHOLD: int = 15  # decision RUL <= 15 -> PULL NOW
PLAN_THRESHOLD: int = 40  # 15 < decision RUL <= 40 -> PLAN SOON, else SAFE TO FLY
R_MIN, R_MAX, R_DEFAULT = 1.0, 20.0, 5.0
ACTIONS: tuple[str, ...] = ("PULL NOW", "PLAN SOON", "SAFE TO FLY")
ACTION_COLORS: dict[str, str] = {
    "PULL NOW": "#C62828",
    "PLAN SOON": "#F9A825",
    "SAFE TO FLY": "#2E7D32",
}

# ---------------------------------------------------------------------------
# Features, sensors, and operating regimes (SPEC §3 & §4)
# ---------------------------------------------------------------------------
FD001_DROP_SENSORS: tuple[int, ...] = (1, 5, 6, 10, 16, 18, 19)
FEATURES_14: list[str] = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]
SETTINGS: list[str] = ["setting_1", "setting_2", "setting_3"]
N_REGIMES: int = 6

# ---------------------------------------------------------------------------
# Inference input guard
# ---------------------------------------------------------------------------
# Largest standardised sensor magnitude accepted from users. The FD001 train split peaks
# near 8 sigma; wrong units or a different operating condition produce tens to thousands,
# where the networks extrapolate without bound (e.g. 50 000 "cycles" for all-zero sensors).
MAX_INPUT_ABS_Z: float = 10.0

# ---------------------------------------------------------------------------
# Policy simulation parameters (SPEC §3)
# ---------------------------------------------------------------------------
POLICY_COST_WASTED_CYCLE: float = 1.0  # cost units per wasted cycle of life
POLICY_COST_FAILURE: float = 150.0  # cost units per in-service failure
POLICY_R_GRID: tuple[int, ...] = (1, 2, 3, 5, 8, 10, 15, 20)

# ---------------------------------------------------------------------------
# Dataset schema and expected sizes (SPEC §4)
# ---------------------------------------------------------------------------
SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")

RAW_COLUMNS: list[str] = [
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *[f"sensor_{idx}" for idx in range(1, 22)],
]

EXPECTED_ROWS: dict[str, dict[str, int]] = {
    "FD001": {"train": 20631, "test": 13096, "train_engines": 100, "test_engines": 100},
    "FD002": {"train": 53759, "test": 33991, "train_engines": 260, "test_engines": 259},
    "FD003": {"train": 24720, "test": 16596, "train_engines": 100, "test_engines": 100},
    "FD004": {"train": 61249, "test": 41214, "train_engines": 249, "test_engines": 248},
}

SENSOR_INFO: dict[str, tuple[str, str, str]] = {
    "sensor_1": ("T2", "Total temperature at fan inlet", "°R"),
    "sensor_2": ("T24", "Total temperature at LPC outlet", "°R"),
    "sensor_3": ("T30", "Total temperature at HPC outlet", "°R"),
    "sensor_4": ("T50", "Total temperature at LPT outlet", "°R"),
    "sensor_5": ("P2", "Pressure at fan inlet", "psia"),
    "sensor_6": ("P15", "Total pressure in bypass duct", "psia"),
    "sensor_7": ("P30", "Total pressure at HPC outlet", "psia"),
    "sensor_8": ("Nf", "Physical fan speed", "rpm"),
    "sensor_9": ("Nc", "Physical core speed", "rpm"),
    "sensor_10": ("epr", "Engine pressure ratio (P50/P2)", "–"),
    "sensor_11": ("Ps30", "Static pressure at HPC outlet", "psia"),
    "sensor_12": ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "sensor_13": ("NRf", "Corrected fan speed", "rpm"),
    "sensor_14": ("NRc", "Corrected core speed", "rpm"),
    "sensor_15": ("BPR", "Bypass ratio", "–"),
    "sensor_16": ("farB", "Burner fuel-air ratio", "–"),
    "sensor_17": ("htBleed", "Bleed enthalpy", "–"),
    "sensor_18": ("Nf_dmd", "Demanded fan speed", "rpm"),
    "sensor_19": ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "sensor_20": ("W31", "HPT coolant bleed", "lbm/s"),
    "sensor_21": ("W32", "LPT coolant bleed", "lbm/s"),
}

# ---------------------------------------------------------------------------
# Plotting & repository paths (SPEC §3)
# ---------------------------------------------------------------------------
FIG_DPI: int = 150

ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
DATA_SAMPLE: Path = ROOT / "data" / "sample"
MODELS_DIR: Path = ROOT / "models"
REPORTS_DIR: Path = ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
METRICS_DIR: Path = REPORTS_DIR / "metrics"
TABLES_DIR: Path = REPORTS_DIR / "tables"
SCREENSHOTS_DIR: Path = REPORTS_DIR / "screenshots"
