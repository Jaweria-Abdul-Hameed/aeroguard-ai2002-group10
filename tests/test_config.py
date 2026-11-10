from pathlib import Path

import pytest

from aeroguard import config as c


def test_core_sequence_and_target_constants() -> None:
    assert c.SEED == 42
    assert c.CNN_SEEDS == (42, 7, 2026)
    assert c.WINDOW == 30
    assert c.RUL_CAP == 125
    assert c.FIG_DPI == 150


def test_quantiles_and_calibration_constants() -> None:
    assert list(c.QUANTILES) == sorted(c.QUANTILES)
    assert c.QUANTILES[c.MEDIAN_INDEX] == 0.5
    assert c.INTERVAL_LOW_Q in c.QUANTILES
    assert c.INTERVAL_HIGH_Q in c.QUANTILES
    assert c.INTERVAL_LOW_Q < c.INTERVAL_HIGH_Q
    assert c.TARGET_COVERAGE == pytest.approx(c.INTERVAL_HIGH_Q - c.INTERVAL_LOW_Q)
    assert c.CQR_ALPHA == pytest.approx(1.0 - c.TARGET_COVERAGE)
    assert sum(c.SPLIT_FRACTIONS) == pytest.approx(1.0)
    assert len(c.SPLIT_FRACTIONS) == 3


def test_features_and_dropped_sensors() -> None:
    assert len(c.FEATURES_14) == 14
    assert len(set(c.FEATURES_14)) == 14
    dropped_names = {f"sensor_{idx}" for idx in c.FD001_DROP_SENSORS}
    assert dropped_names.isdisjoint(set(c.FEATURES_14))
    for feat in c.FEATURES_14:
        assert feat in c.RAW_COLUMNS
        assert feat in c.SENSOR_INFO
    assert c.SETTINGS == ["setting_1", "setting_2", "setting_3"]
    assert c.N_REGIMES == 6


def test_thresholds_actions_and_policy_constants() -> None:
    assert 0 < c.PULL_THRESHOLD < c.PLAN_THRESHOLD < c.RUL_CAP
    assert c.R_MIN < c.R_DEFAULT < c.R_MAX
    assert len(c.ACTIONS) == 3
    assert set(c.ACTIONS) == {"PULL NOW", "PLAN SOON", "SAFE TO FLY"}
    for action in c.ACTIONS:
        color = c.ACTION_COLORS[action]
        assert isinstance(color, str)
        assert color.startswith("#") and len(color) == 7
    assert c.POLICY_COST_WASTED_CYCLE > 0
    assert c.POLICY_COST_FAILURE > c.POLICY_COST_WASTED_CYCLE
    assert list(c.POLICY_R_GRID) == sorted(c.POLICY_R_GRID)
    assert c.POLICY_R_GRID[0] >= c.R_MIN and c.POLICY_R_GRID[-1] <= c.R_MAX


def test_dataset_schema_and_expected_rows() -> None:
    assert len(c.RAW_COLUMNS) == 26
    assert len(set(c.RAW_COLUMNS)) == 26
    assert c.RAW_COLUMNS[:5] == ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
    assert len(c.SENSOR_INFO) == 21
    for idx in range(1, 22):
        col = f"sensor_{idx}"
        assert col in c.RAW_COLUMNS
        symbol, desc, unit = c.SENSOR_INFO[col]
        assert symbol and desc and unit
    assert c.SUBSETS == ("FD001", "FD002", "FD003", "FD004")
    assert set(c.EXPECTED_ROWS.keys()) == set(c.SUBSETS)
    for subset in c.SUBSETS:
        counts = c.EXPECTED_ROWS[subset]
        assert set(counts.keys()) == {"train", "test", "train_engines", "test_engines"}
        assert counts["train"] > counts["train_engines"] > 0
        assert counts["test"] > counts["test_engines"] > 0


def test_paths_under_root() -> None:
    assert isinstance(c.ROOT, Path)
    assert (c.ROOT / "aeroguard" / "config.py").is_file()
    path_vars = [
        c.DATA_RAW,
        c.DATA_PROCESSED,
        c.DATA_SAMPLE,
        c.MODELS_DIR,
        c.REPORTS_DIR,
        c.FIGURES_DIR,
        c.METRICS_DIR,
        c.TABLES_DIR,
        c.SCREENSHOTS_DIR,
    ]
    for path in path_vars:
        assert isinstance(path, Path)
        assert path.is_relative_to(c.ROOT)
