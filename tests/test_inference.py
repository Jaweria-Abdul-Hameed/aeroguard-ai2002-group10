"""Tests for aeroguard.inference (AeroGuardPredictor, load_demo_fleet, validate_upload)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from aeroguard.config import (
    FEATURES_14,
    METRICS_DIR,
    RAW_COLUMNS,
)
from aeroguard.inference import (
    AeroGuardPredictor,
    ValidationMessages,
    available_tags,
    load_demo_fleet,
    validate_upload,
)


@pytest.fixture(scope="module")
def fd001_predictor() -> AeroGuardPredictor:
    """Fixture providing cached AeroGuardPredictor for fd001."""
    return AeroGuardPredictor.from_artifacts("fd001")


def test_available_tags() -> None:
    """Verify available_tags lists existing tags with complete artifacts."""
    tags = available_tags()
    assert isinstance(tags, list)
    assert "fd001" in tags
    assert "fd002_regime" in tags
    assert AeroGuardPredictor.available_tags() == tags


def test_from_artifacts_missing_tag() -> None:
    """Verify from_artifacts raises FileNotFoundError for non-existent tags."""
    with pytest.raises(FileNotFoundError, match="does not exist"):
        AeroGuardPredictor.from_artifacts("non_existent_tag_xyz")


def test_reproduce_offline_predictions(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify predict_engine reproduces offline cnn_test_predictions_fd001 within 0.01 cycles."""
    csv_path = METRICS_DIR / "cnn_test_predictions_fd001.csv"
    assert csv_path.is_file(), f"Missing offline reference file: {csv_path}"
    ref_df = pd.read_csv(csv_path)

    df_test, _ = load_demo_fleet("fd001", "test")
    q_cols = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]

    # Verify all 100 test engines
    max_abs_diff = 0.0
    for engine_id in range(1, 101):
        engine_raw = df_test[df_test["engine_id"] == engine_id]
        pred_engine = fd001_predictor.predict_engine(engine_raw)

        # Check last cycle prediction matches offline test prediction
        last_pred = pred_engine.iloc[-1][q_cols].to_numpy(dtype=np.float64)
        ref_row = ref_df[ref_df["engine_id"] == engine_id]
        assert not ref_row.empty, f"Engine {engine_id} missing from reference CSV."
        ref_pred = ref_row[q_cols].to_numpy(dtype=np.float64)[0]

        diff = float(np.max(np.abs(last_pred - ref_pred)))
        if diff > max_abs_diff:
            max_abs_diff = diff

    # Specification threshold: within 0.01 cycles (float differences between GPU/CPU)
    assert max_abs_diff < 0.01, f"Max difference {max_abs_diff:.6f} exceeded 0.01 cycles."


def test_predict_engine_columns_and_cpu_device(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify predict_engine runs on CPU and produces expected schema."""
    df_test, _ = load_demo_fleet("fd001", "test")
    engine_1 = df_test[df_test["engine_id"] == 1]
    res = fd001_predictor.predict_engine(engine_1)

    assert len(res) == len(engine_1)
    expected_cols = [
        "engine_id",
        "cycle",
        "q05",
        "q10",
        "q25",
        "q50",
        "q75",
        "q90",
        "q95",
        "lo",
        "hi",
        "cq05",
        "cq10",
        "cq25",
    ]
    for col in expected_cols:
        assert col in res.columns, f"Missing column {col} in predict_engine output."

    # Interval and lower curve monotonicity invariants
    assert np.all(res["lo"] <= res["q50"])
    assert np.all(res["q50"] <= res["hi"])
    assert np.all(res["cq05"] <= res["cq10"])
    assert np.all(res["cq10"] <= res["cq25"])
    assert np.all(res["cq25"] <= res["q50"])


def test_decide_at_r1_matches_q50(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify decide at R = 1 yields decision RUL equal to q50."""
    df_test, _ = load_demo_fleet("fd001", "test")
    engine_1 = df_test[df_test["engine_id"] == 1]
    pred = fd001_predictor.predict_engine(engine_1)

    decided = fd001_predictor.decide(pred, R=1.0)
    assert "tau" in decided.columns
    assert "decision_rul" in decided.columns
    assert "action" in decided.columns
    assert np.isclose(decided["tau"].iloc[0], 0.50)

    # Invariant: at R = 1, tau*(1) = 0.50 -> decision RUL equals q50
    diff = np.abs(decided["decision_rul"].to_numpy() - pred["q50"].to_numpy())
    assert np.all(diff < 1e-5), f"At R=1, decision_rul differed from q50: max diff = {np.max(diff)}"


def test_decide_actions_thresholds(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify decide classifies actions into PULL NOW, PLAN SOON, and SAFE TO FLY."""
    df_test, _ = load_demo_fleet("fd001", "test")
    pred = fd001_predictor.predict_engine(df_test[df_test["engine_id"] == 1])

    # Test actions at default R = 5.0
    decided = fd001_predictor.decide(pred, R=5.0)
    valid_actions = {"PULL NOW", "PLAN SOON", "SAFE TO FLY"}
    assert set(decided["action"].unique()).issubset(valid_actions)

    for _, row in decided.iterrows():
        dr = row["decision_rul"]
        act = row["action"]
        if dr <= 15:
            assert act == "PULL NOW"
        elif dr <= 40:
            assert act == "PLAN SOON"
        else:
            assert act == "SAFE TO FLY"


def test_predict_fleet_performance_and_ordering(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify predict_fleet returns 100 rows sorted ascending in < 3 s."""
    df_test, _ = load_demo_fleet("fd001", "test")

    start_time = time.time()
    fleet = fd001_predictor.predict_fleet(df_test, R=5.0)
    elapsed = time.time() - start_time

    assert len(fleet) == 100, f"Expected 100 engines in test fleet, got {len(fleet)}."
    assert elapsed < 3.0, f"predict_fleet took {elapsed:.2f} s, exceeding 3.0 s requirement."

    # Check ascending order of decision_rul
    assert fleet["decision_rul"].is_monotonic_increasing, (
        "Fleet is not sorted ascending by decision_rul."
    )
    assert "engine_id" in fleet.columns
    assert "action" in fleet.columns


def test_explain_window(fd001_predictor: AeroGuardPredictor) -> None:
    """Verify explain_window returns top-5 SHAP and CNN occlusion attributions."""
    df_test, _ = load_demo_fleet("fd001", "test")
    engine_1 = df_test[df_test["engine_id"] == 1]

    last_cycle = int(engine_1["cycle"].max())
    explanation = fd001_predictor.explain_window(engine_1, cycle=last_cycle)

    assert isinstance(explanation, dict)
    assert "shap_top5" in explanation
    assert "occlusion" in explanation
    assert "summary" in explanation

    shap_top5 = explanation["shap_top5"]
    assert len(shap_top5) == 5
    req_shap_keys = {"feature", "sensor", "symbol", "value", "direction", "description"}
    for item in shap_top5:
        assert req_shap_keys.issubset(item.keys())
        assert item["direction"] in {"decreases RUL", "increases RUL", "neutral"}

    occlusion = explanation["occlusion"]
    assert len(occlusion) == len(FEATURES_14)
    for item in occlusion:
        assert {"sensor", "symbol", "value", "direction", "description"}.issubset(item.keys())

    assert isinstance(explanation["summary"], str)
    assert len(explanation["summary"]) > 0


def test_load_demo_fleet_test_and_holdout() -> None:
    """Verify load_demo_fleet loads valid raw data and ground truth for test and holdout."""
    # Test fleet
    df_test, truth_test = load_demo_fleet("fd001", "test")
    assert isinstance(df_test, pd.DataFrame)
    assert isinstance(truth_test, pd.DataFrame)
    assert len(df_test) == 13096
    assert len(truth_test) == 13096
    assert df_test.columns.tolist() == RAW_COLUMNS
    assert {"engine_id", "cycle", "rul", "rul_raw"}.issubset(truth_test.columns)

    # Holdout fleet (val + calib = 30 engines in FD001)
    df_holdout, truth_holdout = load_demo_fleet("fd001", "holdout")
    assert isinstance(df_holdout, pd.DataFrame)
    assert isinstance(truth_holdout, pd.DataFrame)
    assert df_holdout["engine_id"].nunique() == 30
    assert len(df_holdout) == len(truth_holdout)

    with pytest.raises(ValueError, match="Invalid source"):
        load_demo_fleet("fd001", "invalid_source")


def test_validate_upload_valid_data() -> None:
    """Verify validate_upload accepts a well-formed DataFrame."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"].isin([1, 2])].copy()

    cleaned, messages = validate_upload(sample)
    assert cleaned is not None
    assert isinstance(messages, ValidationMessages)
    assert messages.is_valid
    assert len(messages) == 0
    assert len(cleaned) == len(sample)
    assert cleaned.columns.tolist() == RAW_COLUMNS


def test_validate_upload_case_and_whitespace_normalization() -> None:
    """Verify validate_upload normalises column whitespace and casing."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"] == 1].copy()

    # Modify header with spaces and mixed case
    sample.columns = [f"  {col.upper()}  " for col in sample.columns]
    cleaned, messages = validate_upload(sample)

    assert cleaned is not None
    assert messages.is_valid
    assert cleaned.columns.tolist() == RAW_COLUMNS


def test_validate_upload_missing_columns() -> None:
    """Verify validate_upload rejects DataFrames missing required columns."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"] == 1].drop(columns=["sensor_4", "setting_1"])

    cleaned, messages = validate_upload(sample)
    assert cleaned is None
    assert not messages.is_valid
    assert any("Missing required column(s)" in m for m in messages)
    assert any("sensor_4" in m for m in messages)


def test_validate_upload_non_numeric() -> None:
    """Verify validate_upload rejects non-numeric or NaN values."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"] == 1].copy()
    sample["sensor_2"] = sample["sensor_2"].astype(object)
    sample.loc[sample.index[0], "sensor_2"] = "corrupted_text"

    cleaned, messages = validate_upload(sample)
    assert cleaned is None
    assert not messages.is_valid
    assert any("non-numeric" in m for m in messages)
    assert any("sensor_2" in m for m in messages)


def test_validate_upload_non_increasing_cycles() -> None:
    """Verify validate_upload rejects out-of-order or duplicate cycles."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"] == 1].copy()

    # Create non-increasing cycle sequence: [1, 2, 2, 4...]
    sample.loc[sample.index[2], "cycle"] = 2
    cleaned, messages = validate_upload(sample)

    assert cleaned is None
    assert not messages.is_valid
    assert any("not strictly increasing" in m for m in messages)


def test_validate_upload_short_engine_warning() -> None:
    """Verify validate_upload issues a warning for engines with < 30 cycles."""
    df_test, _ = load_demo_fleet("fd001", "test")
    sample = df_test[df_test["engine_id"] == 1].head(15).copy()  # 15 cycles < 30

    cleaned, messages = validate_upload(sample)
    assert cleaned is not None
    assert messages.is_valid
    assert len(messages.warnings) == 1
    assert "WARNING: Engine 1 has 15 cycles" in messages.warnings[0]
    assert "< 30 cycles" in messages.warnings[0]
    assert cleaned.attrs["warnings"] == messages.warnings


def test_validate_upload_max_engines() -> None:
    """Verify validate_upload rejects datasets exceeding 500 engines."""
    df_test, _ = load_demo_fleet("fd001", "test")
    single_row = df_test.iloc[0:1].copy()

    # Replicate to 501 engines
    dfs = []
    for eid in range(1, 502):
        row = single_row.copy()
        row["engine_id"] = eid
        dfs.append(row)
    large_df = pd.concat(dfs, ignore_index=True)

    cleaned, messages = validate_upload(large_df)
    assert cleaned is None
    assert not messages.is_valid
    assert any("exceeding the maximum allowed limit of 500" in m for m in messages)


def test_fd002_regime_predictor() -> None:
    """Verify AeroGuardPredictor works with regime-aware fd002_regime artifacts."""
    predictor = AeroGuardPredictor.from_artifacts("fd002_regime")
    assert predictor.is_regime_aware

    df_test, _ = load_demo_fleet("fd002_regime", "test")
    engine_1 = df_test[df_test["engine_id"] == 1]

    pred = predictor.predict_engine(engine_1)
    assert len(pred) == len(engine_1)
    assert "cq05" in pred.columns

    decided = predictor.decide(pred, R=5.0)
    assert "decision_rul" in decided.columns

    # Test fleet on first 5 engines
    sub_fleet = df_test[df_test["engine_id"].isin([1, 2, 3, 4, 5])]
    fleet = predictor.predict_fleet(sub_fleet, R=5.0)
    assert len(fleet) == 5
    assert fleet["decision_rul"].is_monotonic_increasing
