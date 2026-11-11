"""Unit and integration tests for sample CSV datasets and generation scripts.

Tests cover:
- Verification of all 6 sample CSV files and README in ``data/sample/``.
- Ingest and validation through :func:`aeroguard.inference.validate_upload`.
- Model inference through :class:`aeroguard.inference.AeroGuardPredictor` at R = 5.0.
- Negative test verification on ``sample_malformed.csv``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from aeroguard.config import (
    DATA_SAMPLE,
    PLAN_THRESHOLD,
    PULL_THRESHOLD,
    R_DEFAULT,
    RAW_COLUMNS,
)
from aeroguard.data import load_test_rul
from aeroguard.inference import AeroGuardPredictor, validate_upload
from scripts.make_samples import build_samples, evaluate_samples


@pytest.fixture(scope="module")
def predictor() -> AeroGuardPredictor:
    """Fixture providing CPU AeroGuardPredictor for model tag 'fd001'."""
    return AeroGuardPredictor.from_artifacts("fd001")


def test_sample_files_exist() -> None:
    """Verify all 6 CSV sample files and README.md exist with non-zero size."""
    expected_files = [
        "README.md",
        "sample_healthy_engine.csv",
        "sample_degrading_engine.csv",
        "sample_near_failure_engine.csv",
        "sample_short_sequence.csv",
        "sample_fleet_5_engines.csv",
        "sample_malformed.csv",
    ]
    for fname in expected_files:
        fpath = DATA_SAMPLE / fname
        assert fpath.is_file(), f"Sample file {fname} does not exist at {fpath}."
        assert fpath.stat().st_size > 0, f"Sample file {fname} is empty."


def test_sample_healthy_engine(predictor: AeroGuardPredictor) -> None:
    """Verify sample_healthy_engine.csv validates cleanly and predicts SAFE TO FLY."""
    df = pd.read_csv(DATA_SAMPLE / "sample_healthy_engine.csv")
    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == 60
    assert df["engine_id"].nunique() == 1
    assert df["engine_id"].iloc[0] == 7
    assert df["cycle"].tolist() == list(range(1, 61))

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is True
    assert len(msgs.errors) == 0
    assert len(msgs.warnings) == 0
    assert cleaned is not None

    fleet_pred = predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(fleet_pred) == 1
    row = fleet_pred.iloc[0]
    assert row["action"] == "SAFE TO FLY"
    assert row["decision_rul"] > PLAN_THRESHOLD


def test_sample_degrading_engine(predictor: AeroGuardPredictor) -> None:
    """Verify sample_degrading_engine.csv validates cleanly and predicts PLAN SOON."""
    df = pd.read_csv(DATA_SAMPLE / "sample_degrading_engine.csv")
    assert list(df.columns) == RAW_COLUMNS
    assert df["engine_id"].nunique() == 1
    eid = int(df["engine_id"].iloc[0])
    assert eid == 40
    assert len(df) == 133

    # Check true last RUL is in [16, 40]
    rul_test = load_test_rul("FD001")
    true_rul = int(rul_test.loc[eid])
    assert 16 <= true_rul <= 40

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is True
    assert len(msgs.errors) == 0
    assert len(msgs.warnings) == 0
    assert cleaned is not None

    fleet_pred = predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(fleet_pred) == 1
    row = fleet_pred.iloc[0]
    assert row["action"] == "PLAN SOON"
    assert PULL_THRESHOLD < row["decision_rul"] <= PLAN_THRESHOLD


def test_sample_near_failure_engine(predictor: AeroGuardPredictor) -> None:
    """Verify sample_near_failure_engine.csv validates cleanly and predicts PULL NOW."""
    df = pd.read_csv(DATA_SAMPLE / "sample_near_failure_engine.csv")
    assert list(df.columns) == RAW_COLUMNS
    assert df["engine_id"].nunique() == 1
    assert df["engine_id"].iloc[0] == 12
    assert len(df) == 170

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is True
    assert len(msgs.errors) == 0
    assert len(msgs.warnings) == 0
    assert cleaned is not None

    fleet_pred = predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(fleet_pred) == 1
    row = fleet_pred.iloc[0]
    assert row["action"] == "PULL NOW"
    assert row["decision_rul"] <= PULL_THRESHOLD


def test_sample_short_sequence(predictor: AeroGuardPredictor) -> None:
    """Verify sample_short_sequence.csv (< 30 cycles) issues warning and predicts."""
    df = pd.read_csv(DATA_SAMPLE / "sample_short_sequence.csv")
    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == 12
    assert df["engine_id"].nunique() == 1
    assert df["engine_id"].iloc[0] == 15

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is True
    assert len(msgs.errors) == 0
    assert len(msgs.warnings) == 1
    assert "replicate-left-padded" in msgs.warnings[0]
    assert cleaned is not None

    fleet_pred = predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(fleet_pred) == 1
    row = fleet_pred.iloc[0]
    assert row["action"] == "SAFE TO FLY"
    assert row["decision_rul"] > PLAN_THRESHOLD


def test_sample_fleet_5_engines(predictor: AeroGuardPredictor) -> None:
    """Verify sample_fleet_5_engines.csv validates and covers all 3 operational actions."""
    df = pd.read_csv(DATA_SAMPLE / "sample_fleet_5_engines.csv")
    assert list(df.columns) == RAW_COLUMNS
    unique_eids = sorted(df["engine_id"].unique())
    assert unique_eids == [1, 2, 3, 20, 40]
    assert len(df) == 523

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is True
    assert len(msgs.errors) == 0
    assert len(msgs.warnings) == 0
    assert cleaned is not None

    fleet_pred = predictor.predict_fleet(cleaned, R=R_DEFAULT)
    assert len(fleet_pred) == 5
    actions = set(fleet_pred["action"].unique())
    assert actions == {"SAFE TO FLY", "PLAN SOON", "PULL NOW"}


def test_sample_malformed() -> None:
    """Verify sample_malformed.csv triggers schema errors for missing column and non-numeric."""
    df = pd.read_csv(DATA_SAMPLE / "sample_malformed.csv")
    assert "sensor_11" not in df.columns
    assert len(df.columns) == 25

    cleaned, msgs = validate_upload(df)
    assert msgs.is_valid is False
    assert cleaned is None
    assert any("sensor_11" in err for err in msgs.errors)

    # When sensor_11 is restored, it should fail on the non-numeric value in sensor_2
    df_fixed_col = df.copy()
    df_fixed_col["sensor_11"] = 100.0
    cleaned2, msgs2 = validate_upload(df_fixed_col)
    assert msgs2.is_valid is False
    assert cleaned2 is None
    assert any("sensor_2" in err for err in msgs2.errors)


def test_build_and_evaluate_functions(tmp_path: pytest.TempPathFactory) -> None:
    """Verify build_samples and evaluate_samples operate cleanly on a temporary directory."""
    temp_dir = tmp_path / "samples"
    meta = build_samples(output_dir=temp_dir, subset="FD001")
    assert len(meta) == 6
    eval_results = evaluate_samples(meta, tag="fd001", r_ratio=5.0)
    assert len(eval_results) == 6
    assert eval_results["sample_healthy_engine.csv"]["is_valid"] is True
    assert eval_results["sample_malformed.csv"]["is_valid"] is False
