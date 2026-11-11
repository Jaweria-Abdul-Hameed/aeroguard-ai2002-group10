"""Upload flow hardening and app input edge case tests for AeroGuard.

Verifies:
- Documented outcomes in ``data/sample/README.md`` for all 6 sample CSV files
  evaluated via :func:`aeroguard.inference.validate_upload` and
  :class:`aeroguard.inference.AeroGuardPredictor`.
- In-memory edge cases: empty file, header-only, single row, large payload (> 5 MB),
  wrong delimiter, duplicate cycles, multiple engines, and short sequences (< 30 cycles).
- Pure upload ingestion function :func:`aeroguard.ui.inspector.handle_uploaded_dataframe`
  across diverse input types (DataFrames, bytes, strings, streams, corrupt syntax).
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from aeroguard.config import (
    DATA_SAMPLE,
    RAW_COLUMNS,
)
from aeroguard.inference import AeroGuardPredictor, validate_upload
from aeroguard.ui.inspector import handle_uploaded_dataframe


@pytest.fixture(scope="module")
def predictor() -> AeroGuardPredictor:
    """Fixture providing CPU AeroGuardPredictor for model tag 'fd001'."""
    return AeroGuardPredictor.from_artifacts("fd001")


# ---------------------------------------------------------------------------
# Part 1: Verification of data/sample/*.csv files against README.md outcomes
# ---------------------------------------------------------------------------


def test_sample_healthy_engine_documented_outcomes(predictor: AeroGuardPredictor) -> None:
    """Verify sample_healthy_engine.csv matches README.md outcomes at R=5.0."""
    csv_path = DATA_SAMPLE / "sample_healthy_engine.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert len(df_raw) == 60
    assert df_raw["engine_id"].iloc[0] == 7

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.errors) == 0
    assert len(messages.warnings) == 0

    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 60
    decided = predictor.decide(preds, R=5.0)

    last_row = decided.iloc[-1]
    assert last_row["action"] == "SAFE TO FLY"
    assert last_row["decision_rul"] == pytest.approx(97.45, abs=0.5)
    assert last_row["q50"] == pytest.approx(112.23, abs=0.5)
    assert last_row["lo"] == pytest.approx(92.03, abs=0.5)
    assert last_row["hi"] == pytest.approx(138.08, abs=0.5)


def test_sample_degrading_engine_documented_outcomes(predictor: AeroGuardPredictor) -> None:
    """Verify sample_degrading_engine.csv matches README.md outcomes at R=5.0."""
    csv_path = DATA_SAMPLE / "sample_degrading_engine.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert len(df_raw) == 133
    assert df_raw["engine_id"].iloc[0] == 40

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.errors) == 0
    assert len(messages.warnings) == 0

    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 133
    decided = predictor.decide(preds, R=5.0)

    last_row = decided.iloc[-1]
    assert last_row["action"] == "PLAN SOON"
    assert last_row["decision_rul"] == pytest.approx(21.57, abs=0.5)
    assert last_row["q50"] == pytest.approx(32.77, abs=0.5)
    assert last_row["lo"] == pytest.approx(19.70, abs=0.5)
    assert last_row["hi"] == pytest.approx(53.97, abs=0.5)


def test_sample_near_failure_engine_documented_outcomes(predictor: AeroGuardPredictor) -> None:
    """Verify sample_near_failure_engine.csv matches README.md outcomes at R=5.0."""
    csv_path = DATA_SAMPLE / "sample_near_failure_engine.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert len(df_raw) == 170
    assert df_raw["engine_id"].iloc[0] == 12

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.errors) == 0
    assert len(messages.warnings) == 0

    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 170
    decided = predictor.decide(preds, R=5.0)

    last_row = decided.iloc[-1]
    assert last_row["action"] == "PULL NOW"
    assert last_row["decision_rul"] == pytest.approx(0.00, abs=0.1)
    assert last_row["q50"] == pytest.approx(3.27, abs=0.5)
    assert last_row["lo"] == pytest.approx(0.00, abs=0.1)
    assert last_row["hi"] == pytest.approx(21.86, abs=0.5)


def test_sample_short_sequence_documented_outcomes(predictor: AeroGuardPredictor) -> None:
    """Verify sample_short_sequence.csv matches README.md outcomes (warning + padding)."""
    csv_path = DATA_SAMPLE / "sample_short_sequence.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert len(df_raw) == 12
    assert df_raw["engine_id"].iloc[0] == 15

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.errors) == 0
    assert len(messages.warnings) == 1
    assert "WARNING: Engine 15 has 12 cycles (< 30 cycles)" in messages.warnings[0]
    assert "replicate-left-padded" in messages.warnings[0]

    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 12
    decided = predictor.decide(preds, R=5.0)

    last_row = decided.iloc[-1]
    assert last_row["action"] == "SAFE TO FLY"
    assert last_row["decision_rul"] == pytest.approx(108.92, abs=0.5)
    assert last_row["q50"] == pytest.approx(121.16, abs=0.5)
    assert last_row["lo"] == pytest.approx(104.62, abs=0.5)
    assert last_row["hi"] == pytest.approx(142.38, abs=0.5)


def test_sample_fleet_5_engines_documented_outcomes(predictor: AeroGuardPredictor) -> None:
    """Verify sample_fleet_5_engines.csv processes 5 engines and matches README.md mix."""
    csv_path = DATA_SAMPLE / "sample_fleet_5_engines.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert len(df_raw) == 523
    assert set(df_raw["engine_id"].unique()) == {1, 2, 3, 20, 40}

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is not None
    assert messages.is_valid is True

    # 1. Single-engine trajectory predictions for each engine
    expected_actions = {
        20: ("PULL NOW", 8.09, 21.01),
        40: ("PLAN SOON", 21.57, 32.77),
        3: ("SAFE TO FLY", 43.13, 60.57),
        1: ("SAFE TO FLY", 94.13, 108.59),
        2: ("SAFE TO FLY", 107.11, 120.58),
    }

    for eid, (exp_action, exp_dec_rul, exp_q50) in expected_actions.items():
        eng_df = cleaned[cleaned["engine_id"] == eid].copy()
        eng_preds = predictor.predict_engine(eng_df)
        eng_decided = predictor.decide(eng_preds, R=5.0)
        last_pred = eng_decided.iloc[-1]
        assert last_pred["action"] == exp_action
        assert last_pred["decision_rul"] == pytest.approx(exp_dec_rul, abs=0.5)
        assert last_pred["q50"] == pytest.approx(exp_q50, abs=0.5)

    # 2. Fleet-level predictions
    fleet_plan = predictor.predict_fleet(cleaned, R=5.0)
    assert len(fleet_plan) == 5
    # Fleet plan must be sorted ascending by decision_rul
    assert fleet_plan["decision_rul"].is_monotonic_increasing
    action_counts = fleet_plan["action"].value_counts().to_dict()
    assert action_counts == {"SAFE TO FLY": 3, "PULL NOW": 1, "PLAN SOON": 1}


def test_sample_malformed_documented_outcomes() -> None:
    """Verify sample_malformed.csv is rejected with documented readable error."""
    csv_path = DATA_SAMPLE / "sample_malformed.csv"
    assert csv_path.is_file()

    df_raw = pd.read_csv(csv_path)
    assert "sensor_11" not in df_raw.columns

    cleaned, messages = validate_upload(df_raw)
    assert cleaned is None
    assert messages.is_valid is False
    assert any("Missing required column(s): sensor_11" in err for err in messages.errors)

    # Also verify via handle_uploaded_dataframe with raw bytes
    cleaned_bytes, msgs_bytes = handle_uploaded_dataframe(csv_path.read_bytes())
    assert cleaned_bytes is None
    assert msgs_bytes.is_valid is False
    assert any("Missing required column(s): sensor_11" in err for err in msgs_bytes.errors)


# ---------------------------------------------------------------------------
# Part 2: In-memory Edge Cases (No tracebacks, readable error / warning messages)
# ---------------------------------------------------------------------------


def test_edge_case_empty_dataframe() -> None:
    """Verify empty DataFrame (0 rows, 0 columns) produces readable error message."""
    empty_df = pd.DataFrame()
    cleaned, messages = validate_upload(empty_df)
    assert cleaned is None
    assert messages.is_valid is False
    assert any("empty" in err.lower() for err in messages.errors)

    cleaned_h, msgs_h = handle_uploaded_dataframe(empty_df)
    assert cleaned_h is None
    assert msgs_h.is_valid is False
    assert any("empty" in err.lower() for err in msgs_h.errors)


def test_edge_case_only_header() -> None:
    """Verify DataFrame with all required columns but 0 rows produces readable error."""
    header_only_df = pd.DataFrame(columns=RAW_COLUMNS)
    cleaned, messages = validate_upload(header_only_df)
    assert cleaned is None
    assert messages.is_valid is False
    assert any("header" in err.lower() or "empty" in err.lower() for err in messages.errors)

    # In-memory CSV string with only header row
    csv_text = ",".join(RAW_COLUMNS) + "\n"
    cleaned_h, msgs_h = handle_uploaded_dataframe(csv_text)
    assert cleaned_h is None
    assert msgs_h.is_valid is False
    assert any("header" in err.lower() or "empty" in err.lower() for err in msgs_h.errors)


def test_edge_case_single_row(predictor: AeroGuardPredictor) -> None:
    """Verify single-row engine produces warning, replicates window, and predicts cleanly."""
    row_data = {col: 1.0 for col in RAW_COLUMNS}
    row_data["engine_id"] = 1
    row_data["cycle"] = 1
    single_row_df = pd.DataFrame([row_data])

    cleaned, messages = validate_upload(single_row_df)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.warnings) == 1
    assert "WARNING: Engine 1 has 1 cycles" in messages.warnings[0]
    assert "replicate-left-padded" in messages.warnings[0]

    # Predict must complete without traceback
    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 1
    decided = predictor.decide(preds, R=5.0)
    assert len(decided) == 1
    assert decided["action"].iloc[0] in ("SAFE TO FLY", "PLAN SOON", "PULL NOW")
    assert decided["decision_rul"].iloc[0] >= 0.0


def test_edge_case_huge_payload_limit() -> None:
    """Verify payload or DataFrame exceeding 5 MB limit produces a friendly error."""
    # 1. Byte payload > 5 MB
    limit_5mb = 5 * 1024 * 1024
    oversized_bytes = b"engine_id,cycle\n" + b"1,1\n" * ((limit_5mb // 4) + 10)
    assert len(oversized_bytes) > limit_5mb

    cleaned_b, msgs_b = handle_uploaded_dataframe(oversized_bytes)
    assert cleaned_b is None
    assert msgs_b.is_valid is False
    assert any("5 MB" in err or "5.0 MB" in err for err in msgs_b.errors)

    # 2. In-memory DataFrame exceeding 5 MB memory usage
    n_rows = 35_000
    huge_df = pd.DataFrame(
        {
            col: np.ones(n_rows, dtype=np.float64)
            for col in RAW_COLUMNS
        }
    )
    huge_df["engine_id"] = np.repeat(np.arange(1, 36, dtype=np.int64), 1000)
    huge_df["cycle"] = np.tile(np.arange(1, 1001, dtype=np.int64), 35)
    assert huge_df.memory_usage(deep=True).sum() > limit_5mb

    cleaned_df, msgs_df = validate_upload(huge_df)
    assert cleaned_df is None
    assert msgs_df.is_valid is False
    assert any("5 MB" in err for err in msgs_df.errors)

    cleaned_h, msgs_h = handle_uploaded_dataframe(huge_df)
    assert cleaned_h is None
    assert any("5 MB" in err for err in msgs_h.errors)


def test_edge_case_wrong_delimiter() -> None:
    """Verify CSV with wrong delimiter (semicolon, tab) produces friendly error."""
    # Semicolon delimited
    semicolon_csv = ";".join(RAW_COLUMNS) + "\n" + ";".join(["1.0"] * len(RAW_COLUMNS)) + "\n"
    cleaned_semi, msgs_semi = handle_uploaded_dataframe(semicolon_csv)
    assert cleaned_semi is None
    assert msgs_semi.is_valid is False
    assert any("delimiter" in err.lower() for err in msgs_semi.errors)

    # Tab delimited
    tab_csv = "\t".join(RAW_COLUMNS) + "\n" + "\t".join(["1.0"] * len(RAW_COLUMNS)) + "\n"
    cleaned_tab, msgs_tab = handle_uploaded_dataframe(tab_csv)
    assert cleaned_tab is None
    assert msgs_tab.is_valid is False
    assert any("delimiter" in err.lower() for err in msgs_tab.errors)

    # In-memory single-column DataFrame with semicolon merged header
    merged_col_df = pd.DataFrame({";".join(RAW_COLUMNS): ["1.0;2.0"]})
    cleaned_m, msgs_m = validate_upload(merged_col_df)
    assert cleaned_m is None
    assert msgs_m.is_valid is False
    assert any("delimiter" in err.lower() for err in msgs_m.errors)


def test_edge_case_duplicate_and_out_of_order_cycles() -> None:
    """Verify non-strictly-increasing cycles are rejected with descriptive message."""
    row_data = {col: 1.0 for col in RAW_COLUMNS}
    rows = []
    # Engine 1 with duplicate cycle: [1, 2, 2, 3]
    for c in [1, 2, 2, 3]:
        r = row_data.copy()
        r["engine_id"] = 1
        r["cycle"] = c
        rows.append(r)

    df_dup = pd.DataFrame(rows)
    cleaned, messages = validate_upload(df_dup)
    assert cleaned is None
    assert messages.is_valid is False
    assert any("strictly increasing" in err or "duplicate" in err for err in messages.errors)

    # Engine 1 with descending cycle: [1, 3, 2]
    rows_desc = []
    for c in [1, 3, 2]:
        r = row_data.copy()
        r["engine_id"] = 1
        r["cycle"] = c
        rows_desc.append(r)
    df_desc = pd.DataFrame(rows_desc)
    cleaned_d, msgs_d = validate_upload(df_desc)
    assert cleaned_d is None
    assert any("strictly increasing" in err for err in msgs_d.errors)


def test_edge_case_multiple_engines(predictor: AeroGuardPredictor) -> None:
    """Verify multi-engine upload is accepted and each engine can be predicted."""
    row_data = {col: 1.0 for col in RAW_COLUMNS}
    rows = []
    # 2 engines, 35 cycles each
    for eid in (1, 2):
        for c in range(1, 36):
            r = row_data.copy()
            r["engine_id"] = eid
            r["cycle"] = c
            rows.append(r)

    df_multi = pd.DataFrame(rows)
    cleaned, messages = validate_upload(df_multi)
    assert cleaned is not None
    assert messages.is_valid is True
    assert set(cleaned["engine_id"].unique()) == {1, 2}

    # Verify predict_engine works on individual engine slices
    for eid in (1, 2):
        eng_df = cleaned[cleaned["engine_id"] == eid]
        preds = predictor.predict_engine(eng_df)
        assert len(preds) == 35
        assert set(preds["cycle"]) == set(range(1, 36))


def test_edge_case_short_sequence_padding(predictor: AeroGuardPredictor) -> None:
    """Verify arbitrary short sequence (< 30 cycles) issues warning and predicts."""
    row_data = {col: 1.0 for col in RAW_COLUMNS}
    rows = []
    # 5 cycles for engine 42
    for c in range(1, 6):
        r = row_data.copy()
        r["engine_id"] = 42
        r["cycle"] = c
        rows.append(r)

    df_short = pd.DataFrame(rows)
    cleaned, messages = validate_upload(df_short)
    assert cleaned is not None
    assert messages.is_valid is True
    assert len(messages.warnings) == 1
    assert "WARNING: Engine 42 has 5 cycles (< 30 cycles)" in messages.warnings[0]

    preds = predictor.predict_engine(cleaned)
    assert len(preds) == 5
    decided = predictor.decide(preds, R=5.0)
    assert len(decided) == 5


# ---------------------------------------------------------------------------
# Part 3: Tests for aeroguard.ui.inspector.handle_uploaded_dataframe
# ---------------------------------------------------------------------------


def test_handle_uploaded_dataframe_input_types() -> None:
    """Verify handle_uploaded_dataframe handles varied input types safely."""
    csv_path = DATA_SAMPLE / "sample_healthy_engine.csv"
    raw_bytes = csv_path.read_bytes()
    raw_str = csv_path.read_text(encoding="utf-8")
    raw_df = pd.read_csv(csv_path)

    # 1. pd.DataFrame input
    res_df, msg_df = handle_uploaded_dataframe(raw_df)
    assert res_df is not None
    assert msg_df.is_valid is True

    # 2. bytes input
    res_bytes, msg_bytes = handle_uploaded_dataframe(raw_bytes)
    assert res_bytes is not None
    assert msg_bytes.is_valid is True

    # 3. str input
    res_str, msg_str = handle_uploaded_dataframe(raw_str)
    assert res_str is not None
    assert msg_str.is_valid is True

    # 4. io.BytesIO stream
    bio = io.BytesIO(raw_bytes)
    res_bio, msg_bio = handle_uploaded_dataframe(bio)
    assert res_bio is not None
    assert msg_bio.is_valid is True

    # 5. io.StringIO stream
    sio = io.StringIO(raw_str)
    res_sio, msg_sio = handle_uploaded_dataframe(sio)
    assert res_sio is not None
    assert msg_sio.is_valid is True


def test_handle_uploaded_dataframe_invalid_inputs() -> None:
    """Verify handle_uploaded_dataframe returns readable errors on bad inputs."""
    # None input
    res_none, msg_none = handle_uploaded_dataframe(None)
    assert res_none is None
    assert msg_none.is_valid is False
    assert any("No file or dataset provided" in err for err in msg_none.errors)

    # Zero bytes input
    res_zero_b, msg_zero_b = handle_uploaded_dataframe(b"")
    assert res_zero_b is None
    assert msg_zero_b.is_valid is False
    assert any("empty (0 bytes)" in err for err in msg_zero_b.errors)

    # Empty StringIO
    res_empty_s, msg_empty_s = handle_uploaded_dataframe(io.StringIO(""))
    assert res_empty_s is None
    assert msg_empty_s.is_valid is False
    assert any("empty" in err for err in msg_empty_s.errors)

    # Corrupt CSV syntax (e.g. unclosed quotes)
    corrupted_syntax = 'engine_id,cycle,setting_1\n1,1,"unclosed quote without closing'
    res_corrupt, msg_corrupt = handle_uploaded_dataframe(corrupted_syntax)
    assert res_corrupt is None
    assert msg_corrupt.is_valid is False
    assert any("parse" in err.lower() or "missing" in err.lower() for err in msg_corrupt.errors)
